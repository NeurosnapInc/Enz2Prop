"""Contract ring bonds; schedule exact directed subtree messages on each molecular forest."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem

from .joint_data import JointDataset

BONDS = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER")
STEREO = ("STEREONONE", "STEREOANY", "STEREOE", "STEREOZ", "STEREOCIS", "STEREOTRANS", "OTHER")
BOND_DIM = len(BONDS) + len(STEREO) + 2


def bond_features(b):
    f = np.zeros(BOND_DIM, dtype=np.float32)
    kind, stereo = str(b.GetBondType()), str(b.GetStereo())
    f[BONDS.index(kind if kind in BONDS else "OTHER")] = 1
    f[len(BONDS) + STEREO.index(stereo if stereo in STEREO else "OTHER")] = 1
    f[-2:] = [b.GetIsConjugated(), b.IsInRing()]
    return f


@dataclass
class Forest:
    block: np.ndarray
    internal: np.ndarray
    source: np.ndarray
    attachments: np.ndarray
    bond: np.ndarray
    predecessors: np.ndarray
    level: np.ndarray
    roots: np.ndarray


def decompose(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError("Expected a valid nonempty molecule")
    n = mol.GetNumAtoms()
    ring_neighbors = [[] for _ in range(n)]
    for b in mol.GetBonds():
        if b.IsInRing():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            ring_neighbors[u].append(v)
            ring_neighbors[v].append(u)
    # In an undirected graph all and only edges outside cycles are bridges.
    block = np.full(n, -1, dtype=np.int64)
    count = 0
    for start in range(n):
        if block[start] >= 0:
            continue
        block[start] = count
        todo = [start]
        while todo:
            for v in ring_neighbors[todo.pop()]:
                if block[v] < 0:
                    block[v] = count
                    todo.append(v)
        count += 1
    internal = np.zeros((count, BOND_DIM), dtype=np.float32)
    incoming = [[] for _ in range(count)]
    edges, attach, chemistry, reverse = [], [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        a, z = block[u], block[v]
        feat = bond_features(b)
        if a == z:
            internal[a] += feat
            continue
        for x, y in ((u, v), (v, u)):
            i = len(edges)
            edges.append(block[x])
            incoming[block[y]].append(i)
            attach.append((x, y))
            chemistry.append(feat)
            reverse.append(i ^ 1)
    # A final local readout receives all incoming messages at its block.
    roots = np.arange(len(edges), len(edges) + count)
    edges.extend(range(count))
    attach.extend([(-1, -1)] * count)
    chemistry.extend([np.zeros(BOND_DIM, dtype=np.float32)] * count)
    reverse.extend([-1] * count)
    dependencies = [
        [j for j in incoming[b] if j != rev] for b, rev in zip(edges, reverse, strict=True)
    ]
    left = [len(ids) for ids in dependencies]
    children = [[] for _ in edges]
    for i, ids in enumerate(dependencies):
        for j in ids:
            children[j].append(i)
    level = np.zeros(len(edges), dtype=np.int64)
    q = deque(i for i, d in enumerate(left) if not d)
    processed = 0
    while q:
        i = q.popleft()
        processed += 1
        for child in children[i]:
            level[child] = max(level[child], level[i] + 1)
            left[child] -= 1
            if not left[child]:
                q.append(child)
    if processed != len(edges):
        raise ValueError("Contracted graph contains a directed dependency cycle")
    pred = np.full((len(edges), max(1, max(map(len, dependencies)))), -1, dtype=np.int64)
    for i, ids in enumerate(dependencies):
        pred[i, : len(ids)] = ids
    return Forest(
        block,
        np.log1p(internal),
        np.asarray(edges),
        np.asarray(attach),
        np.stack(chemistry),
        pred,
        level,
        roots,
    )


def forest_batch(trees, padded_atoms, device):
    sizes = np.array([len(t.source) for t in trees])
    offsets = np.cumsum(sizes) - sizes
    blocks = np.array([len(t.internal) for t in trees])
    block_offsets = np.cumsum(blocks) - blocks
    levels = np.concatenate([t.level for t in trees])
    order = np.argsort(levels, kind="stable")
    # Index zero is an immutable all-zero message / endpoint atom.
    sorted_id = np.zeros(len(order) + 1, dtype=np.int64)
    sorted_id[order + 1] = np.arange(1, len(order) + 1)
    deps = np.zeros((len(order), max(t.predecessors.shape[1] for t in trees)), dtype=np.int64)
    for t, offset in zip(trees, offsets, strict=True):
        v = t.predecessors
        deps[offset : offset + len(v), : v.shape[1]] = np.where(v >= 0, v + offset + 1, 0)
    deps = sorted_id[deps[order]]
    attachments = np.concatenate(
        [
            np.where(t.attachments >= 0, t.attachments + i * padded_atoms + 1, 0)
            for i, t in enumerate(trees)
        ]
    )[order]
    arrays = {
        "block_ids": np.concatenate(
            [t.block + offset for t, offset in zip(trees, block_offsets, strict=True)]
        ),
        "atom_rows": np.concatenate(
            [np.arange(len(t.block)) + i * padded_atoms for i, t in enumerate(trees)]
        ),
        "internal": np.concatenate([t.internal for t in trees]),
        "source_blocks": np.concatenate(
            [t.source + off for t, off in zip(trees, block_offsets, strict=True)]
        )[order],
        "attachments": attachments,
        "edge_desc": np.concatenate([t.bond for t in trees])[order],
        "deps": deps,
        "inv_sqrt_degree": np.maximum(1, (deps != 0).sum(1)).astype(np.float32) ** -0.5,
        "event_sample": np.repeat(np.arange(len(trees)), sizes)[order],
        "root_rows": sorted_id[
            np.concatenate([t.roots + off + 1 for t, off in zip(trees, offsets, strict=True)])
        ],
        "block_sample": np.repeat(np.arange(len(trees)), blocks),
    }
    # Pack integer tables together and float tables together for two host-to-device transfers.
    result = {}
    for dtype in (np.int64, np.float32):
        items = [(k, x) for k, x in arrays.items() if x.dtype == dtype]
        flat = torch.from_numpy(np.concatenate([x.ravel() for _, x in items])).to(device)
        for (k, x), tensor in zip(items, flat.split([x.size for _, x in items]), strict=True):
            result[k] = tensor.reshape(x.shape)
    result["level_sizes"] = np.bincount(levels).tolist()
    return result


class ForestDataset(JointDataset):
    def __init__(self, cache, reference):
        super().__init__(cache, reference)
        self.trees = {}

    def add_trees(self, rows, store):
        smiles = {}
        for r in rows:
            key, s = r["graph_key"], r["smiles"]
            if smiles.setdefault(key, s) != s:
                raise ValueError("Inconsistent SMILES for an atom-bank key")
        for key, s in smiles.items():
            if key not in self.trees:
                t = decompose(s)
                if len(t.block) != len(store.graphs[key]):
                    raise ValueError("Atom feature / chemical graph alignment failed")
                self.trees[key] = t

    def preload(self, device):
        super().preload(device)
        self.add_trees(self.train + self.val, self.feature_view.store)

    def inputs(self, rows, device):
        batch = super().inputs(rows, device)
        batch.update(
            forest_batch(
                [self.trees[r["graph_key"]] for r in rows], batch["atoms"].shape[1], device
            )
        )
        return batch
