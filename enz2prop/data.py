"""Hash-bound endpoint datasets; read only requested splits."""

import hashlib
import json
from pathlib import Path
import math
import numpy as np
import torch

from .contracts import ATOM_CONTRACTS
from .config import ENDPOINTS
from .features import (
    FeatureStore,
    CachedAtomStore,
    PROTEIN_CONTRACTS,
    GRAPH_CONTRACT,
)
from .provenance import read_json, bound_path, sha256


def validate_rows(rows, *, training=False):
    if not rows:
        raise ValueError("Empty split")
    seen, indices = set(), set()
    for row in rows:
        ident = row["pair_id"]
        if ident in seen or row["row_index"] in indices:
            raise ValueError("Duplicate row identity")
        seen.add(ident)
        indices.add(row["row_index"])
        if type(row["observed"]) is not bool:
            raise ValueError("observed must be boolean")
        if training and not row["observed"]:
            raise ValueError("TRAIN must contain observed labels only")
        if row["observed"] and not math.isfinite(float(np.float32(row["target"]))):
            raise ValueError("Invalid observed target")
        if not row["sequence_sha256"] or not row["graph_key"]:
            raise ValueError("Missing feature identity")
    return rows


def row_signature(rows):
    value = [
        [
            r["row_index"],
            r["pair_id"],
            r["sequence_sha256"],
            r["graph_key"],
            r["observed"],
            float(np.float32(r["target"])) if r["observed"] else None,
        ]
        for r in rows
    ]
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Dataset:
    def __init__(self, manifest):
        self.path = Path(manifest).resolve()
        self.spec = read_json(self.path)
        if self.spec["schema_version"] != 1 or self.spec["endpoint"] not in ENDPOINTS:
            raise ValueError("Invalid dataset version/endpoint")
        if self.spec["target_space"] != "log10" or not self.spec["dataset_id"]:
            raise ValueError("Dataset identity and log10 targets required")
        if self.spec["features_contract"] not in PROTEIN_CONTRACTS.values() or self.spec[
            "graph_contract"
        ] not in (GRAPH_CONTRACT, *ATOM_CONTRACTS.values()):
            raise ValueError("Unknown protein or molecule feature contract")
        self.manifest_sha256 = sha256(self.path)
        self._store = None

    @property
    def endpoint(self):
        return self.spec["endpoint"]

    def rows(self, split):
        entry = self.spec["splits"][split]
        rows = read_json(bound_path(entry, self.path.parent))
        # Adapter for archived rows.json containing train and val.
        if "key" in entry:
            rows = rows[entry["key"]]
        return validate_rows(rows, training=split == "train")

    def contract(self, split, rows):
        return {
            "dataset_id": self.spec["dataset_id"],
            "endpoint": self.endpoint,
            "split": split,
            "target_space": "log10",
            "row_signature": row_signature(rows),
        }

    @property
    def store(self):
        if self._store is None:
            store_type = (
                FeatureStore if self.spec["graph_contract"] == GRAPH_CONTRACT else CachedAtomStore
            )
            self._store = store_type(
                bound_path(self.spec["features"], self.path.parent),
                bound_path(self.spec["graphs"], self.path.parent),
                width=self.spec["features_contract"]["width"],
                **(
                    {"atom_width": self.spec["graph_contract"]["width"]}
                    if store_type is CachedAtomStore
                    else {}
                ),
            )
        return self._store

    def resident_features(self, device, shared=None):
        if self.spec["graph_contract"] == GRAPH_CONTRACT:
            raise ValueError("Resident token banks require cached protein and atom features")
        identity = (
            self.spec["features"]["sha256"],
            self.spec["graphs"]["sha256"],
            self.spec["features_contract"],
            self.spec["graph_contract"],
        )
        if shared is None:
            shared = self.store
            shared.preload(device)
            shared.identity = identity
        elif shared.identity != identity or shared.device != torch.device(device):
            raise ValueError("Resident feature banks do not match this dataset or device")
        self._store = shared
        return shared

    def batch(self, rows):
        proteins = [self.store.protein(r["sequence_sha256"]) for r in rows]
        targets = [r["target"] if r.get("observed", False) else 0.0 for r in rows]
        if self.spec["graph_contract"] != GRAPH_CONTRACT:
            atoms = [self.store.graphs[r["graph_key"]] for r in rows]
            return {
                "protein": torch.nn.utils.rnn.pad_sequence(proteins, batch_first=True),
                "atoms": torch.nn.utils.rnn.pad_sequence(atoms, batch_first=True),
                "protein_valid": length_mask([len(p) for p in proteins]),
                "atom_valid": length_mask([len(a) for a in atoms]),
                "target": torch.tensor(targets, dtype=torch.float32),
            }
        return collate(proteins, [self.store.graph(r["graph_key"]) for r in rows], targets)


def length_mask(lengths):
    return torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]


def collate(proteins, graphs, targets):
    from chemprop.data import BatchMolGraph

    lengths, counts = [len(p) for p in proteins], [len(g.V) for g in graphs]
    if (
        not lengths
        or len(lengths) != len(counts)
        or len(targets) != len(lengths)
        or min(lengths + counts) <= 0
    ):
        raise ValueError("Invalid/empty batch")
    protein = torch.nn.utils.rnn.pad_sequence(proteins, batch_first=True)
    return {
        "protein": protein,
        "protein_valid": torch.arange(protein.shape[1])[None, :] < torch.tensor(lengths)[:, None],
        "atom_valid": torch.arange(max(counts))[None, :] < torch.tensor(counts)[:, None],
        "atom_counts": counts,
        "graph": BatchMolGraph(graphs),
        "target": torch.tensor(targets, dtype=torch.float32),
    }


def to_device(batch, device):
    out = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if "graph" in out:
        out["graph"].to(device)
    return out


def train_scaler(rows):
    validate_rows(rows, training=True)
    y = [float(np.float32(r["target"])) for r in rows]
    mean = math.fsum(y) / len(y)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in y) / len(y))
    if not math.isfinite(std) or std <= 0:
        raise ValueError("TRAIN population standard deviation must be positive")
    return {"mean": mean, "std": std, "n": len(y)}
