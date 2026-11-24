"""Fixed residue neighborhoods and orientation-aware, two-bond substrate descriptors."""

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .binding_contacts import NEIGHBORS, SEPARATION
from .joint_data import JointDataset
from .provenance import bound_path, read_json


FP_BITS = 128
BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER", "ISOLATED")
BOND_STEREO = ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "OTHER")
CHEM_DIM = 2 * FP_BITS + len(BOND_TYPES) + len(BOND_STEREO) + 2


def chemical_anchors(mol):
    from rdkit.Chem import rdFingerprintGenerator

    if mol is None or not mol.GetNumAtoms():
        raise ValueError("A nonempty molecule is required")
    fp = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=FP_BITS, includeChirality=True, useBondTypes=True
    )
    bits = torch.stack(
        [
            torch.from_numpy(fp.GetFingerprintAsNumPy(mol, fromAtoms=[i]))
            for i in range(mol.GetNumAtoms())
        ]
    )
    pairs, bonds = [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond_type, stereo = str(b.GetBondType()), str(b.GetStereo())
        meta = (
            BOND_TYPES.index(bond_type) if bond_type in BOND_TYPES else BOND_TYPES.index("OTHER"),
            BOND_STEREO.index(stereo) if stereo in BOND_STEREO else BOND_STEREO.index("OTHER"),
            int(b.GetIsConjugated()),
            int(b.IsInRing()),
        )
        for pair in ((u, v), (v, u)):
            pairs.append(pair)
            bonds.append(meta)
    for atom in mol.GetAtoms():
        if atom.GetDegree() == 0:
            pairs.append((atom.GetIdx(), atom.GetIdx()))
            bonds.append((BOND_TYPES.index("ISOLATED"), BOND_STEREO.index("STEREONONE"), 0, 0))
    ij = torch.tensor(pairs, dtype=torch.long)
    bond_features = torch.zeros(
        len(pairs), len(BOND_TYPES) + len(BOND_STEREO) + 2, dtype=torch.uint8
    )
    for i, (kind, stereo, conjugated, ring) in enumerate(bonds):
        bond_features[i, kind] = 1
        bond_features[i, len(BOND_TYPES) + stereo] = 1
        bond_features[i, -2:] = torch.tensor([conjugated, ring], dtype=torch.uint8)
    local = torch.cat((bits[ij[:, 0]], bits[ij[:, 1]], bond_features), dim=-1)
    return ij, local


class RegisterBank:
    def __init__(self):
        self.contacts, self.ligands = {}, {}

    def load_contacts(self, root, keys, device):
        root = Path(root)
        complete = read_json(root / "CONTACT_COMPLETE.json")
        entries = read_json(bound_path(complete["bank"], root))
        for key in sorted(keys):
            if key in self.contacts:
                continue
            idx, w = torch.load(
                bound_path(entries[key], root), map_location="cpu", weights_only=True
            )
            n = len(idx)
            if (
                idx.shape != (n, NEIGHBORS)
                or idx.shape != w.shape
                or n < 1
                or idx.min() < 0
                or idx.max() >= n
                or not torch.isfinite(w).all()
                or w.min() < 0
                or w.max() > 1
                or ((idx.long() - torch.arange(n)[:, None]).abs().lt(SEPARATION) & w.gt(0)).any()
            ):
                raise ValueError("Invalid sparse contact bank")
            self.contacts[key] = (idx.to(device, dtype=torch.long), w.to(device))

    def load_ligands(self, rows, store, device):
        from rdkit import Chem

        smiles = {}
        for row in rows:
            key = row["graph_key"]
            s = row["smiles"]
            if smiles.setdefault(key, s) != s:
                raise ValueError("Molecular identity mismatch")
        for key, s in sorted(smiles.items()):
            if key in self.ligands:
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None or mol.GetNumAtoms() != len(store.graphs[key]):
                raise ValueError("RDKit and KERMT atom indices do not align")
            ij, chem = chemical_anchors(mol)
            self.ligands[key] = (ij.to(device), chem.to(device))

    def augment(self, batch, rows):
        p = [self.contacts[r["sequence_sha256"]] for r in rows]
        g = [self.ligands[r["graph_key"]] for r in rows]
        batch.update(collate_registers(p, g, batch["protein"].device))
        return batch


def collate_registers(proteins, ligands, device):
    ids, w = zip(*proteins)
    anchors, descriptors = zip(*ligands)
    ij = pad_sequence(anchors, batch_first=True).to(device)
    valid = (
        torch.arange(ij.shape[1], device=device)[None, :]
        < torch.tensor([len(x) for x in anchors], device=device)[:, None]
    )
    return {
        "neighbors": pad_sequence(ids, batch_first=True).to(device),
        "contact_p": pad_sequence(w, batch_first=True).to(device),
        "anchor": ij,
        "anchor_valid": valid,
        "rooted": pad_sequence(descriptors, batch_first=True).to(
            device=device, dtype=torch.float32
        ),
    }


class BindingDataset(JointDataset):
    def __init__(self, reference, root):
        super().__init__(Path(reference) / "cache", reference)
        self.root = Path(root)
        self.registers = RegisterBank()

    def preload(self, device):
        super().preload(device)
        rows = self.train + self.val
        self.registers.load_contacts(self.root, {r["sequence_sha256"] for r in rows}, device)
        self.registers.load_ligands(rows, self.feature_view.store, device)
        if any(
            len(self.feature_view.store.protein(key)) != len(idx)
            for key, (idx, _) in self.registers.contacts.items()
        ):
            raise ValueError("ESMC residue and contact lengths differ")

    def inputs(self, rows, device):
        return self.registers.augment(super().inputs(rows, device), rows)
