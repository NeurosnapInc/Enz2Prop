"""Standalone offline raw sequence + SMILES inference for the two binding-mode arms."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .binding_contacts import ContactEncoder, REVISION, WEIGHT_SHA
from .binding_data import chemical_anchors, collate_registers
from .config import ENDPOINTS
from .joint_inference import FrozenPairEncoder, frozen_pair_payload
from .models.binding_modes import ARMS, BindingModes
from .provenance import bound_path, read_json, sha256

FORMAT = "enz2prop-binding-modes-raw-v1"


def pack(root, protein, atom, contact, output):
    root, contact, output = Path(root), Path(contact), Path(output)
    all_frozen = read_json(root / "FROZEN_BOTH.json")
    if output.exists():
        raise FileExistsError(output)
    heads = {}
    for arm in ARMS:
        frozen = read_json(bound_path(all_frozen["arms"][arm], root))
        heads[arm] = []
        for seed in (0, 10, 20):
            members = [m for m in frozen["members"] if m["seed"] == seed]
            if (
                {m["endpoint"] for m in members} != set(ENDPOINTS)
                or len(members) != 3
                or any(
                    m["checkpoint"] != members[0]["checkpoint"]
                    or m["weight"] != {"numerator": 1, "denominator": 3}
                    for m in members
                )
            ):
                raise ValueError("Invalid joint membership")
            ck = torch.load(
                bound_path(members[0]["checkpoint"], root), map_location="cpu", weights_only=True
            )
            if (ck["arm"], ck["seed"], ck["architecture"], ck["plan_sha256"]) != (
                arm,
                seed,
                "binding_modes_v1",
                all_frozen["plan_sha256"],
            ):
                raise ValueError("Frozen joint head mismatch")
            heads[arm].append({"seed": seed, "scalers": ck["scalers"], "weights": ck["state_dict"]})
    topology = ContactEncoder.from_assets(contact, "cpu")
    cp = {
        "format": FORMAT,
        "endpoints": list(ENDPOINTS),
        "target_space": "log10",
        "heads": heads,
        **frozen_pair_payload(protein, atom),
        "contact_config": read_json(contact / "config.json"),
        "contact_vocab": (contact / "vocab.txt").read_text().splitlines(),
        "contact_weights": topology.model.state_dict(),
        "contact_buffers": dict(topology.model.named_buffers()),
        "contact_revision": REVISION,
        "contact_asset_sha256": WEIGHT_SHA,
        "freeze_sha256": sha256(root / "FROZEN_BOTH.json"),
    }
    with NamedTemporaryFile(dir=output.parent, prefix="binding-", suffix=".partial") as tmp:
        torch.save(cp, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, output)


class BindingPredictor(FrozenPairEncoder):
    def __init__(self, checkpoint, device="cpu"):
        from transformers import EsmConfig, EsmModel

        cp = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if (
            cp["format"] != FORMAT
            or cp["endpoints"] != list(ENDPOINTS)
            or cp["target_space"] != "log10"
            or set(cp["heads"]) != set(ARMS)
            or cp["contact_asset_sha256"] != WEIGHT_SHA
            or cp["contact_revision"] != REVISION
        ):
            raise ValueError("Unsupported binding-mode checkpoint")
        super().__init__(cp, device)
        cfg = EsmConfig.from_dict(cp["contact_config"])
        cfg._attn_implementation = "eager"
        # Rotary embedding buffers are nonpersistent and constructed here using the model config.
        trunk = EsmModel(cfg, add_pooling_layer=False).to(dtype=torch.bfloat16)
        trunk.load_state_dict(cp["contact_weights"], strict=True, assign=True)
        for name, tensor in cp["contact_buffers"].items():
            parent, _, leaf = name.rpartition(".")
            setattr(trunk.get_submodule(parent), leaf, tensor)
        self.contacts = ContactEncoder(trunk, cp["contact_vocab"], device)
        self.heads = {}
        for arm in ARMS:
            self.heads[arm] = []
            if [h["seed"] for h in cp["heads"][arm]] != [0, 10, 20]:
                raise ValueError("Expected all three registered seed checkpoints per arm")
            for h in cp["heads"][arm]:
                model = BindingModes(arm, h["scalers"])
                model.load_state_dict(h["weights"], strict=True, assign=True)
                self.heads[arm].append(model.eval().requires_grad_(False).to(device))

    @torch.inference_mode()
    def predict(self, sequence, smiles):
        from rdkit import Chem

        seq = "".join(sequence.split()).upper()
        batch = self.encode(seq, smiles)
        graph = self.contacts.neighbors(seq)
        anchors = chemical_anchors(Chem.MolFromSmiles(smiles))
        batch.update(collate_registers([graph], [anchors], self.device))
        result = {}
        for arm, heads in self.heads.items():
            values = torch.stack([model(batch)[0][0] for model in heads]).cpu().tolist()
            result[arm] = {
                ep: math.fsum(v[k] for v in values) / len(values) for k, ep in enumerate(ENDPOINTS)
            }
        if not all(math.isfinite(v) for out in result.values() for v in out.values()):
            raise ValueError("Nonfinite offline prediction")
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("sequence")
    p.add_argument("smiles")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    print(json.dumps(BindingPredictor(a.checkpoint, a.device).predict(a.sequence, a.smiles)))
