"""Prepare ESMC features through the checkpoint's single-sequence inference path."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset
from enz2prop.joint_inference import FrozenPairEncoder, frozen_pair_payload
from enz2prop.provenance import binding, bound_path, read_json, write_json
from enz2prop.train import set_seed


def encoder_weights(base):
    return frozen_pair_payload(
        base.parent / "enz2prop-esmc600/encoder", base / "weights/kermt_contrastive_v2.0.pt"
    )


def heldout_rows(base, datasets):
    from finish_binding_modes import HELD_REFS

    reference = {"path": str(base / "heldout/rows.json"), "sha256": HELD_REFS["rows.json"]}
    rows = read_json(bound_path(reference, base))
    identity = ("row_index", "pair_id", "graph_key", "sequence_sha256")
    for ds in datasets:
        for endpoint_row, raw in zip(ds.rows("test"), rows, strict=True):
            if (
                any(endpoint_row[key] != raw[key] for key in identity)
                or endpoint_row["observed"] != raw["observed"][ds.endpoint]
                or endpoint_row["target"] != raw["targets"][ds.endpoint]
            ):
                raise ValueError("Held-out raw rows and endpoint manifest disagree")
    return rows, reference


def build(root, base, heldout=False):
    torch.set_num_threads(3)
    set_seed(0)
    out = root / ("test-cache" if heldout else "cache")
    out.mkdir(exist_ok=False)
    if heldout:
        freeze = read_json(root / "run/frozen.json")
        assert freeze["status"] == "frozen" and len(freeze["members"]) == 9
        prior = read_json(bound_path(read_json(root / "cache/COMPLETE.json")["features"], root))
    else:
        prior = {}
    datasets = [
        Dataset(base / "heldout" / f"{ep}-spec.json" if heldout else base / "cache" / f"{ep}.json")
        for ep in ENDPOINTS
    ]
    raw_source = {}
    if heldout:
        rows, reference = heldout_rows(base, datasets)
        raw_source["raw_rows"] = reference
    else:
        rows = (r for ds in datasets for split in ("train", "val") for r in ds.rows(split))
    seqs = {}
    for r in rows:
        key, sequence = r["sequence_sha256"], r["sequence"]
        if hashlib.sha256(sequence.encode()).hexdigest() != key:
            raise ValueError("Invalid sequence identity")
        seqs[key] = sequence
    keys = sorted(k for k in seqs if k not in prior)
    write_json(
        out / "PLAN.json",
        {
            "role": "heldout" if heldout else "train_validation",
            "encoder": "frozen ESMC-600M, BF16, one sequence per forward, checkpoint loader",
            "unique": len(seqs),
            "new": len(keys),
            "source": binding(__file__),
            "raw_source": binding(root / "harness/enz2prop/joint_inference.py"),
            "manifests": [binding(d.path) for d in datasets],
            **raw_source,
        },
        exclusive=True,
    )
    encoder = FrozenPairEncoder(encoder_weights(base), "cuda")
    bank = {k: prior[k] for k in seqs if k in prior}
    tensors = out / "proteins"
    tensors.mkdir()
    start = time.time()
    for i, key in enumerate(keys, 1):
        v = encoder.encode_protein(seqs[key])[0].cpu().numpy()
        if v.shape != (min(1023, len(seqs[key])), 1152) or not np.isfinite(v).all():
            raise ValueError("Invalid residue embeddings")
        path = tensors / (key + ".npy")
        np.save(path, v, allow_pickle=False)
        bank[key] = binding(path)
        if i == 1 or i % 128 == 0 or i == len(keys):
            write_json(
                out / "progress.json",
                {
                    "done": i,
                    "total": len(keys),
                    "seconds_left": (time.time() - start) * (len(keys) - i) / i,
                },
            )
    write_json(out / "features.json", bank, exclusive=True)
    lock = binding(out / "features.json")
    for ds in datasets:
        spec = dict(
            ds.spec, features=lock, graphs=binding(bound_path(ds.spec["graphs"], ds.path.parent))
        )
        spec["splits"] = {
            k: dict(s, **binding(bound_path(s, ds.path.parent)))
            for k, s in ds.spec["splits"].items()
        }
        write_json(out / f"{ds.endpoint}.json", spec, exclusive=True)
    write_json(
        out / "COMPLETE.json",
        {
            "features": lock,
            "proteins": len(bank),
            "encoded": len(keys),
            "plan": binding(out / "PLAN.json"),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("--heldout", action="store_true")
    a = parser.parse_args()
    build(a.root.resolve(), a.base.resolve(), a.heldout)
