"""Register and compute a bounded TRAIN/VAL contact bank for the kinetic experiment."""

import argparse
import hashlib
import time
from pathlib import Path

import torch
from enz2prop.binding_contacts import (
    ContactEncoder,
    MAX_LENGTH,
    NEIGHBORS,
    REVISION,
    SEPARATION,
    WEIGHT_SHA,
)
from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset
from enz2prop.provenance import binding, read_json, sha256, write_json

REFERENCE_SHA = "d2a78975e8377e9bae3950923bc9bea00367e39514531c927ddc2645e4dd1728"


def collect(root, base):
    frozen = read_json(base / "frozen.json")
    if sha256(base / "frozen.json") != REFERENCE_SHA:
        raise ValueError("Wrong ESMC/KERMT control")
    seqs, manifests = {}, {}
    for ep in ENDPOINTS:
        ds = Dataset(base / "cache" / f"{ep}.json")
        manifests[ep] = binding(ds.path)
        for split in ("train", "val"):
            rows = ds.rows(split)
            if ds.contract(split, rows) != frozen["references"][ep][split]:
                raise ValueError("Row, mask, or label mismatch")
            for r in rows:
                seq = r["sequence"]
                key = r["sequence_sha256"]
                if hashlib.sha256(seq.encode()).hexdigest() != key:
                    raise ValueError("Raw sequence and ESMC feature keys differ")
                seqs[key] = seq[:MAX_LENGTH]
    if len(seqs) != 13846:
        raise ValueError("Unexpected development protein count")
    contact_source = Path(__import__("enz2prop.binding_contacts", fromlist=["a"]).__file__)
    plan = {
        "model": "facebook/esm2_t33_650M_UR50D",
        "revision": REVISION,
        "weights": WEIGHT_SHA,
        "role": "frozen contact probabilities only; no ESM2 embeddings enter a kinetic predictor",
        "compute": "single sequence, eager BF16 trunk, released FP32 logistic head",
        "neighbors": NEIGHBORS,
        "min_nonlocal_separation": SEPARATION,
        "prefix": MAX_LENGTH,
        "training_and_validation_sequences": len(seqs),
        "encoder_forwards": len(seqs),
        "technical_check": "compare layer-wise scoring to native head on the same attention maps",
        "test_access": False,
        "manifests": manifests,
        "reference": binding(base / "frozen.json"),
        "source": binding(contact_source),
        "driver": binding(__file__),
    }
    write_json(root / "CONTACT_PLAN.json", plan, exclusive=True)
    plan_sha = sha256(root / "CONTACT_PLAN.json")
    out = root / "contacts"
    out.mkdir(exist_ok=False)
    started = time.time()
    write_json(root / "contact-progress.json", {"done": 0, "total": len(seqs), "started": started})
    model = ContactEncoder.from_assets(root / "contact-encoder", "cuda")
    refs = {}
    # A median-length reference exercises both short-range exclusion and the full head.
    order = sorted(seqs)
    for i, key in enumerate(order, 1):
        indices, weights = model.neighbors(seqs[key], verify=i == 1)
        path = out / f"{key}.pt"
        torch.save((indices.cpu().short(), weights.cpu().float()), path)
        refs[key] = binding(path, root)
        if i == 1 or i % 32 == 0 or i == len(order):
            now = time.time()
            write_json(
                root / "contact-progress.json",
                {"done": i, "total": len(seqs), "started": started, "updated": now},
            )
            if i == 1 or i % 256 == 0 or i == len(order):
                print(f"Contact maps {i}/{len(order)}", flush=True)
    write_json(root / "contact-bank.json", refs, exclusive=True)
    write_json(
        root / "CONTACT_COMPLETE.json",
        {
            "plan_sha256": plan_sha,
            "bank": binding(root / "contact-bank.json"),
            "sequences": len(refs),
            "encoder_forwards": len(refs),
            "head_reference": "passed",
            "test_access": False,
        },
        exclusive=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    collect(a.root.resolve(), a.reference.resolve())
