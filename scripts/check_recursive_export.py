"""Check the ordinary offline checkpoint entry point against independent selected heads."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from enz2prop.config import ENDPOINTS
from enz2prop.models.recursive import RecursivePredictor
from enz2prop.recursive_inference import RecursiveEnsemble, pack_recursive
from enz2prop.provenance import binding
from enz2prop.train import set_seed


def feature_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def raw(checkpoint):
    torch.set_num_threads(3)
    set_seed(0)
    net = RecursiveEnsemble(checkpoint, "cuda")
    signatures = []

    def capture(module, args):
        x = args[0]
        signatures.append([feature_sha(x[k]) for k in ("protein", "atoms")])

    h = net.heads[0][0].register_forward_pre_hook(capture)
    try:
        predictions = [net.predict(s, m) for s, m in json.load(sys.stdin)]
    finally:
        h.remove()
    print(json.dumps({"predictions": predictions, "features": signatures}, allow_nan=False))


@torch.inference_mode()
def check(root, base, data, members, checkpoint):
    pack_recursive(
        base.parent / "enz2prop-esmc600/encoder",
        base / "weights/kermt_contrastive_v2.0.pt",
        members,
        checkpoint,
    )
    rows = [data.train[i] for i in (0, len(data.train) // 2, -1)]
    gold = [{ep: [] for ep in ENDPOINTS} for _ in rows]
    signatures = []
    batches = [data.inputs([r], "cuda") for r in rows]
    for b in batches:
        signatures.append([feature_sha(b[k]) for k in ("protein", "atoms")])
    for seed, path, _ in members:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = RecursivePredictor().cuda().eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        for i, b in enumerate(batches):
            pred = model(b)
            for ep, z in pred.items():
                scale = ck["scalers"][ep]
                gold[i][ep].append((z * scale["std"] + scale["mean"]).item())
    with TemporaryDirectory(prefix="recursive-raw-") as temp:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(checkpoint)],
            cwd=temp,
            env=dict(os.environ, HF_HOME=temp, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
            input=json.dumps([(r["sequence"], r["smiles"]) for r in rows]),
            text=True,
            check=True,
            stdout=subprocess.PIPE,
        )
    actual = json.loads(proc.stdout.splitlines()[-1])
    if actual["features"] != signatures:
        matches = [
            [got == want for got, want in zip(g, w, strict=True)]
            for g, w in zip(actual["features"], signatures, strict=True)
        ]
        raise ValueError(f"Raw per-input ESMC/KERMT byte parity failed: {matches}")
    errors = {
        ep: max(
            abs(got[ep] - math.fsum(want[ep]) / len(members))
            for got, want in zip(actual["predictions"], gold, strict=True)
        )
        for ep in ENDPOINTS
    }
    if any(not math.isfinite(v) or v > 1e-5 for v in errors.values()):
        raise ValueError(f"Offline raw-prediction parity failed: {errors}")
    return {
        "passed": True,
        "checkpoint": binding(checkpoint),
        "empty_hf_cache": True,
        "train_cases": len(rows),
        "exact_protein_and_atom_features": True,
        "max_abs_log10": errors,
        "tolerance": 1e-5,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    raw(parser.parse_args().checkpoint)
