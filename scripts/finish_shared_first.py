"""Export the frozen ensemble and test its ordinary raw-input entry point offline."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from enz2prop.config import ENDPOINTS, ModelConfig
from enz2prop.data import Dataset, to_device
from enz2prop.joint_inference import JointPredictor, pack_checkpoint
from enz2prop.models.shared_first import SharedFirst
from enz2prop.provenance import binding, read_json, sha256, write_json


def raw_probe(checkpoint):
    torch.set_num_threads(3)
    model = JointPredictor(checkpoint, "cuda")
    pairs = json.load(sys.stdin)
    print(json.dumps([model.predict(s, m) for s, m in pairs], allow_nan=False))


def export_and_verify(
    root, reference, protein, molecule, *, recovered_validation=False, retained_run=None
):
    run = root / "run"
    initial_exit = (root / "driver.exit").read_text().strip()
    recovery_path = root / "reporting-recovery/VALIDATION.json"
    if recovered_validation:
        recovery = read_json(recovery_path)
        if (
            initial_exit == "0"
            or recovery["original_exits"]["driver.exit"] != initial_exit
            or (recovery_path.parent / "validation.exit").read_text().strip() != "0"
            or recovery["phase"] != "saved_validation_reporting"
            or recovery["status"] != "complete"
            or recovery["original_failure_sha256"] != sha256(run / "FAILED.json")
            or recovery["plan_sha256"] != sha256(run / "PLAN.json")
            or recovery["validation_completion_sha256"] != sha256(run / "COMPLETE.json")
        ):
            raise ValueError("Incomplete saved-validation recovery")
    elif initial_exit != "0":
        raise ValueError("Training or validation failed")
    summary, frozen = read_json(run / "COMPLETE.json"), read_json(run / "frozen.json")
    seeds = list(range(0, 100, 10)) if retained_run is not None else [0, 10, 20]
    if (
        summary["audit"] != "passed"
        or summary["fits"] != len(seeds)
        or summary["seeds"] != seeds
        or frozen["seeds"] != seeds
        or summary["test_forwards"] != 0
        or summary["freeze_sha256"] != sha256(run / "frozen.json")
        or summary["plan_sha256"] != sha256(run / "PLAN.json")
    ):
        raise ValueError("Invalid completed ensemble")
    deploy = root / "deployment"
    checkpoint = deploy / f"Enz2Prop-shared-first-uniform{len(seeds)}.pt"
    members = []
    for seed in seeds:
        owner = retained_run if retained_run is not None and seed in (0, 10, 20) else run
        path = owner / "fits" / str(seed) / "best.pt"
        digest = sha256(path)
        rows = [m for m in frozen["members"] if m["seed"] == seed]
        if (
            len(rows) != 3
            or {m["endpoint"] for m in rows} != set(ENDPOINTS)
            or any(m["checkpoint"] != binding(path) for m in rows)
        ):
            raise ValueError("The three endpoints must share one frozen file per seed")
        members.append((seed, path, digest))
    if not checkpoint.exists():
        pack_checkpoint(protein, molecule, members, checkpoint)
    packed = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    # Technical raw-input check on three predeclared TRAIN positions. Only the parent
    # reads cached features; the offline subprocess receives raw strings and the checkpoint.
    torch.set_num_threads(3)
    data = Dataset(reference / "cache" / "km.json")
    train = data.rows("train")
    rows = [train[i] for i in (0, len(train) // 2, -1)]
    pairs = [(r["sequence"], r["smiles"]) for r in rows]
    cached = [{ep: [] for ep in ENDPOINTS} for r in rows]
    with torch.inference_mode():
        for (seed, path, _), member in zip(members, packed["heads"], strict=True):
            ck = torch.load(path, map_location="cpu", weights_only=True)
            expected_scales = {
                ep: {name: ck["scalers"][ep][name] for name in ("mean", "std")} for ep in ENDPOINTS
            }
            tensors = ck["state_dict"]
            if (
                member["seed"] != seed
                or member["model"] != ck["config"]["model"]
                or member["scales"] != expected_scales
                or member["weights"].keys() != tensors.keys()
                or any(
                    member["weights"][name].dtype != value.dtype
                    or not torch.equal(member["weights"][name], value)
                    for name, value in tensors.items()
                )
            ):
                raise ValueError(
                    f"Packaged head differs from the frozen checkpoint for seed {seed}"
                )
            net = SharedFirst(ModelConfig(**ck["config"]["model"])).cuda().eval()
            net.load_state_dict(ck["state_dict"], strict=True)
            for i, row in enumerate(rows):
                out = net(to_device(data.batch([row]), "cuda"))
                for ep, z in out.items():
                    s = ck["scalers"][ep]
                    cached[i][ep].append((z * s["std"] + s["mean"]).item())
    del net, data, packed
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix="enz2prop-offline-") as tmp:
        env = dict(
            os.environ,
            HF_HOME=tmp,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--raw-probe", str(checkpoint)],
            cwd=tmp,
            env=env,
            input=json.dumps(pairs),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        raw = json.loads(p.stdout.splitlines()[-1])
    if len(raw) != len(rows) or any(set(item) != set(ENDPOINTS) for item in raw):
        raise ValueError("Incomplete raw-input smoke predictions")
    delta = {
        ep: max(
            abs(v[ep] - math.fsum(c[ep]) / len(seeds)) for v, c in zip(raw, cached, strict=True)
        )
        for ep in ENDPOINTS
    }
    if any(not math.isfinite(d) or d > 0.025 for d in delta.values()):
        raise ValueError(f"Raw/cached ensemble disagrees beyond 0.025 log10: {delta}")
    receipt = {
        "status": "complete",
        "validation_completion_sha256": sha256(run / "COMPLETE.json"),
        "checkpoint": binding(checkpoint),
        "bytes": checkpoint.stat().st_size,
        "seeds": seeds,
        "exact_selected_head_states": len(members),
        "weights_include": [
            "ESMC-600M" if ck["config"]["model"]["protein_encoder"] == "esmc_600m" else "ESM2-650M",
            "KERMT atom encoder",
            "three shared-first networks" if len(seeds) == 3 else "ten shared-first networks",
        ],
        "inputs": ["protein sequence", "substrate SMILES"],
        "outputs": list(ENDPOINTS),
        "target_space": "log10",
        "training_reference_library": False,
        "technical_train_pairs": len(rows),
        "raw_vs_cached_max_abs_log10": delta,
        "offline_empty_model_cache": True,
        "source_sha256": sha256(__file__),
    }
    if recovered_validation:
        receipt["validation_recovery_sha256"] = sha256(recovery_path)
    write_json(deploy / "COMPLETE.json", receipt, exclusive=True)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-probe", type=Path)
    parser.add_argument("--retained-run", type=Path)
    parser.add_argument("--recovered-validation", action="store_true")
    for flag in ("root", "reference", "protein", "molecule"):
        parser.add_argument("--" + flag, type=Path)
    args = parser.parse_args()
    if args.raw_probe:
        raw_probe(args.raw_probe)
    else:
        export_and_verify(
            args.root.resolve(),
            args.reference.resolve(),
            args.protein,
            args.molecule,
            recovered_validation=args.recovered_validation,
            retained_run=args.retained_run,
        )
