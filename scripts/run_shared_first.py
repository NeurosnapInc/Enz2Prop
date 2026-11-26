"""Reproduce the three-seed ESMC-600M/KERMT joint model on the paper split."""

import argparse
import json
import math
from pathlib import Path
import traceback

import numpy as np
import torch
from scipy.stats import spearmanr

from enz2prop.config import ENDPOINTS, load_config
from enz2prop.ensemble import aggregate, uniform_mean
from enz2prop.features import ESMC_CONTRACT, KERMT_CONTRACT
from enz2prop.joint_data import JointDataset
from enz2prop.joint_training import METRICS, fit_joint
from enz2prop.provenance import (
    binding,
    read_json,
    runtime_record,
    sha256,
    source_record,
    write_json,
)

SEEDS = (0, 10, 20)


def save_or_verify(path, contents, *, resume):
    if resume and path.exists():
        if read_json(path) != contents:
            raise ValueError(f"Previously saved receipt differs: {path.name}")
    else:
        write_json(path, contents, exclusive=True)


def finalize(data, root, plan_sha, *, resume=False):
    members = []
    selected = {}
    for seed in SEEDS:
        d = root / "fits" / str(seed)
        done = read_json(d / "COMPLETE.json")
        cp = binding(d / "best.pt")
        history = read_json(d / "history.json")
        earliest = min(history, key=lambda rec: rec["macro_mae"])
        if (
            done["plan_sha256"] != plan_sha
            or done["checkpoint_sha256"] != cp["sha256"]
            or done["seed"] != seed
            or done["test_forwards"] != 0
            or done["selected"]["epoch"] != earliest["epoch"]
        ):
            raise ValueError("Invalid selected joint checkpoint")
        for ep in ENDPOINTS:
            if done["prediction_sha256"][ep] != sha256(d / f"best-val-{ep}.json"):
                raise ValueError(f"Invalid saved predictions for {ep}")
            members.append(
                {
                    "endpoint": ep,
                    "seed": seed,
                    "checkpoint": cp,
                    "weight": {"numerator": 1, "denominator": len(SEEDS)},
                }
            )
        selected[str(seed)] = {
            "epochs": len(history),
            "selected_epoch": earliest["epoch"],
            "mae": {ep: earliest["metrics"][ep]["mae"] for ep in ENDPOINTS},
        }
    frozen = root / "frozen.json"
    save_or_verify(
        frozen,
        {
            "schema_version": 1,
            "status": "frozen",
            "target_space": "log10",
            "dataset_id": data.release,
            "seeds": list(SEEDS),
            "endpoints": list(ENDPOINTS),
            "members": members,
            "plan_sha256": plan_sha,
        },
        resume=resume,
    )
    results = {}
    for ep in ENDPOINTS:
        paths = [root / "fits" / str(s) / f"best-val-{ep}.json" for s in SEEDS]
        result_path = root / f"{ep}-val.json"
        if resume and result_path.exists():
            result = read_json(result_path)
            if (
                result["inputs"] != [binding(p) for p in paths]
                or result["manifest_sha256"] != sha256(frozen)
                or result["members"] != len(SEEDS)
            ):
                raise ValueError(f"Previously saved ensemble inputs differ for {ep}")
        else:
            result = aggregate(frozen, paths, ep, result_path, names=METRICS)
        docs = [read_json(path) for path in paths]
        pred = uniform_mean([doc["predictions"] for doc in docs])
        included = [i for i, r in enumerate(data.validation[ep]) if r["observed"]]
        truth = [float(np.float32(data.validation[ep][i]["target"])) for i in included]
        rank = float(spearmanr(truth, [pred[i] for i in included]).statistic)
        if (
            not math.isclose(rank, result["metrics"]["spearman"], rel_tol=0, abs_tol=1e-12)
            or result["contract"] != data.contracts[ep]["val"]
            or result["metrics"]["n"] != len(included)
            or result["decimal_audit"]["status"] != "passed"
        ):
            raise ValueError(f"Validation rank or magnitude audit failed for {ep}")
        results[ep] = result
    compact = {
        "dataset_id": data.release,
        "plan_sha256": plan_sha,
        "split": "val",
        "seeds": list(SEEDS),
        "freeze_sha256": sha256(frozen),
        "selected": selected,
        "endpoints": {ep: results[ep]["metrics"] for ep in ENDPOINTS},
        "audit": "passed",
        "test_forwards": 0,
        "fits": len(SEEDS),
    }
    save_or_verify(root / "RESULTS.json", results, resume=resume)
    save_or_verify(root / "COMPLETE.json", compact, resume=resume)
    print(json.dumps(compact, indent=2), flush=True)


def run(args):
    torch.set_num_threads(3)
    c = load_config(args.config)
    registered = (
        Path(__file__).resolve().parents[1] / "configs/ablations/joint/esmc-600m-kermt.toml"
    )
    if c != load_config(registered):
        raise ValueError("This reproduction uses the ESMC-600M/KERMT joint config")
    data = JointDataset(args.reference / "cache", model=c.model)
    frozen = read_json(args.reference / "frozen.json")
    if (
        frozen["status"] != "frozen"
        or frozen["dataset_id"] != data.release
        or frozen["seeds"] != list(SEEDS)
        or tuple(frozen["endpoints"]) != ENDPOINTS
    ):
        raise ValueError("Unexpected frozen benchmark split")
    for ep in ENDPOINTS:
        ref = frozen["references"][ep]
        if ref["scaler"] != data.scalers[ep] or any(
            ref[split] != expected for split, expected in data.contracts[ep].items()
        ):
            raise ValueError(f"Benchmark rows, masks, labels or training scaler differ for {ep}")
    count = len(data.train)
    recipe = c.training
    if (
        c.model.interaction_width != 256
        or recipe.microbatch != recipe.batch_size
        or count != 30176
        or len(data.val) != 3353
    ):
        raise ValueError("Unexpected width, batch configuration, or registered split")
    if (
        sha256(args.protein_weights)
        != "526573c304b7718f9cfd2a8adf79638feb6752eb38056968bf21d9036b7882ce"
        or sha256(args.atom_weights) != KERMT_CONTRACT["weights"]
    ):
        raise ValueError("Frozen encoder identity mismatch")
    plan = {
        "architecture": "shared_first_v1",
        "recipe": c.to_dict(),
        "seeds": list(SEEDS),
        "fit_count": 3,
        "training_pairs": count,
        "validation_pairs": len(data.val),
        "scalers": data.scalers,
        "contracts": data.contracts,
        "dataset_id": data.release,
        "split_manifest": binding(args.reference / "frozen.json"),
        "loss": "equal means of observed per-endpoint TRAIN-standardized SmoothL1 over an epoch",
        "selection": "earliest strictly lowest unweighted mean of three raw log10 validation MAEs",
        "epoch_cap": recipe.epochs,
        "max_updates_per_seed": math.ceil(count / recipe.batch_size) * recipe.epochs,
        "test_access": False,
        "molecular_encoder": KERMT_CONTRACT,
        "protein_encoder": ESMC_CONTRACT,
        "data_manifests": {ep: binding(ds.path) for ep, ds in data.views.items()},
        "source": source_record()["files"],
        "driver": binding(__file__),
        "runtime": runtime_record("cuda"),
        "config": binding(args.config),
    }
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "PLAN.json", plan, exclusive=True)
    plan_sha = sha256(root / "PLAN.json")
    try:
        print("Loading verified frozen atom and residue features into VRAM", flush=True)
        data.preload("cuda")
        for seed in SEEDS:
            fit_joint(
                c, data, seed, root / "fits" / str(seed), plan_sha, architecture="shared_first_v1"
            )
        finalize(data, root, plan_sha)
    except Exception:
        write_json(
            root / "FAILED.json",
            {"error": traceback.format_exc(), "plan_sha256": plan_sha},
            exclusive=True,
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "reference", "protein-weights", "atom-weights", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
