"""Run the three joint fits on the existing development split and audit their validation ensemble."""

import argparse
import json
import math
from pathlib import Path
import traceback

import numpy as np
import torch
from scipy.stats import spearmanr

from enz2prop.config import ENDPOINTS, from_dict, load_config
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


def finalize(data, root, reference_root, plan_sha, *, resume=False):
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
    results, comparisons = {}, {}
    prior_summary = read_json(reference_root / "RESULTS.json")
    prior_freeze = sha256(reference_root / "frozen.json")
    baseline_receipts = {}
    for ep in ENDPOINTS:
        # The summary stores metrics and audit values; the endpoint receipt owns
        # the row/label contract, frozen membership and metric definitions.
        prior_path = reference_root / f"{ep}-VAL.json"
        ref = read_json(prior_path)
        baseline_receipts[ep] = sha256(prior_path)
        if (
            ref["metrics"] != prior_summary[ep]["metrics"]
            or ref["decimal_audit"] != prior_summary[ep]["audit"]
            or ref["contract"] != data.contracts[ep]["val"]
            or ref["manifest_sha256"] != prior_freeze
            or ref["members"] != len(SEEDS)
            or ref["decimal_audit"]["status"] != "passed"
        ):
            raise ValueError(f"Width-256 reference mismatch for {ep}")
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
            or ref["contract"] != result["contract"]
            or ref["metrics"]["n"] != len(included)
            or any(
                result["metric_definitions"][m] != d for m, d in ref["metric_definitions"].items()
            )
            or result["decimal_audit"]["status"] != "passed"
        ):
            raise ValueError(f"Reference, rank or magnitude audit failed for {ep}")
        results[ep] = result
        base = dict(ref["metrics"])
        base.setdefault("mse", base["rmse"] ** 2)
        comparisons[ep] = {
            "joint": result["metrics"],
            "width256": base,
            "delta": {m: result["metrics"][m] - base[m] for m in METRICS},
        }
    compact = {
        "dataset_id": data.release,
        "plan_sha256": plan_sha,
        "split": "val",
        "seeds": list(SEEDS),
        "freeze_sha256": sha256(frozen),
        "baseline_freeze_sha256": prior_freeze,
        "baseline_results_sha256": sha256(reference_root / "RESULTS.json"),
        "baseline_endpoint_receipts": baseline_receipts,
        "selected": selected,
        "endpoints": comparisons,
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
    data = JointDataset(args.reference / "cache", args.reference)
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
    for rec in read_json(args.reference / "frozen.json")["references"].values():
        if from_dict(rec["config"]) != c:
            raise ValueError("Base training recipe differs from width-256 reference")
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
        "loss": "equal means of observed per-endpoint TRAIN-standardized SmoothL1 over an epoch",
        "selection": "earliest strictly lowest unweighted mean of three raw log10 validation MAEs",
        "epoch_cap": recipe.epochs,
        "max_updates_per_seed": math.ceil(count / recipe.batch_size) * recipe.epochs,
        "test_access": False,
        "molecular_encoder": KERMT_CONTRACT,
        "protein_encoder": ESMC_CONTRACT,
        "data_manifests": {ep: binding(ds.path) for ep, ds in data.views.items()},
        "baseline_manifest": binding(args.reference / "frozen.json"),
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
            fit_joint(c, data, seed, root / "fits" / str(seed), plan_sha)
        finalize(data, root, args.reference, plan_sha)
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
