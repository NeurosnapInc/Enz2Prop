"""Freeze-gated TRAIN, held-out, OOD, validation diagnostics and offline checkpoint export."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch
from scipy.stats import spearmanr

from enz2prop.binding_contacts import ContactEncoder
from enz2prop.binding_data import BindingDataset
from enz2prop.binding_inference import BindingPredictor, pack
from enz2prop.binding_training import predict
from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset, row_signature, to_device
from enz2prop.ensemble import read_manifest, uniform_mean
from enz2prop.evaluate import score
from enz2prop.joint_training import METRICS
from enz2prop.metrics import decimal_audit
from enz2prop.models.binding_modes import ARMS, BindingModes
from enz2prop.provenance import (
    binding,
    bound_path,
    read_json,
    runtime_record,
    sha256,
    source_record,
    write_json,
)
from enz2prop.train import set_seed
from binding_diagnostics import study

SEEDS = (0, 10, 20)
HELD_REFS = {
    "rows.json": "1a2b47e7ab6b2698faccd181f77d553abdfebb1310f9292ffba42aafb47656ea",
    "RESULTS.json": "3e803b184e13327ea3ff1313f089c620c8ab4d587c0ee633e051f57ab9b6f952",
    "OOD.json": "13844c870a6485dab69bac3000384d28512612d98e5afeba3a934bec07faf480",
    "ood-membership.json": "c707806c003c738a93de7259204a955f1da92093751d6bd7ce1bca435e3cfcc9",
    "km-spec.json": "2f3e8dbef029182ea359414d124fdf8ce9b7680ef1beb3bdd7caa6ee6216b363",
    "kcat-spec.json": "98e55cbed1a93b310468ab222af2aaf3cd07ef97535fff3937b8420fe3b414c9",
    "kcat_over_km-spec.json": "6d9bb89d13d1288aae9aa3df8ed0ae756577500b927dfa226f6654dfeef9be86",
}


def frozen_check(root):
    plan = read_json(root / "PLAN.json")
    binding_all = read_json(root / "FROZEN_BOTH.json")
    if (
        (root / "training.exit").read_text().strip() != "0"
        or binding_all["fits"] != 6
        or binding_all["plan_sha256"] != sha256(root / "PLAN.json")
        or plan["source"] != source_record()["files"]
        or plan["runtime"] != runtime_record("cuda")
    ):
        raise ValueError("Invalid frozen comparison")
    checkpoints = {}
    for arm in ARMS:
        manifest = read_manifest(bound_path(binding_all["arms"][arm], root))
        done = read_json(bound_path(binding_all["validation"][arm], root))
        if (
            manifest["seeds"] != list(SEEDS)
            or done["audit"] != "passed"
            or done["test_forwards"] != 0
        ):
            raise ValueError("Invalid validation freeze")
        for seed in SEEDS:
            group = [m for m in manifest["members"] if m["seed"] == seed]
            ref = group[0]["checkpoint"]
            if len(group) != 3 or any(x["checkpoint"] != ref for x in group):
                raise ValueError("Invalid per-seed joint membership")
            path = bound_path(ref, root)
            if read_json(path.parent / "COMPLETE.json")["checkpoint_sha256"] != ref["sha256"]:
                raise ValueError("Checkpoint differs from completed fit")
            checkpoints[arm, seed] = ref
    if len({v["sha256"] for v in checkpoints.values()}) != 6:
        raise ValueError("Duplicate fitted head state")
    return plan, checkpoints


def read_model(arm, seed, ref, dev):
    cp = torch.load(ref["path"], map_location="cpu", weights_only=True)
    if (cp["arm"], cp["seed"], cp["scalers"]) != (arm, seed, dev.scalers):
        raise ValueError("Unexpected frozen model or scaler")
    model = BindingModes(arm, dev.scalers)
    model.load_state_dict(cp["state_dict"], strict=True)
    return model.cuda().requires_grad_(False).eval()


def package_check(root, base, data, checkpoints):
    deploy = root / "deployment"
    deploy.mkdir(exist_ok=True)
    cp = deploy / "Enz2Prop-binding-modes-uniform3.pt"
    if not cp.exists():
        pack(
            root,
            base.parent / "enz2prop-esmc600/encoder",
            base / "weights/kermt_contrastive_v2.0.pt",
            root / "contact-encoder",
            cp,
        )
    rows = [data.train[i] for i in (0, len(data.train) // 2, -1)]
    baseline = {}
    for arm in ARMS:
        vals = [
            predict(read_model(arm, s, checkpoints[arm, s], data), rows, data.inputs, "cuda", 1)
            for s in SEEDS
        ]
        baseline[arm] = {ep: uniform_mean([v[ep] for v in vals]) for ep in ENDPOINTS}
    with tempfile.TemporaryDirectory(prefix="binding-offline-") as tmp:
        env = dict(
            os.environ,
            HF_HOME=tmp,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        ret = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--raw-probe", str(cp)],
            cwd=tmp,
            env=env,
            input=json.dumps([(r["sequence"], r["smiles"]) for r in rows]),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
    raw = json.loads(ret.stdout.splitlines()[-1])
    errors = {
        a: {
            ep: max(abs(r[a][ep] - p) for r, p in zip(raw, baseline[a][ep], strict=True))
            for ep in ENDPOINTS
        }
        for a in ARMS
    }
    if any(not math.isfinite(x) or x > 0.025 for e in errors.values() for x in e.values()):
        raise ValueError(f"Offline checkpoint differs from selected ensemble: {errors}")
    write_json(
        deploy / "COMPLETE.json",
        {
            "status": "passed",
            "checkpoint": binding(cp),
            "frozen": binding(root / "FROZEN_BOTH.json"),
            "technical_raw_train_cases": len(rows),
            "max_abs_log10": errors,
            "empty_hf_cache": True,
            "raw_inputs": ["sequence", "smiles"],
        },
        exclusive=True,
    )


def heldout(root, base, data, plan):
    h = base / "heldout"
    out = root / "evaluation"
    for name, digest in HELD_REFS.items():
        if sha256(h / name) != digest:
            raise ValueError(f"Heldout reference changed: {name}")
    common = read_json(h / "rows.json")
    views = {ep: Dataset(h / f"{ep}-spec.json") for ep in ENDPOINTS}
    rows = {ep: d.rows("test") for ep, d in views.items()}
    refs = read_json(h / "RESULTS.json")["endpoints"]
    ids = [r["pair_id"] for r in common]
    if len(common) != 3726 or len(set(ids)) != len(ids):
        raise ValueError("Wrong common test set")
    for ep, ds in views.items():
        if (
            ds.contract("test", rows[ep]) != refs[ep]["contract"]
            or ds.spec["features_contract"] != plan["protein_encoder"]
            or ds.spec["graph_contract"] != plan["molecular_encoder"]
            or ds.spec["features"] != views["km"].spec["features"]
            or ds.spec["graphs"] != views["km"].spec["graphs"]
        ):
            raise ValueError("Test contract changed")
        for r, original in zip(rows[ep], common, strict=True):
            if (
                any(
                    r[k] != original[k]
                    for k in ("row_index", "pair_id", "sequence_sha256", "graph_key")
                )
                or r["observed"] != original["observed"][ep]
                or r["target"] != original["targets"][ep]
            ):
                raise ValueError("Test raw identities, labels or masks differ")
    subsets = {"Random test": list(range(len(common)))}
    position = {k: i for i, k in enumerate(ids)}
    cohorts = read_json(h / "ood-membership.json")
    if set(cohorts) != {"40", "60", "80", "99"}:
        raise ValueError("Unexpected OOD cutoffs")
    for c, members in cohorts.items():
        if len(set(members)) != len(members):
            raise ValueError("Duplicate OOD membership")
        subsets["OOD" + c] = sorted(position[i] for i in members)
    ds = views["km"]
    ds.resident_features("cuda")
    bank = data.registers
    seq = {}
    for r in common:
        key, raw = r["sequence_sha256"], r["sequence"]
        if hashlib.sha256(raw.encode()).hexdigest() != key:
            raise ValueError("Changed test sequence")
        if key not in bank.contacts:
            seq[key] = raw
    write_json(
        out / "HELDOUT_INPUT_PLAN.json",
        {
            "frozen": binding(root / "FROZEN_BOTH.json"),
            "inputs": HELD_REFS,
            "missing_contact_sequences": len(seq),
            "reused_contact_sequences": len({r["sequence_sha256"] for r in common}) - len(seq),
            "new_esmc_or_kermt_calls": 0,
            "test_pairs": len(common),
        },
        exclusive=True,
    )
    if seq:
        encoder = ContactEncoder.from_assets(root / "contact-encoder", "cuda")
        for key, raw in sorted(seq.items()):
            bank.contacts[key] = encoder.neighbors(raw)
        del encoder
    bank.load_ligands(common, ds.store, "cuda")
    if any(
        len(ds.store.protein(r["sequence_sha256"])) != len(bank.contacts[r["sequence_sha256"]][0])
        for r in common
    ):
        raise ValueError("Test sequence tokens and contacts differ")

    def inputs(batch, device):
        identities = [
            {"sequence_sha256": r["sequence_sha256"], "graph_key": r["graph_key"]} for r in batch
        ]
        x = to_device(ds.batch(identities), device)
        del x["target"]
        return bank.augment(x, batch)

    return common, inputs, rows, subsets


def audited(rows, values, reference):
    y = [float(np.float32(r["target"])) if r["observed"] else None for r in rows]
    mask = [v is not None for v in y]
    keep = np.asarray(mask)
    met = score(rows, values, METRICS)
    audit = decimal_audit(y, values, mask, met)
    rank = float(spearmanr([v for v in y if v is not None], np.asarray(values)[keep]).statistic)
    ra = reference.get("decimal_audit", reference.get("audit"))
    if (
        audit["status"] != "passed"
        or ra["status"] != "passed"
        or met["n"] != reference["metrics"]["n"]
        or not math.isclose(rank, met["spearman"], abs_tol=1e-12, rel_tol=0)
    ):
        raise ValueError("Ensemble magnitude, rank or population audit failed")
    return {
        "metrics": met,
        "audit": audit,
        "row_signature": row_signature(rows),
        "n_pairs": len(rows),
        "reference_metrics": dict(reference["metrics"], mse=float(ra["values"]["mse"])),
    }


def finish(root, base):
    torch.set_num_threads(3)
    set_seed(0)
    plan, checkpoints = frozen_check(root)
    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    stage = {
        "frozen": binding(root / "FROZEN_BOTH.json"),
        "driver": binding(__file__),
        "analysis": binding(Path(__file__).with_name("binding_diagnostics.py")),
        "sets": ["Train", "Validation", "Random test", "OOD99", "OOD80", "OOD60", "OOD40"],
        "test_pairs": 3726,
        "development_pairs": 30176,
        "microbatch": 32,
        "test_batches_per_joint_member": 117,
        "train_batches_per_joint_member": 943,
        "additional_fits": 0,
        "ood_forwards": 0,
        "raw_checkpoint_technical_positions": [0, 15088, -1],
    }
    write_json(out / "PLAN.json", stage, exclusive=True)
    write_json(root / "study.json", study(root, base), exclusive=True)
    data = BindingDataset(base, root)
    data.preload("cuda")
    package_check(root, base, data, checkpoints)
    train_path = base / "train-eval/RESULTS.json"
    if sha256(train_path) != "6518f82a90ac13913a957e37747ea304d45d6e9d8796786351b84b4cedb8320b":
        raise ValueError("Train reference changed")
    train_ref = read_json(train_path)
    train_rows = {ep: ds.rows("train") for ep, ds in data.views.items()}
    train_idx = {r["pair_id"]: i for i, r in enumerate(data.train)}
    train_pos = {ep: [train_idx[r["pair_id"]] for r in rr] for ep, rr in train_rows.items()}
    summary = {
        a: {
            ep: {
                "Validation": {
                    "metrics": read_json(root / a / f"{ep}-val.json")["metrics"],
                    "receipt": binding(root / a / f"{ep}-val.json"),
                }
            }
            for ep in ENDPOINTS
        }
        for a in ARMS
    }
    vector_refs = []
    for split in ("train", "test"):
        if split == "train":
            inputs, items = data.inputs, data.train
        else:
            items, inputs, test_rows, subsets = heldout(root, base, data, plan)
            ref = read_json(base / "heldout/RESULTS.json")["endpoints"]
            ood = read_json(base / "heldout/OOD.json")["endpoints"]
        for arm in ARMS:
            vectors = []
            for s in SEEDS:
                key = checkpoints[arm, s]
                net = read_model(arm, s, key, data)
                preds = predict(net, items, inputs, "cuda", 32)
                path = out / f"{arm}-{s}-{split}.json"
                write_json(
                    path,
                    {
                        "seed": s,
                        "arm": arm,
                        "checkpoint": key,
                        "frozen": stage["frozen"],
                        "predictions": preds,
                    },
                    exclusive=True,
                )
                vectors.append(preds)
                vector_refs.append(binding(path))
                del net
            for ep in ENDPOINTS:
                means = uniform_mean([v[ep] for v in vectors])
                if split == "train":
                    rr = train_rows[ep]
                    if data.views[ep].contract("train", rr) != train_ref[ep]["contract"]:
                        raise ValueError("Train reference contract changed")
                    summary[arm][ep]["Train"] = audited(
                        rr, [means[i] for i in train_pos[ep]], train_ref[ep]
                    )
                else:
                    for label, ix in subsets.items():
                        rr = [test_rows[ep][i] for i in ix]
                        reference = ref[ep] if label == "Random test" else ood[ep][label]
                        summary[arm][ep][label] = audited(rr, [means[i] for i in ix], reference)
            print(f"{arm} {split} audited", flush=True)
    write_json(out / "METRICS.json", summary, exclusive=True)
    write_json(
        root / "COMPLETE.json",
        {
            "campaign": root.name,
            "status": "complete",
            "audited_cells": 42,
            "fits": 6,
            "seeds": list(SEEDS),
            "arms": list(ARMS),
            "dataset_id": data.release,
            "freeze": stage["frozen"],
            "metrics": binding(out / "METRICS.json"),
            "deployment": binding(root / "deployment/COMPLETE.json"),
            "diagnostics": binding(root / "study.json"),
            "plan": binding(root / "PLAN.json"),
            "terminal_plan": binding(out / "PLAN.json"),
            "source_vectors": vector_refs,
        },
        exclusive=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("reference", type=Path, nargs="?")
    p.add_argument("--raw-probe", type=Path)
    a = p.parse_args()
    if a.raw_probe:
        torch.set_num_threads(3)
        set_seed(0)
        model = BindingPredictor(a.raw_probe, "cuda")
        print(json.dumps([model.predict(s, m) for s, m in json.load(sys.stdin)], allow_nan=False))
    else:
        try:
            finish(a.root.resolve(), a.reference.resolve())
        except Exception:
            write_json(
                a.root / "EVALUATION_FAILED.json", {"error": traceback.format_exc()}, exclusive=True
            )
            raise
