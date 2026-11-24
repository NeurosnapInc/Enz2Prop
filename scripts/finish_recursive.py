"""Score precisely the frozen ensemble on the matched train, test and OOD populations."""

import argparse
from pathlib import Path

import torch
from cache_recursive import build
from check_recursive_export import check
from finish_binding_modes import HELD_REFS, audited
from run_shared_first import SEEDS
from enz2prop.config import ENDPOINTS
from enz2prop.data import Dataset, to_device
from enz2prop.ensemble import read_manifest, uniform_mean
from enz2prop.fragment_tree import ForestDataset, forest_batch
from enz2prop.models.recursive import RecursivePredictor
from enz2prop.provenance import binding, read_json, sha256, source_record, write_json
from enz2prop.recursive_inference import ARCH
from enz2prop.train import set_seed


@torch.inference_mode()
def member_predictions(checkpoint, rows, inputs):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RecursivePredictor().cuda().eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    values = {ep: [] for ep in ENDPOINTS}
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        pred = model(inputs(batch, "cuda"))
        for ep, z in pred.items():
            scale = ck["scalers"][ep]
            raw = z * scale["std"] + scale["mean"]
            if z.shape != (len(batch),) or not raw.isfinite().all():
                raise ValueError("Invalid terminal model predictions")
            values[ep].extend(raw.tolist())
    return values


def freeze(root, base):
    run = root / "run"
    plan = read_json(run / "PLAN.json")
    done = read_json(run / "COMPLETE.json")
    assert (
        (root / "training.exit").read_text().strip() == "0"
        and done["audit"] == "passed"
        and done["test_forwards"] == 0
    )
    assert (
        done["plan_sha256"] == sha256(run / "PLAN.json")
        and plan["source"] == source_record()["files"]
    )
    assert plan["reference"] == binding(base / "frozen.json")
    assert done["freeze_sha256"] == sha256(run / "frozen.json")
    fr = read_manifest(run / "frozen.json")
    assert (
        fr["seeds"] == list(SEEDS)
        and fr["dataset_id"] == done["dataset_id"]
        and len(fr["members"]) == 9
    )
    members = []
    for seed in SEEDS:
        d = run / "fits" / str(seed)
        path = d / "best.pt"
        ref = binding(path)
        selected = [m for m in fr["members"] if m["seed"] == seed]
        assert {m["endpoint"] for m in selected} == set(ENDPOINTS) and len(selected) == 3
        assert all(
            m["checkpoint"] == ref and m["weight"] == {"numerator": 1, "denominator": 3}
            for m in selected
        )
        assert read_json(d / "COMPLETE.json")["checkpoint_sha256"] == ref["sha256"]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert (
            ck["architecture"] == ARCH
            and ck["seed"] == seed
            and ck["plan_sha256"] == done["plan_sha256"]
            and ck["scalers"] == plan["scalers"]
        )
        members.append((seed, path, ref["sha256"]))
    assert len({s for _, _, s in members}) == 3
    return plan, members


def finish(root, base):
    torch.set_num_threads(3)
    set_seed(0)
    plan, members = freeze(root, base)
    run = root / "run"
    out = root / "evaluation"
    out.mkdir(exist_ok=False)
    write_json(
        out / "PLAN.json",
        {
            "frozen": binding(run / "frozen.json"),
            "training_plan": binding(run / "PLAN.json"),
            "driver": binding(__file__),
            "additional_fits": 0,
            "train_batches_per_member": 943,
            "test_batches_per_member": 117,
            "validation_forwards": 0,
            "ood_forwards": 0,
            "fixed_heldout_inputs": HELD_REFS,
        },
        exclusive=True,
    )
    score_frozen(root, base, plan, members)


def score_frozen(root, base, plan, members):
    run = root / "run"
    out = root / "evaluation"
    for name, digest in HELD_REFS.items():
        assert sha256(base / "heldout" / name) == digest
    build(root, base, heldout=True)
    data = ForestDataset(root / "cache", base)
    data.preload("cuda")
    train_rows = {ep: ds.rows("train") for ep, ds in data.views.items()}
    train_pos = {r["pair_id"]: i for i, r in enumerate(data.train)}
    train_ref = base / "train-eval/RESULTS.json"
    assert sha256(train_ref) == "6518f82a90ac13913a957e37747ea304d45d6e9d8796786351b84b4cedb8320b"
    train_ref = read_json(train_ref)
    held = base / "heldout"
    common = read_json(held / "rows.json")
    assert len(common) == 3726
    views = {ep: Dataset(root / "test-cache" / f"{ep}.json") for ep in ENDPOINTS}
    test_rows = {ep: ds.rows("test") for ep, ds in views.items()}
    test_ref = read_json(held / "RESULTS.json")["endpoints"]
    ood_ref = read_json(held / "OOD.json")["endpoints"]
    position = {r["pair_id"]: i for i, r in enumerate(common)}
    assert len(position) == len(common)
    ood = read_json(held / "ood-membership.json")
    assert set(ood) == {"40", "60", "80", "99"}
    subsets = {"Random test": list(range(len(common)))}
    for cutoff, ids in ood.items():
        assert len(set(ids)) == len(ids)
        subsets["OOD" + cutoff] = sorted(position[k] for k in ids)
    scores = {ep: {} for ep in ENDPOINTS}
    val_done = read_json(run / "COMPLETE.json")
    for ep in ENDPOINTS:
        val = read_json(run / f"{ep}-val.json")
        assert (
            val["decimal_audit"]["status"] == "passed"
            and val["manifest_sha256"] == val_done["freeze_sha256"]
        )
        assert (
            val["metrics"] == val_done["endpoints"][ep]["joint"]
            and val["contract"] == plan["contracts"][ep]["val"]
        )
        scores[ep]["Validation"] = {
            "metrics": val["metrics"],
            "receipt": binding(run / f"{ep}-val.json"),
            "audit": val["decimal_audit"],
        }
        assert data.contracts[ep]["train"] == train_ref[ep]["contract"]
        assert views[ep].contract("test", test_rows[ep]) == test_ref[ep]["contract"]
        for row, original in zip(test_rows[ep], common, strict=True):
            assert all(
                row[k] == original[k]
                for k in ("row_index", "pair_id", "graph_key", "sequence_sha256")
            )
            assert (
                row["observed"] == original["observed"][ep]
                and row["target"] == original["targets"][ep]
            )
    tview = views["km"]
    tview.resident_features("cuda")
    data.add_trees(common, tview.store)

    def test_inputs(rows, device):
        x = to_device(
            tview.batch([{k: r[k] for k in ("sequence_sha256", "graph_key")} for r in rows]), device
        )
        del x["target"]
        x.update(
            forest_batch([data.trees[r["graph_key"]] for r in rows], x["atoms"].shape[1], device)
        )
        return x

    vectors = []
    for split, rows, inputs in (("train", data.train, data.inputs), ("test", common, test_inputs)):
        all_members = []
        for seed, path, digest in members:
            preds = member_predictions(path, rows, inputs)
            v = out / f"{split}-{seed}.json"
            write_json(
                v,
                {"checkpoint_sha256": digest, "seed": seed, "split": split, "predictions": preds},
                exclusive=True,
            )
            vectors.append(binding(v))
            all_members.append(preds)
        for ep in ENDPOINTS:
            avg = uniform_mean([v[ep] for v in all_members])
            if split == "train":
                rr = train_rows[ep]
                scores[ep]["Train"] = audited(
                    rr, [avg[train_pos[r["pair_id"]]] for r in rr], train_ref[ep]
                )
            else:
                for label, ix in subsets.items():
                    ref = test_ref[ep] if label == "Random test" else ood_ref[ep][label]
                    scores[ep][label] = audited(
                        [test_rows[ep][i] for i in ix], [avg[i] for i in ix], ref
                    )
    write_json(out / "METRICS.json", scores, exclusive=True)
    write_json(
        out / "COMPLETE.json",
        {
            "cells": 21,
            "metrics": binding(out / "METRICS.json"),
            "vectors": vectors,
            "freeze": binding(run / "frozen.json"),
            "plan": binding(out / "PLAN.json"),
        },
        exclusive=True,
    )
    dep = root / "deployment"
    dep.mkdir(exist_ok=False)
    proof = check(root, base, data, members, dep / "Enz2Prop-recursive-uniform3.pt")
    write_json(dep / "COMPLETE.json", proof, exclusive=True)
    write_json(
        root / "COMPLETE.json",
        {
            "status": "complete",
            "campaign": root.name,
            "plan": binding(run / "PLAN.json"),
            "validation": binding(run / "COMPLETE.json"),
            "evaluation": binding(out / "COMPLETE.json"),
            "deployment": binding(dep / "COMPLETE.json"),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    finish(a.root.resolve(), a.base.resolve())
