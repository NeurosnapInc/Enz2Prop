"""Fit one registered three-seed arm and score its frozen ensemble from saved vectors."""

import argparse
from pathlib import Path

import torch

from enz2prop.config import ENDPOINTS, load_config
from enz2prop.data import Dataset
from enz2prop.ensemble import aggregate, freeze
from enz2prop.provenance import (
    binding,
    read_json,
    runtime_record,
    sha256,
    source_record,
    write_json,
)
from enz2prop.train import fit

SEEDS = (0, 10, 20)


def run(config_path, data_dir, asset, output):
    config = load_config(config_path)
    torch.set_num_threads(3)
    output = output.resolve()
    data = {ep: Dataset(data_dir / f"{ep}.json") for ep in ENDPOINTS}
    release = data[ENDPOINTS[0]].spec["dataset_id"]
    assert all(ds.endpoint == ep and ds.spec["dataset_id"] == release for ep, ds in data.items())
    if any(set(ds.spec["splits"]) != {"train", "val"} for ds in data.values()):
        raise ValueError(
            "The width benchmark requires the original training and validation manifests"
        )
    plan = {
        "source": source_record()["files"],
        "driver": binding(__file__),
        "config": config.to_dict(),
        "asset": binding(asset),
        "runtime": runtime_record("cuda"),
        "datasets": {ep: binding(ds.path) for ep, ds in data.items()},
        "release": release,
        "score_split": "val",
        "seeds": list(SEEDS),
        "fits": len(SEEDS) * len(ENDPOINTS),
        "max_epochs_per_fit": config.training.epochs,
        "test_access": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "ARM_PLAN.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Registered arm inputs, source or runtime changed")
    else:
        write_json(plan_path, plan, exclusive=True)
    store = None
    if config.training.preload_features:
        store = data[ENDPOINTS[0]].resident_features("cuda")
        for ds in data.values():
            ds.resident_features("cuda", shared=store)
    members = []
    for seed in SEEDS:
        for ep, ds in data.items():
            directory = output / "fits" / ep / str(seed)
            if not directory.exists():
                print(f"Training {ep} seed {seed}", flush=True)
                fit(config, ds.path, asset, directory, seed=seed, resident_store=store)
            done = read_json(directory / "COMPLETE.json")
            checkpoint = binding(directory / "best.pt")
            assert done["checkpoint_sha256"] == checkpoint["sha256"]
            assert done["validation_sha256"] == sha256(directory / "best-val.json")
            assert done["counts"]["test_fw"] == 0
            members.append({"endpoint": ep, "seed": seed, "checkpoint": checkpoint})

    selection = {
        "dataset_id": release,
        "seeds": list(SEEDS),
        "endpoints": list(ENDPOINTS),
        "members": members,
    }
    selection_path, manifest = output / "selection.json", output / "frozen.json"
    if not selection_path.exists():
        write_json(selection_path, selection, exclusive=True)
    assert read_json(selection_path) == selection
    if not manifest.exists():
        freeze(selection_path, manifest)
    assert read_json(manifest)["selection_spec_sha256"] == sha256(selection_path)
    results = {}
    for ep, ds in data.items():
        paths = [output / "fits" / ep / str(seed) / "best-val.json" for seed in SEEDS]
        result_path = output / f"{ep}-val.json"
        if not result_path.exists():
            aggregate(manifest, paths, ep, result_path)
        result = read_json(result_path)
        assert result["contract"] == ds.contract("val", ds.rows("val"))
        assert result["manifest_sha256"] == sha256(manifest)
        assert result["inputs"] == [binding(p) for p in paths]
        assert result["decimal_audit"]["status"] == "passed"
        results[ep] = result
        print(ep, result["metrics"], flush=True)
    write_json(output / "RESULTS.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "data-dir", "asset", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--split", choices=("val",), default="val")
    args = parser.parse_args()
    run(args.config, args.data_dir, args.asset, args.output)
