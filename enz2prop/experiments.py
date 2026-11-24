"""Explicit ablation plans, serial execution and matched saved-result comparisons."""

from pathlib import Path

from .config import ENDPOINTS, load_config, differences
from .provenance import read_json, write_json, sha256, source_record


def resolve_plan(path):
    """Resolve a finite listed plan. No implicit Cartesian sweeps or retries."""
    path = Path(path).resolve()
    spec = read_json(path)
    reference = load_config(path.parent / spec["reference"])
    resolved, ids, outputs = [], set(), set()
    for run in spec["runs"]:
        if not run["id"] or run["id"] in ids:
            raise ValueError("Duplicate/empty run id")
        ids.add(run["id"])
        config = load_config(path.parent / run["config"])
        output = (path.parent / run["output"]).resolve()
        if output in outputs:
            raise ValueError("Runs cannot share an output directory")
        outputs.add(output)
        seed = run["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid seed")
        dataset = (path.parent / run["dataset"]).resolve()
        if config.model.name == "enz2prop":
            if "molecule_checkpoint" in run or "chemeleon" in run:
                raise ValueError("Joint training uses the cached atom features in each dataset")
            inputs = {"dataset_manifests": {ep: sha256(dataset / f"{ep}.json") for ep in ENDPOINTS}}
        else:
            asset_key = "molecule_checkpoint" if "molecule_checkpoint" in run else "chemeleon"
            asset = (path.parent / run[asset_key]).resolve()
            inputs = {
                "dataset_sha256": sha256(dataset),
                asset_key: str(asset),
                f"{asset_key}_sha256": sha256(asset),
            }
        resolved.append(
            {
                "id": run["id"],
                "config": config.to_dict(),
                "reference_differences": differences(reference, config),
                "seed": seed,
                "dataset": str(dataset),
                **inputs,
                "output": str(output),
                "device": run["device"],
            }
        )
    if not resolved:
        raise ValueError("Plan must list at least one run")
    return {
        "schema_version": 1,
        "source": source_record(),
        "plan_sha256": sha256(path),
        "reference": reference.to_dict(),
        "runs": resolved,
    }


def execute_plan(plan, receipt):
    from .config import from_dict
    from .train import fit

    if plan["source"]["files"] != source_record()["files"]:
        raise ValueError("Harness source changed after plan resolution")

    # Admission receipt is written before the first construction. No retries/resume.
    for run in plan["runs"]:
        asset_key = "molecule_checkpoint" if "molecule_checkpoint" in run else "chemeleon"
        if Path(run["output"]).exists():
            raise FileExistsError(run["output"])
        if run["config"]["model"]["name"] == "enz2prop":
            current = {ep: sha256(Path(run["dataset"]) / f"{ep}.json") for ep in ENDPOINTS}
            if current != run["dataset_manifests"]:
                raise ValueError("Joint dataset manifest changed after plan resolution")
            continue
        if (
            sha256(run["dataset"]) != run["dataset_sha256"]
            or sha256(run[asset_key]) != run[f"{asset_key}_sha256"]
        ):
            raise ValueError("Plan input changed after resolution")
    write_json(receipt, plan, exclusive=True)
    for run in plan["runs"]:
        fit(
            from_dict(run["config"]),
            run["dataset"],
            run.get("molecule_checkpoint") or run.get("chemeleon"),
            run["output"],
            seed=run["seed"],
            device=run["device"],
        )


def compare(reference_path, candidate_path):
    reference, candidate = read_json(reference_path), read_json(candidate_path)
    if reference["contract"] != candidate["contract"]:
        raise ValueError("Comparison requires identical endpoint, rows, labels, masks and split")
    shared = set(reference["metrics"]) & set(candidate["metrics"]) - {"n"}
    for metric in shared:
        if reference["metric_definitions"][metric] != candidate["metric_definitions"][metric]:
            raise ValueError(f"Metric definitions differ: {metric}")
    if reference["metrics"]["n"] != candidate["metrics"]["n"]:
        raise ValueError("Observed row counts differ")
    return {
        "contract": reference["contract"],
        "reference_sha256": sha256(reference_path),
        "candidate_sha256": sha256(candidate_path),
        "deltas_candidate_minus_reference": {
            k: None
            if reference["metrics"][k] is None or candidate["metrics"][k] is None
            else candidate["metrics"][k] - reference["metrics"][k]
            for k in sorted(shared)
        },
    }
