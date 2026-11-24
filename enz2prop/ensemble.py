"""Explicit frozen membership and Decimal50 aggregation of saved log10 vectors."""

from decimal import Decimal, localcontext
import math
from pathlib import Path
import torch
import numpy as np

from .checkpoints import validate_bundle
from .config import ENDPOINTS
from .data import row_signature, validate_rows
from .evaluate import score
from .metrics import metric_definitions, decimal_audit
from .provenance import bound_path, binding, read_json, write_json, sha256


def freeze(spec_path, output):
    """Freeze an explicitly listed seed set before terminal evaluation; zero forwards."""
    spec_path = Path(spec_path)
    spec = read_json(spec_path)
    seeds, endpoints = spec["seeds"], spec["endpoints"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int for s in seeds)
        or not endpoints
        or len(set(endpoints)) != len(endpoints)
        or set(endpoints) - set(ENDPOINTS)
    ):
        raise ValueError("Explicit unique seeds and endpoints required")
    expected = {(ep, seed) for ep in endpoints for seed in seeds}
    seen, members, references = set(), [], {}
    for item in spec["members"]:
        key = item["endpoint"], item["seed"]
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate ensemble member")
        seen.add(key)
        path = bound_path(item["checkpoint"], spec_path.parent)
        cp = validate_bundle(
            torch.load(path, map_location="cpu", weights_only=True), endpoint=item["endpoint"]
        )
        if cp["endpoint"] != item["endpoint"]:
            raise ValueError("Checkpoint endpoint mismatch")
        provenance = cp["provenance"]
        origin = provenance.get("legacy", provenance)
        if origin.get("seed") != item["seed"]:
            raise ValueError("Checkpoint seed is not bound to selected member")
        contract = origin.get("dataset_id") or origin.get("train", {}).get("dataset_id")
        if contract != spec["dataset_id"]:
            raise ValueError("Dataset identity mismatch")
        reference = {
            "config": cp["config"],
            "scaler": cp["scaler"],
            "train": origin.get("train"),
            "val": origin.get("val"),
        }
        if key[0] in references and reference != references[key[0]]:
            raise ValueError("Members must use the same recipe, TRAIN scaler and split identities")
        references[key[0]] = reference
        members.append(
            {
                "endpoint": key[0],
                "seed": key[1],
                "checkpoint": binding(path),
                "weight": {"numerator": 1, "denominator": len(seeds)},
            }
        )
    if seen != expected:
        raise ValueError("Incomplete selected membership")
    value = {
        "schema_version": 1,
        "status": "frozen",
        "dataset_id": spec["dataset_id"],
        "target_space": "log10",
        "seeds": seeds,
        "endpoints": endpoints,
        "members": members,
        "references": references,
        "selection_spec_sha256": sha256(spec_path),
    }
    write_json(output, value, exclusive=True)
    return value


def read_manifest(path):
    value = read_json(path)
    if (
        value.get("schema_version") != 1
        or value.get("status") != "frozen"
        or value.get("target_space") != "log10"
    ):
        raise ValueError("Expected a frozen log10 ensemble manifest")
    seeds, endpoints = value["seeds"], value["endpoints"]
    keys = [(m["endpoint"], m["seed"]) for m in value["members"]]
    if (
        not seeds
        or not endpoints
        or len(set(seeds)) != len(seeds)
        or len(set(endpoints)) != len(endpoints)
        or set(endpoints) - set(ENDPOINTS)
        or len(keys) != len(set(keys))
        or set(keys) != {(ep, s) for ep in endpoints for s in seeds}
    ):
        raise ValueError("Invalid frozen membership")
    for m in value["members"]:
        if m["weight"] != {"numerator": 1, "denominator": len(seeds)}:
            raise ValueError("Only explicit uniform ensemble weights are supported")
    return value


def uniform_mean(vectors):
    if not vectors or any(len(v) != len(vectors[0]) for v in vectors):
        raise ValueError("Ensemble vector lengths differ")
    if any(not math.isfinite(x) for v in vectors for x in v):
        raise ValueError("Nonfinite ensemble input")
    with localcontext() as ctx:
        ctx.prec = 50
        return [
            float(sum((Decimal(str(v[i])) for v in vectors), Decimal(0)) / Decimal(len(vectors)))
            for i in range(len(vectors[0]))
        ]


def aggregate(
    manifest_path, prediction_paths, endpoint, output, *, names=("mae", "rmse", "r2", "spearman")
):
    manifest = read_manifest(manifest_path)
    members = [m for m in manifest["members"] if m["endpoint"] == endpoint]
    expected = {m["checkpoint"]["sha256"] for m in members}
    if not members or len(expected) != len(members) or len(prediction_paths) != len(members):
        raise ValueError("Expected exactly one saved vector per selected member")
    docs = [read_json(p) for p in prediction_paths]
    seen, contract = set(), docs[0]["contract"]
    for doc in docs:
        digest = doc["member"]["checkpoint_sha256"]
        if digest not in expected or digest in seen:
            raise ValueError("Duplicate or unexpected prediction member")
        seen.add(digest)
        validate_rows(doc["rows"])
        if (
            doc["contract"] != contract
            or contract["endpoint"] != endpoint
            or contract["dataset_id"] != manifest["dataset_id"]
            or contract["target_space"] != "log10"
            or row_signature(doc["rows"]) != contract["row_signature"]
            or len(doc["predictions"]) != len(doc["rows"])
        ):
            raise ValueError("Rows, labels, masks or evaluation contracts differ")
    pred = uniform_mean([doc["predictions"] for doc in docs])
    result = {
        "schema_version": 1,
        "contract": contract,
        "members": len(members),
        "manifest_sha256": sha256(manifest_path),
        "metrics": score(docs[0]["rows"], pred, names),
        "metric_definitions": metric_definitions(names),
        "aggregation": "uniform log10 mean; Decimal precision 50",
        "inputs": [binding(p) for p in prediction_paths],
    }
    rows = docs[0]["rows"]
    result["decimal_audit"] = decimal_audit(
        [float(np.float32(r["target"])) if r["observed"] else None for r in rows],
        pred,
        [r["observed"] for r in rows],
        result["metrics"],
    )
    write_json(output, result, exclusive=True)
    # Compact result intentionally omits per-row ensemble predictions.
    return result
