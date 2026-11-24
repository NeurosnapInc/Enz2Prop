"""Inference and saved prediction scoring share one masked metric path."""

import numpy as np
import torch
from pathlib import Path

from .data import to_device
from .contracts import ATOM_CONTRACTS, GRAPH_CONTRACT, KERMT_CONTRACT
from .metrics import evaluate_metrics
from .provenance import write_json


def predict_member(
    model,
    data,
    rows,
    scaler,
    *,
    device,
    microbatch=4,
    counts=None,
    count_key="forwards",
    endpoint=None,
):
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("microbatch must be positive")
    contract = getattr(data, "spec", {}).get("features_contract")
    if contract and model.config.protein_encoder != contract["encoder"]:
        raise ValueError("Model and dataset protein encoders differ")
    graph = getattr(data, "spec", {}).get("graph_contract")
    if model.config.name == "enz2prop":
        expected_graph = ATOM_CONTRACTS[model.config.molecule_encoder]
    else:
        expected_graph = KERMT_CONTRACT if model.config.name == "kermt_cached" else GRAPH_CONTRACT
    if graph and graph != expected_graph:
        raise ValueError("Model and dataset molecular encoders differ")
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), microbatch):
            if counts is not None:
                counts[count_key] += 1
            z = model(to_device(data.batch(rows[start : start + microbatch]), device))
            if model.config.name == "enz2prop":
                z = z[endpoint or data.endpoint]
            pred = z * scaler["std"] + scaler["mean"]
            if not torch.isfinite(pred).all() or pred.shape != (
                len(rows[start : start + microbatch]),
            ):
                raise ValueError("Invalid model output")
            predictions.extend(pred.cpu().tolist())
    return predictions


def score(rows, predictions, names=("mae", "rmse", "r2", "spearman")):
    return evaluate_metrics(
        [float(np.float32(r["target"])) if r["observed"] else None for r in rows],
        predictions,
        [r["observed"] for r in rows],
        names,
    )


def prediction_document(data, split, rows, predictions, *, member):
    if len(rows) != len(predictions):
        raise ValueError("Prediction count mismatch")
    return {
        "schema_version": 1,
        "contract": data.contract(split, rows),
        "member": member,
        "rows": [
            {
                k: r[k]
                for k in (
                    "row_index",
                    "pair_id",
                    "sequence_sha256",
                    "graph_key",
                    "observed",
                    "target",
                )
            }
            for r in rows
        ],
        "predictions": predictions,
    }


def evaluate_bundle(
    checkpoint,
    checkpoint_sha256,
    data,
    split,
    output,
    *,
    device="cpu",
    names=("mae", "rmse", "r2", "spearman"),
    frozen_manifest=None,
):
    from .checkpoints import load_bundle

    if Path(output).exists():
        raise FileExistsError(output)
    if split not in ("train", "val"):
        from .ensemble import read_manifest

        if frozen_manifest is None:
            raise ValueError(
                "Terminal splits require a frozen ensemble manifest before label access"
            )
        manifest = read_manifest(frozen_manifest)
        if manifest["dataset_id"] != data.spec["dataset_id"] or not any(
            m["checkpoint"]["sha256"] == checkpoint_sha256 and m["endpoint"] == data.endpoint
            for m in manifest["members"]
        ):
            raise ValueError("Terminal checkpoint is not a selected member of this dataset")
    model, value = load_bundle(
        checkpoint, expected_sha256=checkpoint_sha256, device=device, endpoint=data.endpoint
    )
    if value["endpoint"] != data.endpoint:
        raise ValueError("Checkpoint and dataset endpoints differ")
    rows = data.rows(split)
    pred = predict_member(model, data, rows, value["scaler"], device=device)
    doc = prediction_document(
        data, split, rows, pred, member={"checkpoint_sha256": checkpoint_sha256}
    )
    doc["metrics"] = score(rows, pred, names)
    write_json(output, doc, exclusive=True)
    return doc["metrics"]
