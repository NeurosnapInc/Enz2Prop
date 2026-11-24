"""Portable checkpoint bundles and explicit export of archived D01 state dictionaries."""

import math
from pathlib import Path
import torch

from .config import ENDPOINTS, from_dict
from .models.d01 import build_model
from .provenance import bound_path, read_json, sha256, write_json

SCHEMA = 1
CHEMELEON_SHA256 = "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651"


def validate_bundle(bundle, *, endpoint=None):
    if bundle.get("architecture") == "enz2prop":
        if (
            bundle["endpoints"] != list(ENDPOINTS)
            or endpoint not in ENDPOINTS
            or from_dict(bundle["config"]).model.name != "enz2prop"
        ):
            raise ValueError("Expected a joint model with all three measured endpoints")
        contracts = bundle["dataset_contracts"][endpoint]
        bundle = dict(
            bundle,
            endpoint=endpoint,
            scaler=bundle["scalers"][endpoint],
            provenance={"seed": bundle["seed"], **contracts},
        )
    if bundle.get("schema_version") != SCHEMA or bundle.get("endpoint") not in ENDPOINTS:
        raise ValueError("Unsupported checkpoint schema or endpoint")
    from_dict(bundle["config"])
    scale = bundle["scaler"]
    if not math.isfinite(scale["mean"]) or not math.isfinite(scale["std"]) or scale["std"] <= 0:
        raise ValueError("Invalid TRAIN scaler")
    if not bundle["state_dict"] or any(
        not torch.isfinite(v).all() for v in bundle["state_dict"].values()
    ):
        raise ValueError("Empty or nonfinite model state")
    if bundle["target_space"] != "log10":
        raise ValueError("Checkpoint target space must be log10")
    return bundle


def save_bundle(path, model, *, config, endpoint, scaler, chem_hparams, provenance, selection):
    value = {
        "schema_version": SCHEMA,
        "state_dict": model.state_dict(),
        "config": config.to_dict(),
        "endpoint": endpoint,
        "scaler": scaler,
        "chem_hparams": chem_hparams,
        "provenance": provenance,
        "selection": selection,
        "target_space": "log10",
    }
    validate_bundle(value)
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    torch.save(value, tmp)
    tmp.replace(path)


def load_bundle(path, *, expected_sha256, device="cpu", endpoint=None):
    if sha256(path) != expected_sha256:
        raise ValueError("Checkpoint hash mismatch")
    value = validate_bundle(
        torch.load(path, map_location="cpu", weights_only=True), endpoint=endpoint
    )
    config = from_dict(value["config"])
    if value.get("architecture") == "enz2prop":
        from .models.shared_first import Enz2Prop

        model = Enz2Prop(config.model)
    else:
        model, _ = build_model(config.model, chem_hparams=value["chem_hparams"])
    model.load_state_dict(value["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, value


def export_legacy(spec_path, output):
    """Remote-only conversion; no model construction or forward pass.

    Explicit bindings carry the endpoint, scaler and source/input identity that the
    archived checkpoint did not embed. Never infer them from a filename.
    """
    spec_path, output = Path(spec_path), Path(output)
    spec = read_json(spec_path)
    cp_path = bound_path(spec["checkpoint"], spec_path.parent)
    asset = bound_path(spec["chemeleon"], spec_path.parent)
    scaler_path = bound_path(spec["scalers"], spec_path.parent)
    input_lock = bound_path(spec["input_lock"], spec_path.parent)
    if sha256(asset) != CHEMELEON_SHA256:
        raise ValueError("Expected original public CheMeleon asset")
    cp = torch.load(cp_path, map_location="cpu", weights_only=True)
    if (
        sha256(input_lock) != cp["input_sha256"]
        or sha256(scaler_path) not in read_json(input_lock)["bindings"].values()
    ):
        raise ValueError("TRAIN scalers are not bound by this checkpoint's input lock")
    for key in ("source_sha256", "input_sha256", "epoch"):
        if cp[key] != spec[key]:
            raise ValueError(f"Legacy checkpoint identity mismatch: {key}")
    from .config import Config

    value = {
        "schema_version": SCHEMA,
        "state_dict": cp["model"],
        "config": Config().to_dict(),
        "endpoint": spec["endpoint"],
        "scaler": read_json(scaler_path)[spec["endpoint"]],
        "chem_hparams": torch.load(asset, map_location="cpu", weights_only=True)[
            "hyper_parameters"
        ],
        "provenance": {"legacy": spec, "export_spec_sha256": sha256(spec_path)},
        "selection": {"epoch": cp["epoch"], "mae": cp["mae"]},
        "target_space": "log10",
    }
    validate_bundle(value)
    # Exclusive output protects archived state and avoids silent reconversion.
    with output.open("xb") as handle:
        torch.save(value, handle)
    write_json(
        output.with_suffix(".receipt.json"),
        {
            "sha256": sha256(output),
            "legacy_sha256": spec["checkpoint"]["sha256"],
            "model_constructions": 0,
            "forwards": 0,
        },
        exclusive=True,
    )
