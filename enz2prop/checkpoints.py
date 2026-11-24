"""Portable Enz2Prop and cached KERMT checkpoint bundles."""

import math
from pathlib import Path
import torch

from .config import ENDPOINTS, from_dict
from .contracts import KERMT_CONTRACT
from .models.kermt import KermtEndpoint
from .provenance import sha256

SCHEMA = 1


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
        if value["chem_hparams"] != KERMT_CONTRACT:
            raise ValueError("Checkpoint KERMT feature contract mismatch")
        model = KermtEndpoint(config.model)
    model.load_state_dict(value["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, value
