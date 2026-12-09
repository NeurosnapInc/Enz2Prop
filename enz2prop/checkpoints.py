"""Load an Enz2Prop checkpoint for one of its trained endpoints."""

import math
import torch

from .config import from_dict
from .models.shared_first import Enz2Prop
from .provenance import sha256

SCHEMA = 1


def validate_bundle(bundle, *, endpoint=None):
    if bundle.get("schema_version") != SCHEMA or bundle.get("architecture") not in (
        "enz2prop",
        "shared_first_v1",
    ):
        raise ValueError("Unsupported Enz2Prop checkpoint")
    config = from_dict(bundle["config"])
    if (
        bundle["endpoints"] != list(config.model.endpoints)
        or endpoint not in config.model.endpoints
    ):
        raise ValueError("Checkpoint endpoints disagree with the recipe or requested endpoint")
    if bundle["architecture"] == "shared_first_v1" and (
        config.model.molecule_encoder != "kermt" or config.model.single_task_endpoint is not None
    ):
        raise ValueError("Expected a joint KERMT checkpoint")
    scale = bundle["scalers"][endpoint]
    if not math.isfinite(scale["mean"]) or not math.isfinite(scale["std"]) or scale["std"] <= 0:
        raise ValueError("Invalid TRAIN scaler")
    if not bundle["state_dict"] or any(
        not torch.isfinite(v).all() for v in bundle["state_dict"].values()
    ):
        raise ValueError("Empty or nonfinite model state")
    if bundle["target_space"] != "log10":
        raise ValueError("Checkpoint target space must be log10")
    return dict(
        bundle,
        endpoint=endpoint,
        scaler=scale,
        provenance={"seed": bundle["seed"], **bundle["dataset_contracts"][endpoint]},
    )


def load_bundle(path, *, expected_sha256, device="cpu", endpoint=None):
    if sha256(path) != expected_sha256:
        raise ValueError("Checkpoint hash mismatch")
    value = validate_bundle(
        torch.load(path, map_location="cpu", weights_only=True), endpoint=endpoint
    )
    config = from_dict(value["config"])
    model = Enz2Prop(config.model, sdpa=value["architecture"] == "enz2prop")
    model.load_state_dict(value["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, value
