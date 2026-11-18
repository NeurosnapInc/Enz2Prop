import pytest
import torch

from enz2prop import checkpoints
from enz2prop.provenance import binding, write_json, read_json, sha256


def test_export_legacy_without_model_construction(tmp_path, monkeypatch):
    # Tiny synthetic serialization exercises the old on-disk schema only.
    cp, asset, scales = tmp_path / "old.pt", tmp_path / "public.pt", tmp_path / "scales.json"
    torch.save({"hyper_parameters": {"d_h": 2048, "d_v": 72, "d_e": 14, "depth": 6}}, asset)
    write_json(scales, {"km": {"mean": 1.0, "std": 2.0}})
    input_lock = tmp_path / "input-lock.json"
    write_json(input_lock, {"bindings": {str(scales): sha256(scales)}})
    torch.save(
        {
            "model": {"weight": torch.ones(1)},
            "source_sha256": "src",
            "input_sha256": sha256(input_lock),
            "epoch": 2,
            "mae": 0.5,
        },
        cp,
    )
    monkeypatch.setattr(checkpoints, "CHEMELEON_SHA256", sha256(asset))

    def no_model(*args, **kwargs):
        raise AssertionError("Export must not construct a model")

    monkeypatch.setattr(checkpoints, "build_model", no_model)
    spec = {
        "endpoint": "km",
        "seed": 0,
        "dataset_id": "synthetic",
        "checkpoint": binding(cp),
        "chemeleon": binding(asset),
        "scalers": binding(scales),
        "source_sha256": "src",
        "input_sha256": sha256(input_lock),
        "input_lock": binding(input_lock),
        "epoch": 2,
    }
    path = tmp_path / "export.json"
    write_json(path, spec)
    output = tmp_path / "bundle.pt"
    checkpoints.export_legacy(path, output)
    bundle = torch.load(output, weights_only=True)
    assert bundle["endpoint"] == "km" and bundle["scaler"]["std"] == 2.0
    assert read_json(output.with_suffix(".receipt.json"))["model_constructions"] == 0
    assert bundle["state_dict"]["weight"].item() == 1.0
    with pytest.raises(FileExistsError):
        checkpoints.export_legacy(path, output)
    spec["epoch"] = 3
    write_json(path, spec)
    with pytest.raises(ValueError, match="epoch"):
        checkpoints.export_legacy(path, tmp_path / "bad.pt")
