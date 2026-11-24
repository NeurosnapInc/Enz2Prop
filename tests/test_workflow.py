"""Exercise fit -> bundle -> freeze -> inference with tiny synthetic tensors."""

import pytest
import torch
from torch import nn

from enz2prop import Predictor
from enz2prop import train, checkpoints
from enz2prop.contracts import KERMT_CONTRACT
from enz2prop.config import Config, ModelConfig, TrainConfig
from enz2prop.data import row_signature
from enz2prop.ensemble import freeze
from enz2prop.evaluate import evaluate_bundle
from enz2prop.provenance import binding, read_json, write_json, sha256


class EmptyGraph:
    def to(self, device):
        return self


class Tiny(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head = nn.Linear(2, 1)

    def forward(self, batch):
        return self.head(batch["x"])[:, 0]


class SyntheticData:
    endpoint = "km"
    manifest_sha256 = "synthetic"
    spec = {
        "dataset_id": "synthetic",
        "features_contract": {"encoder": "esm2_t33_650M_UR50D"},
        "graph_contract": KERMT_CONTRACT,
    }

    def __init__(self, *args):
        pass

    def rows(self, split):
        if split not in ("train", "val"):
            raise AssertionError("Training accessed terminal split")
        n, offset = (7, 0) if split == "train" else (5, 100)
        return [
            dict(
                row_index=i + offset,
                pair_id=str(i + offset),
                sequence_sha256="s",
                graph_key="g",
                observed=True,
                target=float(i),
            )
            for i in range(n)
        ]

    def contract(self, split, rows):
        return {
            "dataset_id": "synthetic",
            "endpoint": self.endpoint,
            "split": split,
            "target_space": "log10",
            "row_signature": row_signature(rows),
        }

    def batch(self, rows):
        return {
            "x": torch.tensor([[r["target"], 1.0] for r in rows]),
            "target": torch.tensor([r["target"] for r in rows]),
            "graph": EmptyGraph(),
        }


@pytest.fixture
def harness(monkeypatch, tmp_path):
    asset = tmp_path / "synthetic-asset.txt"
    asset.write_text("synthetic")
    monkeypatch.setitem(KERMT_CONTRACT, "weights", sha256(asset))
    monkeypatch.setattr(train, "Dataset", SyntheticData)

    monkeypatch.setattr(train, "KermtEndpoint", Tiny)
    monkeypatch.setattr(checkpoints, "KermtEndpoint", Tiny)
    cfg = Config(
        model=ModelConfig(name="kermt_cached", freeze_chem=False),
        training=TrainConfig(
            epochs=3,
            warmup_epochs=0,
            patience=2,
            preload_features=False,
            batch_size=4,
            microbatch=3,
        ),
    )
    return asset, cfg


def test_complete_fit_and_frozen_inference(harness, tmp_path):
    asset, cfg = harness
    members = []
    for seed in [0, 10]:
        out = tmp_path / f"seed{seed}"
        cp = train.fit(cfg, "synthetic", asset, out, seed=seed, device="cpu")
        complete = read_json(out / "COMPLETE.json")
        assert complete["counts"]["test_fw"] == 0
        assert complete["counts"]["optimizer_steps"] <= 6
        assert complete["counts"]["train_fw"] <= 9
        assert complete["checkpoint_sha256"] == sha256(cp)
        assert read_json(out / "best-val.json")["member"]["checkpoint_sha256"] == sha256(cp)
        members.append({"endpoint": "km", "seed": seed, "checkpoint": binding(cp)})
    spec = tmp_path / "selection.json"
    write_json(
        spec, {"dataset_id": "synthetic", "endpoints": ["km"], "seeds": [0, 10], "members": members}
    )
    manifest = tmp_path / "ensemble.json"
    freeze(spec, manifest)
    predictor = Predictor.from_manifest(manifest)
    data = SyntheticData()
    rows = data.rows("val")
    values = predictor.predict(rows, data=data)
    assert len(values["km"]) == len(rows)
    assert all(torch.isfinite(torch.tensor(values["km"])))
    with pytest.raises(FileExistsError):
        train.fit(cfg, "synthetic", asset, tmp_path / "seed0", seed=0, device="cpu")
    with pytest.raises(FileExistsError):
        freeze(spec, manifest)
    # Failure must occur before terminal labels or model construction.
    with pytest.raises(ValueError, match="frozen"):
        evaluate_bundle(cp, sha256(cp), data, "test", tmp_path / "test.json")


def test_earliest_strict_checkpoint_and_failure_receipt(harness, tmp_path, monkeypatch):
    asset, cfg = harness
    monkeypatch.setattr(train, "score", lambda *a, **kw: {"mae": 1.0})
    out = tmp_path / "ties"
    train.fit(cfg, "synthetic", asset, out, seed=0, device="cpu")
    complete = read_json(out / "COMPLETE.json")
    assert complete["selected"]["epoch"] == 1
    assert [x["improved"] for x in read_json(out / "history.json")] == [True, False, False]
    monkeypatch.setattr(train, "score", lambda *a, **kw: {"mae": None})
    bad = tmp_path / "failed"
    with pytest.raises(ValueError, match="undefined"):
        train.fit(cfg, "synthetic", asset, bad, seed=0, device="cpu")
    assert read_json(bad / "FAILED.json")["counts"]["factories"] == 1
    assert not (bad / "COMPLETE.json").exists()


def test_wrong_bundle_hash_rejected_before_loading(tmp_path):
    path = tmp_path / "not-a-checkpoint"
    path.write_text("not a checkpoint")
    with pytest.raises(ValueError, match="hash"):
        checkpoints.load_bundle(path, expected_sha256="wrong")
