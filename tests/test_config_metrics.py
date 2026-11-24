import math
from pathlib import Path
import pytest

from enz2prop.config import Config, TrainConfig, differences, load_config
from enz2prop.metrics import evaluate_metrics, register_metric, METRICS

ROOT = Path(__file__).resolve().parents[1]


def test_reference_and_ablation():
    reference = load_config(ROOT / "configs/reference/enz2prop.toml")
    candidate = load_config(ROOT / "configs/ablations/joint/no-global-skips.toml")
    assert reference == Config()
    assert differences(reference, candidate) == {
        "model.global_skips": {"reference": True, "candidate": False}
    }
    assert reference.model.global_skips


def test_typo_and_cycle_fail(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[training]\npatince = 12\n")
    with pytest.raises(TypeError):
        load_config(path)
    path.write_text('extends = "bad.toml"\n')
    with pytest.raises(ValueError, match="cycle"):
        load_config(path)
    with pytest.raises(ValueError):
        TrainConfig(epochs=2)


def test_metrics_masks_and_tied_ranks():
    value = evaluate_metrics([1, 2, 2, None], [2, 1, 1, 100], [True, True, True, False])
    assert value["n"] == 3
    assert value["mae"] == value["rmse"] == 1
    assert value["spearman"] == pytest.approx(-1)
    assert evaluate_metrics([1, 1], [2, 3])["r2"] is None
    assert evaluate_metrics([1, 2], [3, 3])["spearman"] is None
    assert evaluate_metrics([None], [1], [False])["mae"] is None
    with pytest.raises(ValueError):
        evaluate_metrics([1], [math.nan])
    with pytest.raises(ValueError):
        evaluate_metrics([1], [1, 2])


def test_extension_and_selection_independence():
    register_metric(
        "max_error_test", lambda y, p: max(abs(a - b) for a, b in zip(y, p)), direction="min"
    )
    try:
        assert evaluate_metrics([0, 1], [2, 5], names=["max_error_test"])["max_error_test"] == 4
        assert TrainConfig(metrics=["max_error_test"]).selection_metric == "mae"
        with pytest.raises(ValueError):
            register_metric("max_error_test", lambda y, p: 0, direction="min")
    finally:
        del METRICS["max_error_test"]
