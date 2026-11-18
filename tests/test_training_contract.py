import random
import numpy as np
import pytest
import torch
from torch import nn

from enz2prop.config import TrainConfig
from enz2prop.data import train_scaler
from enz2prop.train import epoch_plans, rate_factor, make_optimizer, loss_sum


def test_plans_match_original_and_no_rng_side_effect():
    rng = random.Random(20)
    expected = []
    for _ in range(4):
        order = list(range(37))
        rng.shuffle(order)
        expected.append(order)
    plans = list(epoch_plans(20, 37, 4))
    assert [p.tolist() for p in plans] == expected
    assert all(p.dtype == np.int32 and sorted(p) == list(range(37)) for p in plans)


def test_schedule_and_decay_groups():
    cfg = TrainConfig()
    assert rate_factor(0, 10, cfg) == pytest.approx(0.1)
    assert rate_factor(29, 10, cfg) == pytest.approx(1)
    assert rate_factor(799, 10, cfg) == pytest.approx(0.1)
    model = nn.Module()
    model.chem = nn.Linear(3, 2)
    model.head = nn.Linear(2, 1)
    model.norm = nn.LayerNorm(2)
    opt = make_optimizer(model, cfg)
    assigned = {name: g for g in opt.param_groups for name in g["names"]}
    assert len(assigned) == len(list(model.parameters()))
    assert assigned["chem.weight"]["max_lr"] == 1e-5
    assert assigned["head.weight"]["max_lr"] == 3e-4
    assert assigned["norm.weight"]["weight_decay"] == 0
    assert assigned["head.weight"]["weight_decay"] == 1e-4


def test_microbatch_gradient_with_short_final_batch():
    cfg = TrainConfig()
    whole = nn.Linear(2, 1)
    micro = nn.Linear(2, 1)
    micro.load_state_dict(whole.state_dict())
    x, y = torch.randn(7, 2), torch.randn(7)
    (loss_sum(whole(x)[:, 0], y, cfg) / 7).backward()
    for start in range(0, 7, 4):
        (loss_sum(micro(x[start : start + 4])[:, 0], y[start : start + 4], cfg) / 7).backward()
    for a, b in zip(whole.parameters(), micro.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-6, atol=1e-7)


def test_scaler_uses_fp32_observed_train_population():
    rows = [
        dict(
            row_index=i, pair_id=str(i), sequence_sha256="s", graph_key="g", observed=True, target=v
        )
        for i, v in enumerate([1.0, 3.0])
    ]
    assert train_scaler(rows) == {"mean": 2.0, "std": 1.0, "n": 2}
    rows[0]["observed"] = False
    with pytest.raises(ValueError):
        train_scaler(rows)
