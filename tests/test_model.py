"""Cached KERMT endpoint control across interaction widths."""

import pytest
import torch

from enz2prop.config import ModelConfig
from enz2prop.models.kermt import KermtEndpoint
from enz2prop.models.blocks import Exchange


@pytest.mark.parametrize("width", [64, 256])
def test_kermt_preserves_exchange_and_ignores_atom_padding(width):
    model = KermtEndpoint(
        ModelConfig(name="kermt_cached", protein_encoder="esmc_600m", interaction_width=width)
    )
    assert model.head[0].in_features == 6 * width
    assert all(
        block.p_att.head_width == block.a_att.head_width == width // 4 for block in model.exchange
    )
    assert model.a_stem[1].in_features == 800
    assert len(model.exchange) == 2 and all(type(block) is Exchange for block in model.exchange)
    model.eval()
    b = {
        "protein": torch.randn(2, 5, 1152),
        "protein_valid": torch.ones(2, 5, dtype=torch.bool),
        "atoms": torch.randn(2, 4, 800),
        "atom_valid": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).bool(),
    }
    original = model(b)
    b["atoms"] = b["atoms"].clone()
    b["atoms"][1, 2:] = 100
    torch.testing.assert_close(model(b), original)
    original.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
