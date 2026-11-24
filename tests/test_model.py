"""Synthetic model contract, masking and ablation tests."""

import pytest
import torch

from chemprop.nn import BondMessagePassing
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem

from enz2prop.models.d01 import D01
from enz2prop.config import ModelConfig
from enz2prop.data import collate

HP = dict(d_v=72, d_e=14, d_h=2048, depth=6, bias=False, dropout=0.0, undirected=False)


def batch(lengths=(3, 5), width=1280):
    feat = SimpleMoleculeMolGraphFeaturizer()
    graphs = [feat(Chem.MolFromSmiles(s)) for s in ["CCO", "C"]]
    return collate([torch.randn(n, width) for n in lengths], graphs, [1.0, 2.0])


def test_reference_parameter_contract_and_gradients():
    model = D01(BondMessagePassing(**HP))
    assert sum(p.numel() for p in model.parameters()) == 13498117
    assert len(list(model.parameters())) == 114
    output = model(batch())
    assert output.shape == (2,) and torch.isfinite(output).all()
    output.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_padding_and_batch_invariance():
    model = D01(BondMessagePassing(**HP)).eval()
    b = batch()
    with torch.no_grad():
        original = model(b)
        padded = dict(b)
        padded["protein"] = torch.cat([b["protein"], torch.randn(2, 3, 1280)], dim=1)
        padded["protein_valid"] = torch.cat(
            [b["protein_valid"], torch.zeros(2, 3, dtype=torch.bool)], dim=1
        )
        torch.testing.assert_close(model(padded), original, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "config",
    [
        ModelConfig(global_skips=False),
        ModelConfig(interaction_layers=0),
        ModelConfig(freeze_chem=True),
    ],
)
def test_ablation_modules_and_gradients(config):
    model = D01(BondMessagePassing(**HP), config)
    model.train()
    assert hasattr(model, "p_skip") == config.global_skips
    assert len(model.exchange) == config.interaction_layers
    assert model.chem.training != config.freeze_chem
    model(batch()).sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    if config.freeze_chem:
        assert all(p.grad is None for p in model.chem.parameters())


def test_esmc_residue_width_in_both_protein_paths():
    model = D01(BondMessagePassing(**HP), ModelConfig(protein_encoder="esmc_600m"))
    assert len(model.exchange) == 2
    assert model.p_skip[1].in_features == model.p_stem[1].in_features == 1152
    values = model(batch(width=1152))
    assert values.shape == (2,) and torch.isfinite(values).all()


@pytest.mark.parametrize("width", [64, 256])
def test_kermt_preserves_exchange_and_ignores_atom_padding(width):
    from enz2prop.models.d01 import build_model
    from enz2prop.models.blocks import Exchange

    model, hp = build_model(
        ModelConfig(name="kermt_cached", protein_encoder="esmc_600m", interaction_width=width)
    )
    assert model.head[0].in_features == 6 * width
    assert all(
        block.p_att.head_width == block.a_att.head_width == width // 4 for block in model.exchange
    )
    assert model.chem is None and hp["width"] == 800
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
