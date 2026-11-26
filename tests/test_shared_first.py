import pytest
import torch

from enz2prop.config import ENDPOINTS, ModelConfig, TrainConfig
from enz2prop.joint_inference import kermt_head
from enz2prop.joint_training import equal_endpoint_loss
from enz2prop.models.shared_first import Enz2Prop


@pytest.mark.parametrize(
    ("protein_encoder", "channels"), [("esmc_600m", 1152), ("esm2_t33_650M_UR50D", 1280)]
)
def test_joint_kermt_masks_padding_and_updates_observed_heads(protein_encoder, channels):
    torch.manual_seed(10)
    joint = Enz2Prop(
        ModelConfig(
            molecule_encoder="kermt",
            protein_encoder=protein_encoder,
            interaction_width=16,
            dropout=0,
        )
    ).eval()
    batch = {
        "protein": torch.randn(3, 8, channels),
        "atoms": torch.randn(3, 4, 800),
        "protein_valid": torch.arange(8)[None, :] < torch.tensor([8, 5, 3])[:, None],
        "atom_valid": torch.arange(4)[None, :] < torch.tensor([2, 4, 3])[:, None],
    }
    expected = joint(batch)
    original_head = kermt_head(
        {
            "name": "kermt_cached",
            "protein_encoder": protein_encoder,
            "interaction_width": 16,
            "freeze_chem": False,
            "dropout": 0,
        }
    ).eval()
    original_head.load_state_dict(joint.state_dict(), strict=True)
    assert not original_head.shared_exchange.p_att.sdpa
    for name, prediction in original_head(batch).items():
        torch.testing.assert_close(prediction, expected[name])
    for key, mask in (("protein", "protein_valid"), ("atoms", "atom_valid")):
        batch[key] = batch[key].masked_fill(~batch[mask].unsqueeze(-1), 100)
    for name, prediction in joint(batch).items():
        torch.testing.assert_close(prediction, expected[name])
    ep = ENDPOINTS[0]
    subset = joint(batch, {ep: torch.tensor([0, 2])})
    assert set(subset) == {ep}
    torch.testing.assert_close(subset[ep], expected[ep][[0, 2]])
    subset[ep].sum().backward()
    assert joint.shared_exchange.p_att.q.weight.grad.abs().sum() > 0
    assert joint.branches[ep].exchange.p_att.q.weight.grad.abs().sum() > 0
    assert all(p.grad is None for name in ENDPOINTS[1:] for p in joint.branches[name].parameters())


def test_epoch_loss_weights_endpoints_equally_with_missing_labels():
    counts = [4, 2, 1]
    scales = {ep: {"n": n} for ep, n in zip(ENDPOINTS, counts)}
    c = TrainConfig(loss="mse")
    totals = 0.0
    for start in (0, 2):
        pred, target = {}, {}
        for col, ep in enumerate(ENDPOINTS):
            n = max(0, min(start + 2, counts[col]) - start)
            if n:
                pred[ep] = torch.zeros(n)
                target[ep] = torch.full((n,), float(col + 1))
        totals += equal_endpoint_loss(pred, target, scales, 4, 2, c).item() / 2
    assert totals == pytest.approx((1 + 4 + 9) / 3)


@pytest.mark.parametrize("sdpa", [False, True])
def test_uniform_attention_is_the_mean_of_valid_values(sdpa):
    from enz2prop.models.blocks import Attention

    torch.manual_seed(17)
    att = Attention(0, width=8, sdpa=sdpa, uniform=True)
    query, values = torch.randn(1, 3, 8), torch.randn(1, 4, 8)
    qv, kv = torch.tensor([[True, True, False]]), torch.tensor([[True, False, True, False]])
    out = att(query, values, qv, kv)
    expected = att.out(att.v(values[:, [0, 2]]).mean(1))
    torch.testing.assert_close(out[0, :2], expected.expand(2, -1))
    assert out[0, 2].count_nonzero() == 0
    out.sum().backward()
    assert att.q.weight.grad is att.k.weight.grad is None
    assert att.v.weight.grad.abs().sum() > 0


def test_no_global_skips_zeroes_only_the_two_mean_inputs():
    from dataclasses import replace

    torch.manual_seed(18)
    cfg = ModelConfig(interaction_width=8, dropout=0)
    reference = Enz2Prop(cfg).eval()
    variant = Enz2Prop(replace(cfg, global_skips=False)).eval()
    variant.load_state_dict(reference.state_dict())
    features = {}

    def capture(which):
        def hook(module, args):
            features[which] = args[0].detach().clone()

        return hook

    for tag, net in (("reference", reference), ("variant", variant)):
        net.branches["km"].head.register_forward_pre_hook(capture(tag))
        net(
            {
                "protein": torch.ones(1, 3, 1280),
                "atoms": torch.ones(1, 2, 2048),
                "protein_valid": torch.ones(1, 3, dtype=torch.bool),
                "atom_valid": torch.ones(1, 2, dtype=torch.bool),
            }
        )
    width = cfg.interaction_width
    torch.testing.assert_close(
        features["reference"][:, : 4 * width], features["variant"][:, : 4 * width]
    )
    assert features["reference"][:, 4 * width :].count_nonzero() > 0
    assert features["variant"][:, 4 * width :].count_nonzero() == 0


def test_tied_exchange_accumulates_both_endpoints_gradients():

    torch.manual_seed(19)
    model = Enz2Prop(ModelConfig(interaction_width=8, dropout=0, tied_exchange=True))
    batch = {
        "protein": torch.randn(2, 3, 1280),
        "atoms": torch.randn(2, 2, 2048),
        "protein_valid": torch.ones(2, 3, dtype=torch.bool),
        "atom_valid": torch.ones(2, 2, dtype=torch.bool),
    }
    out = model(batch)
    weight = model.branches["km"].exchange.p_att.v.weight
    grads = [
        torch.autograd.grad(out[ep].sum(), weight, retain_graph=True)[0] for ep in ("km", "kcat")
    ]
    (out["km"] + out["kcat"]).sum().backward()
    assert all(g.count_nonzero() for g in grads)
    torch.testing.assert_close(weight.grad, grads[0] + grads[1])
    assert model.branches["km"].head is not model.branches["kcat"].head
