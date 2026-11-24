import pytest
import torch

from enz2prop.config import ENDPOINTS, ModelConfig, TrainConfig
from enz2prop.joint_training import equal_endpoint_loss
from enz2prop.models.kermt import KermtEndpoint
from enz2prop.models.shared_first import SharedFirst


@pytest.mark.parametrize(
    ("protein_encoder", "channels"), [("esmc_600m", 1152), ("esm2_t33_650M_UR50D", 1280)]
)
def test_shared_first_matches_a_single_endpoint_with_its_weights(protein_encoder, channels):
    torch.manual_seed(10)
    c = ModelConfig(
        name="kermt_cached", protein_encoder=protein_encoder, interaction_width=16, dropout=0
    )
    original = KermtEndpoint(c).eval()
    joint = SharedFirst(c).eval()
    for name in ("p_stem", "a_stem", "local"):
        getattr(joint, name).load_state_dict(getattr(original, name).state_dict())
    joint.shared_exchange.load_state_dict(original.exchange[0].state_dict())
    for branch in joint.branches.values():
        branch.exchange.load_state_dict(original.exchange[1].state_dict())
        for name in ("head", "a_skip", "p_skip"):
            getattr(branch, name).load_state_dict(getattr(original, name).state_dict())
    batch = {
        "protein": torch.randn(3, 8, channels),
        "atoms": torch.randn(3, 4, 800),
        "protein_valid": torch.arange(8)[None, :] < torch.tensor([8, 5, 3])[:, None],
        "atom_valid": torch.arange(4)[None, :] < torch.tensor([2, 4, 3])[:, None],
    }
    expected = original(batch)
    for y in joint(batch).values():
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    ep = ENDPOINTS[0]
    subset = joint(batch, {ep: torch.tensor([0, 2])})
    assert set(subset) == {ep}
    torch.testing.assert_close(subset[ep], expected[[0, 2]])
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
