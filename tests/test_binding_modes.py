import math

import pytest
import torch

from enz2prop.binding_contacts import sparse_contacts
from enz2prop.binding_data import CHEM_DIM, chemical_anchors
from enz2prop.models.binding_modes import BindingModes, log_totals


def test_common_and_rare_mode_have_distinct_effects_on_turnover():
    occ = torch.tensor([[[math.log(9.0), 0.0]]])
    rate = torch.tensor([[[math.log(9.0), 0.0]]])
    mask = torch.ones_like(occ, dtype=torch.bool)
    for r, paired_expected in ((rate, 8.2), (rate.flip(-1), 1.8)):
        a, f = log_totals(occ, r, mask, True)
        torch.testing.assert_close((f - a).exp(), torch.tensor([paired_expected]))
        a, rbar = log_totals(occ, r, mask, False)
        torch.testing.assert_close(rbar.exp() / 2, torch.tensor([5.0]))
    occ.requires_grad_(True)
    a, f = log_totals(occ, rate, mask, True)
    (f - a).backward()
    assert occ.grad[0, 0, 0] > 0 and occ.grad[0, 0, 1] < 0


def test_rooted_features_preserve_atom_renumbering_stereo_and_isolated_ions():
    from rdkit import Chem

    m = Chem.MolFromSmiles("F[C@H](Cl)/C=C/F.[Na+]")
    n = m.GetNumAtoms()
    order = list(reversed(range(n)))
    a, x = chemical_anchors(m)
    b, y = chemical_anchors(Chem.RenumberAtoms(m, order))
    left = {tuple(pair): v for pair, v in zip(a.tolist(), x, strict=True)}
    for pair, val in zip(b.tolist(), y, strict=True):
        assert torch.equal(left[tuple(order[i] for i in pair)], val)
    assert sum(s == t for s, t in a.tolist()) == 1
    assert x.shape == (2 * m.GetNumBonds() + 1, CHEM_DIM)
    _, other = chemical_anchors(Chem.MolFromSmiles("F[C@@H](Cl)/C=C/F.[Na+]"))
    assert not torch.equal(x, other)


@pytest.mark.parametrize("arm", ["paired", "separate"])
def test_padding_chunk_boundaries_and_finite_gradients(arm):
    from enz2prop.config import ENDPOINTS

    torch.manual_seed(8)
    model = BindingModes(arm, {k: {"mean": 0.0, "std": 1.0} for k in ENDPOINTS})
    valid = torch.arange(275)[None, :] < torch.tensor([[7], [275]])
    av = torch.tensor([[True, False, False], [True, True, True]])
    anchors = torch.tensor([[[0, 0], [0, 0], [0, 0], [0, 0]], [[0, 1], [1, 0], [1, 2], [2, 1]]])
    mask = torch.tensor([[True, False, False, False], [True, True, True, True]])
    batch = {
        "protein": torch.randn(2, 275, 1152),
        "protein_valid": valid,
        "atoms": torch.randn(2, 3, 800),
        "atom_valid": av,
        "anchor": anchors,
        "anchor_valid": mask,
        "rooted": torch.randn(2, 4, CHEM_DIM),
        "neighbors": torch.zeros(2, 275, 8, dtype=torch.long),
        "contact_p": torch.zeros(2, 275, 8),
    }
    idx, w = sparse_contacts(torch.rand(275, 275))
    batch["neighbors"][1] = idx
    batch["contact_p"][1] = w
    alone = {
        k: v[:1, : 7 if k in ("protein", "protein_valid", "neighbors", "contact_p") else 1]
        for k, v in batch.items()
    }
    combined, delta = model(batch)
    one, _ = model(alone)
    torch.testing.assert_close(combined[:1], one, atol=1e-5, rtol=1e-5)
    assert delta.count_nonzero() == 0
    combined.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
