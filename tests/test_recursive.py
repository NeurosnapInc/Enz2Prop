import pytest
import torch
from rdkit import Chem

from enz2prop.config import ENDPOINTS
from enz2prop.fragment_tree import decompose, forest_batch
from enz2prop.models.recursive import RecursivePredictor


@pytest.mark.parametrize(
    "s,blocks,directed",
    [
        ("c1ccccc1", 1, 0),
        ("c1ccccc1CCO", 4, 6),
        ("CC(C)C", 4, 6),
        ("[Na+].[Cl-]", 2, 0),
        ("c1ccccc1-c1ccccc1", 2, 2),
        ("C1CCC2CCCCC2C1", 1, 0),
        ("C1CCC2(CC1)CCC2", 1, 0),
        ("[He]", 1, 0),
    ],
)
def test_forest(s, blocks, directed):
    t = decompose(s)
    assert len(t.roots) == blocks and len(t.source) == directed + blocks
    for i, p in enumerate(t.predecessors):
        p = p[p >= 0]
        assert (t.level[p] < t.level[i]).all()
        if i < directed:
            assert (i ^ 1) not in p
    if directed + blocks < 20:

        def visited(i):
            out = [int(t.source[i])]
            for j in t.predecessors[i]:
                if j >= 0:
                    out.extend(visited(j))
            return out

        for i in t.roots:
            v = visited(i)
            assert len(set(v)) == len(v)
            if "." not in s:
                assert sorted(v) == list(range(blocks))


def test_order_padding_and_gradients():
    torch.manual_seed(2)
    net = RecursivePredictor().eval()
    mol = Chem.MolFromSmiles("OCCc1ccccc1Cl")
    order = list(reversed(range(mol.GetNumAtoms())))
    permuted = Chem.RenumberAtoms(mol, order)
    alt = Chem.MolToSmiles(permuted, canonical=False)
    # SMILES serialization can change traversal order; RDKit gives the exact mapping.
    import ast

    serial = ast.literal_eval(permuted.GetProp("_smilesAtomOutputOrder"))
    t = decompose("OCCc1ccccc1Cl")
    t2 = decompose(alt)
    p = torch.randn(1, 9, 1152)
    a = torch.randn(1, len(order), 800)

    def batch(prot, atoms, trees):
        return dict(
            protein=prot,
            protein_valid=torch.ones(prot.shape[:2], dtype=torch.bool),
            atoms=atoms,
            **forest_batch(trees, atoms.shape[1], "cpu"),
        )

    before = net(batch(p, a, [t]))
    after = net(batch(p.repeat(2, 1, 1), torch.cat((a[:, [order[i] for i in serial]], a)), [t2, t]))
    for ep in ENDPOINTS:
        torch.testing.assert_close(before[ep].expand(2), after[ep], atol=2e-6, rtol=1e-5)
    sum(v.sum() for v in after.values()).backward()
    assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())
