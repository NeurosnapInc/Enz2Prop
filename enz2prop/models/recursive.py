"""Root-independent enzyme-conditioned recursion on a ligand's bridge-block forest."""

import torch
from torch import nn

from ..config import ENDPOINTS
from ..features import ESMC_CONTRACT, KERMT_CONTRACT
from ..fragment_tree import BOND_DIM

WIDTH = 96
SLOTS = 16


class RecursivePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.residues = nn.Sequential(
            nn.LayerNorm(ESMC_CONTRACT["width"]), nn.Linear(ESMC_CONTRACT["width"], d + SLOTS)
        )
        self.atoms = nn.Sequential(
            nn.LayerNorm(KERMT_CONTRACT["width"]), nn.Linear(KERMT_CONTRACT["width"], d), nn.GELU()
        )
        self.fragment = nn.Sequential(nn.Linear(d + BOND_DIM + 1, d), nn.LayerNorm(d), nn.GELU())
        self.junction = nn.Linear(2 * d + BOND_DIM, d, bias=False)
        self.query = nn.Linear(d, SLOTS)
        self.transition = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.pool_gate = nn.Linear(d, 1)
        self.output = nn.Sequential(
            nn.Linear(3 * d, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, 3),
        )

    def forward(self, x, rows_by_endpoint=None):
        v, k = self.residues(x["protein"]).split((WIDTH, SLOTS), -1)
        weights = k.masked_fill(~x["protein_valid"].unsqueeze(-1), -torch.inf).softmax(1)
        memory = weights.transpose(1, 2).bmm(v)
        # Each fragment query mixes learned distributions over valid protein residues.
        atoms = self.atoms(x["atoms"].flatten(0, 1)[x["atom_rows"]])
        n = len(x["internal"])
        count = atoms.new_zeros(n, 1).index_add(0, x["block_ids"], torch.ones_like(atoms[:, :1]))
        summed = atoms.new_zeros(n, WIDTH).index_add(0, x["block_ids"], atoms)
        block = self.fragment(torch.cat((summed / count, count.log1p(), x["internal"]), -1))
        padded = atoms.new_zeros(x["atoms"].shape[0] * x["atoms"].shape[1] + 1, WIDTH).index_copy(
            0, x["atom_rows"] + 1, atoms
        )
        ends = padded[x["attachments"]].flatten(1)
        base = block[x["source_blocks"]] + self.junction(torch.cat((ends, x["edge_desc"]), 1))
        history = base.new_zeros(1, WIDTH)
        start = 0
        for count_at_level in x["level_sizes"]:
            group = slice(start, start + count_at_level)
            local = base[group]
            incoming = history[x["deps"][group]].sum(1) * x["inv_sqrt_degree"][group, None]
            query = self.query(local + incoming).softmax(-1)
            context = query[:, None, :].bmm(memory[x["event_sample"][group]])[:, 0, :]
            evidence = self.transition(incoming) + context
            message = self.norm(local + self.gate(local + evidence).sigmoid() * evidence.tanh())
            history = torch.cat((history, message), 0)
            start += count_at_level
        root = history[x["root_rows"]]
        batch = len(v)
        sample = x["block_sample"]
        gate = self.pool_gate(root).sigmoid()

        def pool(weights):
            total = root.new_zeros(batch, WIDTH).index_add(0, sample, weights * root)
            mass = root.new_zeros(batch, 1).index_add(0, sample, weights)
            return total / mass.clamp_min(1e-8)

        out = self.output(torch.cat((pool(torch.ones_like(gate)), pool(gate), memory.mean(1)), 1))
        if rows_by_endpoint is None:
            return {ep: out[:, i] for i, ep in enumerate(ENDPOINTS)}
        return {
            ep: out[rows_by_endpoint[ep], i]
            for i, ep in enumerate(ENDPOINTS)
            if ep in rows_by_endpoint
        }
