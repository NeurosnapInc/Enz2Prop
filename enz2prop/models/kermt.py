"""Independent endpoint control with frozen KERMT atom features."""

import torch
from torch import nn

from ..contracts import KERMT_CONTRACT, PROTEIN_CONTRACTS
from .blocks import Exchange, Local, mask, mean, pool, scalar_head


class KermtEndpoint(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.name != "kermt_cached":
            raise ValueError("Expected a cached KERMT endpoint configuration")
        self.config = config
        c = config
        width = c.interaction_width
        protein_width = PROTEIN_CONTRACTS[c.protein_encoder]["width"]
        atom_width = KERMT_CONTRACT["width"]
        self.p_stem = nn.Sequential(nn.LayerNorm(protein_width), nn.Linear(protein_width, width))
        self.a_stem = nn.Sequential(nn.LayerNorm(atom_width), nn.Linear(atom_width, width))
        self.local = nn.ModuleList(
            [Local(d, c.dropout, width=width) for d in (1, 2)[: c.local_layers]]
        )
        self.exchange = nn.ModuleList(
            [Exchange(c.dropout, width=width) for _ in range(c.interaction_layers)]
        )
        if c.global_skips:
            self.p_skip = nn.Sequential(
                nn.LayerNorm(protein_width), nn.Linear(protein_width, width), nn.GELU()
            )
            self.a_skip = nn.Sequential(
                nn.LayerNorm(atom_width), nn.Linear(atom_width, width), nn.GELU()
            )
        self.head = scalar_head(width, c.global_skips, c.dropout)

    def forward(self, batch):
        rawp = batch["protein"]
        pv = batch["protein_valid"]
        rawa = batch["atoms"]
        av = batch["atom_valid"]
        p = mask(self.p_stem(rawp), pv)
        a = mask(self.a_stem(rawa), av)
        for layer in self.local:
            p = layer(p, pv)
        for layer in self.exchange:
            p, a = layer(p, a, pv, av)
        parts = [pool(p, pv), pool(a, av)]
        if self.config.global_skips:
            parts += [self.p_skip(mean(rawp, pv)), self.a_skip(mean(rawa, av))]
        return self.head(torch.cat(parts, -1))[:, 0]
