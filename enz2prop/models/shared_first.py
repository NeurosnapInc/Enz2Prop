"""One shared exchange followed by a private exchange and readout per endpoint."""

import torch
from torch import nn

from ..config import ENDPOINTS, ModelConfig
from ..contracts import ATOM_CONTRACTS
from ..contracts import KERMT_CONTRACT, PROTEIN_CONTRACTS
from .blocks import Exchange, Local, mask, mean, pool
from .d01 import scalar_head


class EndpointBranch(nn.Module):
    def __init__(self, width, dropout, protein_width, atom_width, config):
        super().__init__()
        self.exchange = Exchange(
            dropout, width=width, sdpa=config.name == "enz2prop", uniform=config.uniform_attention
        )
        self.global_skips = config.global_skips
        ad = atom_width
        self.p_skip = nn.Sequential(
            nn.LayerNorm(protein_width), nn.Linear(protein_width, width), nn.GELU()
        )
        self.a_skip = nn.Sequential(nn.LayerNorm(ad), nn.Linear(ad, width), nn.GELU())
        self.head = scalar_head(width, True, dropout)

    def forward(self, p, a, pv, av, protein_mean, atom_mean):
        p, a = self.exchange(p, a, pv, av)
        skips = (self.p_skip(protein_mean), self.a_skip(atom_mean))
        if not self.global_skips:
            skips = tuple(torch.zeros_like(value) for value in skips)
        parts = [pool(p, pv), pool(a, av), *skips]
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


class Enz2Prop(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        config = config or ModelConfig(name="enz2prop", freeze_chem=True)
        if config.name == "enz2prop":
            ad = ATOM_CONTRACTS[config.molecule_encoder]["width"]
        elif (config.name, config.local_layers, config.interaction_layers, config.global_skips) == (
            "kermt_cached",
            2,
            2,
            True,
        ):
            ad = KERMT_CONTRACT["width"]
        else:
            raise ValueError("Expected a joint Enz2Prop or archived Shared-first config")
        self.config = config
        w, drop = config.interaction_width, config.dropout
        pd = PROTEIN_CONTRACTS[config.protein_encoder]["width"]
        self.p_stem = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, w))
        self.a_stem = nn.Sequential(nn.LayerNorm(ad), nn.Linear(ad, w))
        self.local = nn.ModuleList(Local(d, drop, width=w) for d in (1, 2))
        self.shared_exchange = Exchange(
            drop, width=w, sdpa=config.name == "enz2prop", uniform=config.uniform_attention
        )
        self.branches = nn.ModuleDict(
            {ep: EndpointBranch(w, drop, pd, ad, config) for ep in ENDPOINTS}
        )
        if config.tied_exchange:
            for ep in ENDPOINTS[1:]:
                self.branches[ep].exchange = self.branches[ENDPOINTS[0]].exchange

    def forward(self, batch, rows_by_endpoint=None):
        """With row indices, only the corresponding observed targets activate each branch."""
        rawp, rawa = batch["protein"], batch["atoms"]
        pv, av = batch["protein_valid"], batch["atom_valid"]
        p, a = mask(self.p_stem(rawp), pv), mask(self.a_stem(rawa), av)
        for block in self.local:
            p = block(p, pv)
        p, a = self.shared_exchange(p, a, pv, av)
        inputs = (p, a, pv, av, mean(rawp, pv), mean(rawa, av))
        if rows_by_endpoint is None:
            return {ep: branch(*inputs) for ep, branch in self.branches.items()}
        return {
            ep: self.branches[ep](*(x.index_select(0, indices) for x in inputs))
            for ep, indices in rows_by_endpoint.items()
            if indices.numel()
        }


SharedFirst = Enz2Prop  # Historical Python import path.
