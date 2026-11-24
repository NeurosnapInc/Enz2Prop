"""D01 with archived state-dict names and explicit architectural ablations."""

import torch
from torch import nn

from ..config import ModelConfig
from ..features import PROTEIN_CONTRACTS, KERMT_CONTRACT
from .blocks import Local, Exchange, mask, mean, pool


def scalar_head(width, global_skips, dropout):
    return nn.Sequential(
        nn.Linear((6 if global_skips else 4) * width, width),
        nn.LayerNorm(width),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(width, width // 2),
        nn.LayerNorm(width // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(width // 2, 1),
    )


class D01(nn.Module):
    def __init__(self, chem, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        width = c.interaction_width
        protein_width = PROTEIN_CONTRACTS[c.protein_encoder]["width"]
        atom_width = KERMT_CONTRACT["width"] if c.name == "kermt_cached" else 2048
        self.chem = chem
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
        if c.freeze_chem:
            self.chem.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_chem:
            self.chem.eval()
        return self

    def forward(self, batch):
        rawp = batch["protein"]
        pv = batch["protein_valid"]
        if self.chem is None:
            rawa = batch["atoms"]
        else:
            rawa = self.chem(batch["graph"])
            rawa = nn.utils.rnn.pad_sequence(rawa.split(batch["atom_counts"]), batch_first=True)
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


def build_model(config, *, checkpoint=None, chem_hparams=None):
    """Initialize a public-pretrained training model or an empty bundle model.

    A bundle supplies every tensor immediately after construction. No network access.
    """
    if config.name == "kermt_cached":
        if chem_hparams is not None and chem_hparams != KERMT_CONTRACT:
            raise ValueError("Checkpoint KERMT feature contract mismatch")
        return D01(None, config), dict(KERMT_CONTRACT)
    from chemprop.nn import BondMessagePassing

    if (checkpoint is None) == (chem_hparams is None):
        raise ValueError("Supply exactly one of checkpoint or chem_hparams")
    cp = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    hp = cp["hyper_parameters"] if cp else chem_hparams
    if any(hp.get(k) != v for k, v in {"d_h": 2048, "depth": 6, "d_v": 72, "d_e": 14}.items()):
        raise ValueError("Expected CheMeleon 2048/depth6/native72/14")
    chem = BondMessagePassing(**hp)
    if cp:
        chem.load_state_dict(cp["state_dict"], strict=True)
    return D01(chem, config), hp
