"""D01 with archived state-dict names and explicit architectural ablations."""

import torch
from torch import nn

from ..config import ModelConfig
from .blocks import Local, Exchange, mask, mean, pool


class D01(nn.Module):
    def __init__(self, chem, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.chem = chem
        self.p_stem = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 256))
        self.a_stem = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.local = nn.ModuleList([Local(d, c.dropout) for d in (1, 2)[: c.local_layers]])
        self.exchange = nn.ModuleList([Exchange(c.dropout) for _ in range(c.interaction_layers)])
        if c.global_skips:
            self.p_skip = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 256), nn.GELU())
            self.a_skip = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(1536 if c.global_skips else 1024, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(128, 1),
        )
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
