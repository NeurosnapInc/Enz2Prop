"""Steady-state effective occupancy/turnover readout for residue–chemical-group registers."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from ..binding_data import CHEM_DIM
from ..features import ESMC_CONTRACT, KERMT_CONTRACT

ARMS = ("paired", "separate")
WIDTH = 128
RANK = 32
CHUNK = 256
DELTA_PENALTY = 0.05
LN10 = math.log(10.0)


def pooled(x, valid):
    return (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)


class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.combine = nn.Linear(3 * WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x, valid, indices, contact):
        b, n, w = x.shape
        # Separate averages for ±2 sequence neighbors and the highest-confidence nonlocal contacts.
        nearby = F.avg_pool1d(x.transpose(1, 2), 5, stride=1, padding=2).transpose(1, 2) * 5 - x
        lengths = valid.to(x.dtype).unsqueeze(1)
        count = (5 * F.avg_pool1d(lengths, 5, stride=1, padding=2) - lengths).transpose(1, 2)
        nearby = nearby / count.clamp_min(1)
        idx = indices + torch.arange(b, device=x.device)[:, None, None] * n
        norm = contact / contact.sum(-1, keepdim=True).clamp_min(1e-12)
        distant = F.embedding_bag(
            idx.reshape(b * n, -1),
            x.reshape(b * n, w),
            mode="sum",
            per_sample_weights=norm.reshape(b * n, -1),
        ).view(b, n, w)
        return self.norm(
            x + F.gelu(self.combine(torch.cat((x, nearby, distant), -1)))
        ) * valid.unsqueeze(-1)


def scorer(xdim):
    return nn.Sequential(nn.Linear(xdim, WIDTH), nn.GELU(), nn.Linear(WIDTH, RANK + 1))


def pair_score(p, a):
    # The last channel is an additive residue/anchor score; the others form a rank-32 bilinear score.
    return (
        torch.bmm(p[:, :, :-1], a[:, :, :-1].transpose(1, 2)) / math.sqrt(RANK)
        + p[:, :, -1:]
        + a[:, :, -1].unsqueeze(1)
    )


def log_totals(occ, rate, mask, paired):
    left = occ.masked_fill(~mask, -1e30).flatten(1).logsumexp(1)
    right = (occ + rate if paired else rate).masked_fill(~mask, -1e30).flatten(1).logsumexp(1)
    return left, right


class BindingModes(nn.Module):
    def __init__(self, arm, scalers):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown kinetic pooling rule")
        self.arm = arm
        pd, ad = ESMC_CONTRACT["width"], KERMT_CONTRACT["width"]
        self.stem = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, WIDTH), nn.GELU())
        self.narrow = Patch()
        self.wide = Patch()
        self.atom = nn.Sequential(nn.LayerNorm(ad), nn.Linear(ad, WIDTH), nn.GELU())
        self.root = nn.Sequential(nn.Linear(CHEM_DIM, WIDTH), nn.GELU())
        self.occupancy_p = scorer(WIDTH)
        self.occupancy_a = scorer(WIDTH * 4)
        self.turnover_p = scorer(WIDTH)
        self.turnover_a = scorer(WIDTH)
        self.rate_offset = nn.Linear(WIDTH, 1)
        self.correction_p = nn.Linear(pd, 1)
        self.correction_a = nn.Linear(ad, 1, bias=False)
        nn.init.zeros_(self.correction_p.weight)
        nn.init.zeros_(self.correction_p.bias)
        nn.init.zeros_(self.correction_a.weight)
        self.register_buffer("initial_log_a", torch.tensor(-LN10 * scalers["km"]["mean"]))
        self.register_buffer("initial_log_r", torch.tensor(LN10 * scalers["kcat"]["mean"]))

    def forward(self, batch):
        raw_p, raw_a = batch["protein"], batch["atoms"]
        pv, av = batch["protein_valid"], batch["atom_valid"]
        ij, gv = batch["anchor"], batch["anchor_valid"]
        p = self.stem(raw_p) * pv.unsqueeze(-1)
        narrow = self.narrow(p, pv, batch["neighbors"], batch["contact_p"])
        wide = self.wide(narrow, pv, batch["neighbors"], batch["contact_p"])
        a = self.atom(raw_a)
        bn = torch.arange(len(a), device=a.device)[:, None]
        rooted = self.root(batch["rooted"])
        global_a = pooled(a, av)[:, None, :].expand(-1, ij.shape[1], -1)
        fit_a = self.occupancy_a(
            torch.cat((a[bn, ij[:, :, 0]], a[bn, ij[:, :, 1]], global_a, rooted), -1)
        )
        rate_a = self.turnover_a(rooted)
        fit_p, rate_p = self.occupancy_p(wide), self.turnover_p(narrow)
        totals = []
        for start in range(0, p.shape[1], CHUNK):
            sl = slice(start, start + CHUNK)
            occ = pair_score(fit_p[:, sl], fit_a)
            rate = pair_score(rate_p[:, sl], rate_a)
            valid = pv[:, sl, None] & gv[:, None, :]
            totals.append(torch.stack(log_totals(occ, rate, valid, self.arm == "paired"), 1))
        left, right = torch.stack(totals).logsumexp(0).unbind(1)
        log_count = (pv.sum(1) * gv.sum(1)).to(p.dtype).log()
        log_a = left - log_count + self.initial_log_a
        offset = self.initial_log_r + self.rate_offset(pooled(p, pv)).squeeze(1)
        log_r = (right - left if self.arm == "paired" else right - log_count) + offset
        glob_p = F.layer_norm(pooled(raw_p, pv), (raw_p.shape[-1],))
        glob_a = F.layer_norm(pooled(raw_a, av), (raw_a.shape[-1],))
        delta = (self.correction_p(glob_p) + self.correction_a(glob_a)).squeeze(1)
        pred = torch.stack((-log_a / LN10, log_r / LN10, (log_a + log_r) / LN10 + delta), dim=1)
        return pred, delta
