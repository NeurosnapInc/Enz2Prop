"""Masked pooling, local residue blocks and bidirectional attention."""

import math
import torch
from torch import nn


def mask(x, valid):
    return x.masked_fill(~valid.unsqueeze(-1), 0)


def mean(x, valid):
    return mask(x, valid).sum(1) / valid.sum(1, keepdim=True).to(x.dtype)


def pool(x, valid):
    return torch.cat([mean(x, valid), x.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)], -1)


class Local(nn.Module):
    def __init__(self, dilation, dropout=0.1, *, width=256):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width, 5, padding=2 * dilation, dilation=dilation, groups=width
        )
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        z = mask(self.norm(x), valid)
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        return mask(x + self.drop(self.ff(z)), valid)


class Attention(nn.Module):
    def __init__(self, dropout=0.1, *, width=256, sdpa=False, uniform=False):
        super().__init__()
        self.sdpa = sdpa
        self.uniform = uniform
        self.head_width = width // 4
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, qvalid, kvalid):
        b, length, width = q.shape
        n = kv.shape[1]
        Q = self.q(q).view(b, length, 4, self.head_width).transpose(1, 2)
        K = self.k(kv).view(b, n, 4, self.head_width).transpose(1, 2)
        V = self.v(kv).view(b, n, 4, self.head_width).transpose(1, 2)
        valid = kvalid[:, None, None, :]
        if self.sdpa:
            if self.uniform:
                Q, K = torch.zeros_like(Q), torch.zeros_like(K)
            z = torch.nn.functional.scaled_dot_product_attention(
                Q, K, V, attn_mask=valid, dropout_p=self.drop.p if self.training else 0.0
            )
        else:
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_width)
            z = self.drop(scores.masked_fill(~valid, -torch.inf).softmax(-1)) @ V
        return mask(self.out(z.transpose(1, 2).reshape(b, length, width)), qvalid)


class Exchange(nn.Module):
    def __init__(self, dropout=0.1, *, width=256, sdpa=False, uniform=False):
        super().__init__()
        self.p_norm = nn.LayerNorm(width)
        self.a_norm = nn.LayerNorm(width)
        self.p_att = Attention(dropout, width=width, sdpa=sdpa, uniform=uniform)
        self.a_att = Attention(dropout, width=width, sdpa=sdpa, uniform=uniform)
        self.p_gate = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.a_gate = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.p_ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )
        self.a_ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, p, a, pv, av):
        pn = mask(self.p_norm(p), pv)
        an = mask(self.a_norm(a), av)
        dp = self.p_att(pn, an, pv, av)
        da = self.a_att(an, pn, av, pv)
        p = mask(p + self.p_gate.sigmoid() * self.drop(dp), pv)
        a = mask(a + self.a_gate.sigmoid() * self.drop(da), av)
        return mask(p + self.drop(self.p_ff(p)), pv), mask(a + self.drop(self.a_ff(a)), av)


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
