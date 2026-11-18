"""D01 masked pooling, local residue blocks and bidirectional attention."""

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
    def __init__(self, dilation, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.conv = nn.Conv1d(256, 256, 5, padding=2 * dilation, dilation=dilation, groups=256)
        self.ff = nn.Sequential(
            nn.Linear(256, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        z = mask(self.norm(x), valid)
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        return mask(x + self.drop(self.ff(z)), valid)


class Attention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.q = nn.Linear(256, 256)
        self.k = nn.Linear(256, 256)
        self.v = nn.Linear(256, 256)
        self.out = nn.Linear(256, 256)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, qvalid, kvalid):
        b, length, _ = q.shape
        n = kv.shape[1]
        Q = self.q(q).view(b, length, 4, 64).transpose(1, 2)
        K = self.k(kv).view(b, n, 4, 64).transpose(1, 2)
        V = self.v(kv).view(b, n, 4, 64).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / 8
        scores = scores.masked_fill(~kvalid[:, None, None, :], -torch.inf)
        z = self.drop(scores.softmax(-1)) @ V
        return mask(self.out(z.transpose(1, 2).reshape(b, length, 256)), qvalid)


class Exchange(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.p_norm = nn.LayerNorm(256)
        self.a_norm = nn.LayerNorm(256)
        self.p_att = Attention(dropout)
        self.a_att = Attention(dropout)
        self.p_gate = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.a_gate = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.p_ff = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
        )
        self.a_ff = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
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
