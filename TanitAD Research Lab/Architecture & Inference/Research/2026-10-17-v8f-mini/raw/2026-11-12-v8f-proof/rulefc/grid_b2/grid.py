"""grid.py -- card PREREG_V8F_PROOF_ADD158 (GRID8X20) with amendments 1 and 2: the token store and the head. Tier T0 (a head on cached tokens of logged frames); never
driving performance. Inference input: camera tokens only.

  CROP_IDX          the 32 row-major indices of the 8x20 grid kept (rows 2..5, columns 6..13)
  frames72          [T, 40, 1024] 4x10 bytes + [T, 160, 1024] 8x20 bytes -> [T, 72, 1024] (the 4x10 tokens first, then the crop), bytes unchanged
  order_check       r of the 2x2-pooled 8x20 grid against the 4x10 grid, row-major and column-major (control k1)
  open_store        read-only memmap of one store file
  make_grid_head    card ADD153's K25D head with one LayerNorm + Linear per token type (splits), then one attention pool over all tokens
  ARMS              G25DC (72 tokens, two types) and G25D (the 32 crop tokens only)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), "D:/tanitad/leadspeed", "D:/tanitad/leadacc", HERE):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))

ROWS, COLS = 8, 20
CROP_IDX = np.array([r * COLS + c for r in range(2, 6) for c in range(6, 14)], np.int64)
N4, NC, NT, D = 40, 32, 72, 1024
ARMS = {
    "G25DC": {"H": 25, "dil": (1, 2, 4), "splits": (40, 32), "sl": (0, 72)},
    "G25D": {"H": 25, "dil": (1, 2, 4), "splits": (32,), "sl": (40, 72)},
}


def frames72(tok4, tok8):
    tok4, tok8 = np.asarray(tok4), np.asarray(tok8)
    assert tok4.shape[1:] == (N4, D) and tok8.shape[1:] == (ROWS * COLS, D) and tok4.shape[0] == tok8.shape[0]
    return np.ascontiguousarray(np.concatenate([tok4, tok8[:, CROP_IDX]], axis=1))


def order_check(tok4_f, tok8_f):
    """float arrays [T, 40, D], [T, 160, D] -> (r row-major pooled vs 4x10, r column-major pooled vs 4x10)."""
    T = tok4_f.shape[0]

    def corr(x, y):
        x = x.ravel() - x.mean()
        y = y.ravel() - y.mean()
        return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))

    rm = tok8_f.reshape(T, 4, 2, 10, 2, D).mean((2, 4)).reshape(T, 40, D)
    cm = tok8_f.reshape(T, 10, 2, 4, 2, D).mean((2, 4)).transpose(0, 2, 1, 3).reshape(T, 40, D)
    return corr(rm, tok4_f), corr(cm, tok4_f)


def open_store(path, T):
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(int(T), NT, D))


def make_grid_head(H, dil, splits, d_in=1024, width=64):
    import torch
    import torch.nn as nn
    F = torch.nn.functional

    class GridHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.H, self.dil, self.splits = int(H), tuple(dil), tuple(int(s) for s in splits)
            self.lns = nn.ModuleList([nn.LayerNorm(d_in) for _ in self.splits])
            self.projs = nn.ModuleList([nn.Linear(d_in, width) for _ in self.splits])
            self.att = nn.Linear(width, 1)
            self.convs = nn.ModuleList([nn.Conv1d(width, width, 5, dilation=d) for d in self.dil])
            self.out = nn.Linear(width, 4)

        def frame(self, x, valid):                            # x [B, H, sum(splits), d_in] float, valid [B, H] -> z [B, H, width]
            parts, s0 = [], 0
            for ln, pr, n in zip(self.lns, self.projs, self.splits):
                parts.append(pr(ln(x[:, :, s0:s0 + n])))
                s0 += n
            assert s0 == x.shape[2]
            h = F.gelu(torch.cat(parts, dim=2))
            w = torch.softmax(self.att(h).squeeze(-1), dim=-1)
            z = (w.unsqueeze(-1) * h).sum(-2)
            return z * valid[:, :, None].to(z.dtype)

        def forward(self, x, valid):
            y = self.frame(x, valid).transpose(1, 2)
            for c, d in zip(self.convs, self.dil):
                y = y + F.gelu(c(F.pad(y, (4 * d, 0))))
            return self.out(y[:, :, -1])

    return GridHead()
