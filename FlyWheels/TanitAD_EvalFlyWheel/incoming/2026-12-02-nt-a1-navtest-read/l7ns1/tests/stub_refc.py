"""A FAITHFUL STUB of the refc decoder's emitting path (NOT the real model: the real one needs the tanitad tree, a 55 M-parameter build and the A1 checkpoint -- the pod smoke proves
that part).  It reproduces exactly the structure the q tap depends on (refc.py tip 4141556b):
  * ``model.core.decoder`` with ``cascade.conf_heads`` (CascadeHeads copied from refcv6_diffusion.py:304-340) and a separate ``conf_head`` for the 117-anchor classifier pass (refc.py:2844);
  * ``_decode_ctrl`` (refc.py:2849-2926): traj_proj -> layers -> per-layer ``cascade.emit`` -> ``confs[-1]``;
  * ``_r8_split`` (refc.py:2784): the 117 base candidates and the 32 extras decoded in two calls, outputs concatenated;
  * the DDIM loop: ``passes`` decoder passes, the LAST pass's confidence is the emitting one, the state moves between passes (so earlier passes' q differ);
  * ``refined = conf + graft terms`` (refc.py:3728 ``_apply_grafts``).
Output dict keys as ``fan_dump.row_from_output`` expects.
"""
import torch
from torch import nn

N_BASE, N_EXTRA, N_KNOT = 117, 32, 8


class CascadeHeads(nn.Module):                       # verbatim structure of refcv6_diffusion.CascadeHeads
    def __init__(self, n_layers, d, n_steps):
        super().__init__()
        self.control_heads = nn.ModuleList([nn.Linear(d, n_steps * 2) for _ in range(n_layers)])
        self.conf_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_layers)])

    def emit(self, i, q):
        b, n = q.shape[:2]
        return self.conf_heads[i](q).squeeze(-1), self.control_heads[i](q).reshape(b, n, N_KNOT, 2)


class Decoder(nn.Module):
    def __init__(self, d=8, n_layers=3, passes=2, graft=0.0, cascade=True, split=True):
        super().__init__()
        self.d, self.passes, self.graft, self.split = d, passes, graft, split
        self.traj_proj = nn.Linear(N_KNOT * 2, d)
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.ReLU()) for _ in range(n_layers)])
        self.conf_head = nn.Linear(d, 1)                       # the 117-anchor classifier head (NOT the emitting one)
        self.cascade = CascadeHeads(n_layers, d, N_KNOT) if cascade else None
        self.graft_w = nn.Parameter(torch.randn(1, N_BASE + N_EXTRA))

    def _decode_ctrl(self, x):
        b, n = x.shape[:2]
        q = self.traj_proj(x.reshape(b, n, -1))
        confs = []
        for i, layer in enumerate(self.layers):
            q = layer(q)
            c, _ = self.cascade.emit(i, q)
            confs.append(c)
        return confs[-1]

    def _r8_split(self, x):
        parts = [self._decode_ctrl(x[:, :N_BASE].contiguous()), self._decode_ctrl(x[:, N_BASE:].contiguous())]
        return torch.cat(parts, 1)

    def forward(self):
        b = 1
        fan = torch.cumsum(torch.randn(b, N_BASE + N_EXTRA, N_KNOT, 2) * 0.3 + torch.tensor([2.0, 0.0]), dim=2)
        anchor_logits = self.conf_head(self.traj_proj(fan[:, :N_BASE].reshape(b, N_BASE, -1))).squeeze(-1)    # classifier pass: conf_head fires here, never as the emitting head
        x = fan
        conf = None
        for _ in range(self.passes):
            conf = self._r8_split(x) if self.split else self._decode_ctrl(x)
            x = x + 0.1 * torch.randn_like(x)
        refined = conf + self.graft * self.graft_w
        sel = refined.argmax(1)
        return {"anchor_traj": fan, "sel_idx": sel, "traj": fan[torch.arange(b), sel], "sel_score": refined * 0.5, "refined_logits": refined,
                "anchor_logits": anchor_logits, "reach_keep": refined > -1e9}


class Core(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.decoder = Decoder(**kw)


class StubModel(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.core = Core(**kw)

    def forward(self, fr, **k):
        return self.core.decoder()
