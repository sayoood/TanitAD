"""VagtHead: a vision-only agent head on the frozen C1 trunk (VAGT-TRK, B-stage; design: agentlab/DESIGN_DRAFT_VAGT.md).

Input  : `visual_ctx` [B, T, ctx_dim] -- C1's scene_proj output (vdt_train.visual_ctx).  NOTHING ELSE: no ego state, goal, nav
         command, map or situation-classifier output.  forward() takes exactly one tensor; the signature is the audit.
Output : 64 query slots, each: existence logit, class logits {vehicle, pedestrian, bicycle, static}, box (x, y, sin, cos, l, w),
         velocity (vx, vy) and, when `fut_steps` > 0, `fut_steps` x (dx, dy, dyaw) offsets from the t0 pose at 0.5 s spacing.
BEV    : x in [-32, 72), y in [-32, 32), ego frame (+x forward, +y left, origin rear axle) -- the label store's frame.

REUSE (no second matcher): the Hungarian matcher is `tanitad.models.agent_slots.match_slots`; the head hands it a pred dict
with `presence_logit`, `cls_logits`, `box` (cx, cy, l, w) and a target dict with `box`, `cls`, `valid`.  Its declared cost mixture
(MATCH_COST_W) and its farthest-first drop of surplus targets (counted in `n_dropped`) apply unchanged.

The query self-attention is CrossBlock's own `self_attn` (REFe's class: self-attn -> cross-attn over ctx -> MLP); one extra
pre-attention layer (`qsa`) precedes the two CrossBlocks, as the design draft lists "query self-attention + 2 x CrossBlock".
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch import nn

import vagt_paths

vagt_paths.ensure_paths()
from model import CrossBlock  # noqa: E402  (REFe's own block, as aux_drivable_head.py)
from tanitad.models import agent_slots as AS  # noqa: E402

CLASSES = ("vehicle", "pedestrian", "bicycle", "static")
N_CLASSES = len(CLASSES)
X0, X1, Y0, Y1 = -32.0, 72.0, -32.0, 32.0
FUT_DT_S = 0.5
FUT_STEPS_MAX = 8
V_SCALE, FUT_XY_SCALE, FUT_YAW_SCALE = 15.0, 30.0, 1.6          # tanh output ranges (m/s, m, rad)
LEN_MIN, WID_MIN = 0.1, 0.1


def map_store_cls(cls):
    """store cls 0 vehicle, 1 pedestrian, 2 bicycle, 3..6 (cone, barrier, czone sign, generic) -> 3 static."""
    c = torch.as_tensor(cls).long()
    return torch.where(c >= 3, torch.full_like(c, 3), c)


@dataclasses.dataclass(frozen=True)
class VagtConfig:
    ctx_dim: int = 256
    width: int = 256
    heads: int = 8
    depth: int = 2
    n_queries: int = 64
    fut_steps: int = 0                 # 0: box + velocity only (constant-velocity forecast downstream); 8: + 8 x (dx, dy, dyaw)
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.fut_steps <= FUT_STEPS_MAX:
            raise ValueError(f"fut_steps {self.fut_steps} not in 0..{FUT_STEPS_MAX}")


@dataclasses.dataclass(frozen=True)
class VagtLossWeights:
    exist: float = 1.0
    cls: float = 1.0
    box: float = 0.2                   # L1 in metres on (x, y, l, w): units differ per term by construction, so a declared decision
    yaw: float = 1.0                   # 1 - cos(dyaw) on the unit pair
    vel: float = 0.1                   # L1 in m/s
    fut: float = 0.1                   # L1 on (dx, dy) metres and dyaw radians, masked by the GT-observed future


class VagtHead(nn.Module):
    def __init__(self, cfg: VagtConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.query = nn.Parameter(torch.zeros(1, cfg.n_queries, w))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.qsa_n = nn.LayerNorm(w)
        self.qsa = nn.MultiheadAttention(w, cfg.heads, batch_first=True)
        self.blocks = nn.ModuleList([CrossBlock(w, cfg.heads, cfg.ctx_dim) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(w)
        self.exist = nn.Linear(w, 1)
        self.cls = nn.Linear(w, N_CLASSES)
        self.box = nn.Linear(w, 6)             # x, y, sin, cos, l, w (raw)
        self.vel = nn.Linear(w, 2)
        self.fut = nn.Linear(w, 3 * cfg.fut_steps) if cfg.fut_steps > 0 else None

    def forward(self, ctx: torch.Tensor) -> dict:
        B = ctx.shape[0]
        q = self.query.expand(B, -1, -1)
        h = self.qsa_n(q)
        q = q + self.qsa(h, h, h, need_weights=False)[0]
        for blk in self.blocks:
            q = blk(q, ctx)
        q = self.norm(q)
        b = self.box(q)
        x = X0 + (X1 - X0) * torch.sigmoid(b[..., 0])
        y = Y0 + (Y1 - Y0) * torch.sigmoid(b[..., 1])
        yaw_vec = nn.functional.normalize(b[..., 2:4], dim=-1, eps=1e-6)
        ln = nn.functional.softplus(b[..., 4]) + LEN_MIN
        wd = nn.functional.softplus(b[..., 5]) + WID_MIN
        out = {"presence_logit": self.exist(q).squeeze(-1), "cls_logits": self.cls(q),
               "box": torch.stack([x, y, ln, wd], -1), "yaw_vec": yaw_vec, "vel": V_SCALE * torch.tanh(self.vel(q))}
        if self.fut is not None:
            f = torch.tanh(self.fut(q)).reshape(B, -1, self.cfg.fut_steps, 3)
            out["fut"] = f * f.new_tensor([FUT_XY_SCALE, FUT_XY_SCALE, FUT_YAW_SCALE])
        return out

    def built_facts(self) -> dict:
        """facts the launch gate compares with the declared config (G-DVB)."""
        return {"n_queries": int(self.query.shape[1]), "width": self.cfg.width, "heads": self.cfg.heads, "depth": len(self.blocks),
                "ctx_dim": int(self.blocks[0].cross.kdim), "fut_steps": (self.fut.out_features // 3) if self.fut is not None else 0,
                "n_params": sum(p.numel() for p in self.parameters()), "n_classes": self.cls.out_features, "fut_head_built": self.fut is not None}


def build_head(cfg: VagtConfig) -> VagtHead:
    """built from its OWN seeded stream; the global RNG is restored (the head must not consume the trunk's stream)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.seed))
        return VagtHead(cfg)


# ============================================================================================ loss
def vagt_loss(pred: dict, tgt: dict, weights: VagtLossWeights = VagtLossWeights(), *, match: dict | None = None) -> dict:
    """Hungarian-matched set loss.  `tgt`: box [B,A,4] (cx, cy, l, w), yaw [B,A], cls [B,A] long in 0..3 (-1 = unknown), valid [B,A] bool,
    vel [B,A,2], and (when the head has a future) fut [B,A,K,3] offsets + fmask [B,A,K] bool.  Every term is returned PER TERM with the count it
    was computed over (a term over zero items reads 0.0 WITH its count); `total` is the weighted sum.  Existence BCE runs over ALL slots
    (matched -> 1, rest -> 0 with agent_slots.NO_OBJECT_W); the other terms only over matched pairs, masked by validity."""
    m = match or AS.match_slots(pred, tgt)
    dev, dt = pred["presence_logit"].device, pred["presence_logit"].dtype
    B = int(pred["presence_logit"].shape[0])
    t_ex = torch.zeros_like(pred["presence_logit"])
    w_ex = torch.full_like(pred["presence_logit"], AS.NO_OBJECT_W)
    for b in range(B):
        r = m["rows"][b].to(dev)
        if r.numel():
            t_ex[b, r] = 1.0
            w_ex[b, r] = 1.0
    l_ex = nn.functional.binary_cross_entropy_with_logits(pred["presence_logit"], t_ex, weight=w_ex)
    z = torch.zeros((), device=dev, dtype=dt)
    acc = {k: z.clone() for k in ("cls", "box", "yaw", "vel", "fut")}
    n = {k: 0 for k in acc}
    has_fut = "fut" in pred
    for b in range(B):
        r, c = m["rows"][b].to(dev), m["cols"][b].to(dev)
        if r.numel() == 0:
            continue
        acc["box"] = acc["box"] + (pred["box"][b][r] - tgt["box"][b][c]).abs().sum()
        n["box"] += int(r.numel()) * 4
        yt = torch.stack([torch.sin(tgt["yaw"][b][c]), torch.cos(tgt["yaw"][b][c])], -1)
        acc["yaw"] = acc["yaw"] + (1.0 - (pred["yaw_vec"][b][r] * yt).sum(-1)).sum()
        n["yaw"] += int(r.numel())
        ct = tgt["cls"][b][c]
        ok = ct >= 0
        if bool(ok.any()):
            acc["cls"] = acc["cls"] + nn.functional.cross_entropy(pred["cls_logits"][b][r][ok], ct[ok], reduction="sum")
            n["cls"] += int(ok.sum())
        acc["vel"] = acc["vel"] + (pred["vel"][b][r] - tgt["vel"][b][c]).abs().sum()
        n["vel"] += int(r.numel()) * 2
        if has_fut:
            fm = tgt["fmask"][b][c]
            if bool(fm.any()):
                d = (pred["fut"][b][r] - tgt["fut"][b][c]).abs()
                acc["fut"] = acc["fut"] + (d * fm[..., None]).sum()
                n["fut"] += int(fm.sum()) * 3
    parts = {k: acc[k] / max(n[k], 1) for k in acc}
    wt = dataclasses.asdict(weights)
    total = wt["exist"] * l_ex + wt["cls"] * parts["cls"] + wt["box"] * parts["box"] + wt["yaw"] * parts["yaw"] + wt["vel"] * parts["vel"]
    if has_fut:
        total = total + wt["fut"] * parts["fut"]
    return {"total": total, "exist": l_ex, **parts, "n": n, "n_matched": int(sum(int(r.numel()) for r in m["rows"])),
            "n_target": int(sum(m["n_target"])), "n_dropped": int(sum(m["n_dropped"]))}


def permute_targets(tgt: dict, seed: int = 0) -> dict:
    """DELIBERATE-REGRESSION helper: shuffle the targets across the batch (each sample sees another sample's agents).  A trained head's loss on
    these must be HIGHER than on the true targets."""
    B = int(tgt["valid"].shape[0])
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(B, generator=g)
    if B > 1 and bool((perm == torch.arange(B)).all()):
        perm = torch.roll(torch.arange(B), 1)
    return {k: v[perm] for k, v in tgt.items()}
