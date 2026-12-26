"""HAct -- a hierarchical, plan-conditioned latent world model that SCORES candidate plans (strategic -> tactical -> operative).

Spec: ``TanitAD Research Lab/Architecture & Inference/Research/2026-12-24-hact/SPEC_HACT.md``. It joins three published mechanisms and v8F's own findings:

* ActWorld-JEPA (``lib:2611.16579``): one imagined future PER CANDIDATE plan (Eqs. 1-3), current-future interaction (Eqs. 4-6), and a bounded,
  confidence-gated residual on the base planner's score (Eqs. 7-11).
* H-JEPA (``lib:2610.06805``): levels built on each other's latents, macro-actions pooled from the level below (Eq. 1), SIGReg + inverse dynamics per level (Eqs. 3, 8).
* HWM (``lib:2604.03208``): top-down intent, the upper level hands a latent subgoal to the level below. Here nothing is searched in latent space: macro-actions
  are always ENCODED from real candidate plans, so an upper level can only ask for what a real plan does (the failure of 2607.12547 cannot occur by construction).
* v8F (paper r254 and the register rows after it): the PI's level definition (O <= 2 s, T <= 6 s, S 6 s and more), grid state instead of one mean vector, IDM gamma
  100, residual form WITH a multi-step rollout loss (either alone failed), typed goals (position, speed, stop), goals that go down detached, a supervised lead head.

Levels (0-based index in this file: 0 = O operative, 1 = T tactical, 2 = S strategic), NAVSIM clock 0.5 s, plan 6 s (refcv10's knots, resampled):
    O  step 0.5 s, rolls the plan to 2 s, 4x10 tokens | judges the path itself        -> DAC, comfort
    T  step 1.0 s, rolls the plan to 6 s, 2x10 tokens | judges interaction            -> NC, TTC
    S  step 2.0 s, plan to 6 s, then the ROUTE macro-action of its own intent to 8 s, 1x10 tokens -> EP (progress along the route)

ADMISSIBILITY: ``score`` reads vision (now and 0.5 s ago), nav command, measured ego motion, the candidate plans and the base planner's score. No label, no future
frame, no situation classifier. Future frames enter ``loss`` only, as stop-gradient targets.

STEP-0 IDENTITY: the residual head's last layer is zero-initialised, so an untrained HAct returns the base score bit for bit.

PATH READING (``HActConfig.path``, arms P and PL of ``PREREG_HACT_PATH.md``): each level also reads the encoder's own patches where its stretch of the plan will put the front bumper.

DEFAULT-OFF: imported by nothing in ``tanitad``; wiring it into a trainer is a separate, gated step.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tanitad.models.hjepa import IDMHead, MacroActionEncoder, SIGReg

O, T, S = 0, 1, 2
LEVELS = ("O", "T", "S")
SUB = ("NC", "DAC", "TTC", "C", "EP")
LEVEL_SUB = (("DAC", "C"), ("NC", "TTC"), ("EP",))     # which sub-score each level answers for
FUTURE_MODES = ("imagined", "copy")
N_ACT = 6
#: scales of :func:`plan_actions` (metres and radians per 0.5 s, m/s): order-of-magnitude constants, NOT fitted to any split
ACT_SCALE = (5.0, 0.5, 0.1, 10.0, 10.0, 2.0)


@dataclass(slots=True)                                                    # an undeclared attribute is refused (launch gate G-HYG)
class HActConfig:
    d_in: int = 1024                 # DINOv3-L token width
    grid: tuple = (4, 10)            # token rows, columns of the pooled frame
    d: int = 256
    d_act: int = 64
    depth: int = 2
    heads: int = 4
    ff: int = 512
    k_knots: int = 12                # candidate steps at 0.5 s (6 s) after :func:`resample_knots`
    h_o: int = 4                     # O steps scored (2 s)
    h_s_route: int = 1               # S steps beyond the plan, driven by the route intent (6 s -> 8 s)
    h_train: tuple = (6, 6, 3)       # training rollout length per level (3 s, 6 s, 6 s); O trains longer than it is scored (v8F finding R1)
    n_nav: int = 4
    n_ego: int = 3                   # v0, a0, yaw rate
    lam: tuple = (1.0, 1.0, 1.0)     # residual strength per level
    tau: float = 0.25                # selection temperature on the per-scene standardised base score
    plan_init: bool = True           # ActWorld Eq. (2); off => a rollout at step h depends on actions <= h only
    future: str = "imagined"         # "copy" = the matched control: every imagined state is the present state
    w_sel: float = 1.0
    w_sub: float = 0.2
    w_fut: tuple = (1.0, 1.0, 1.0)
    beta: tuple = (0.08, 0.08, 0.08)
    gamma: tuple = (100.0, 100.0, 100.0)
    act_sigreg: float = 0.005
    w_intent: float = 0.1
    w_lead: float = 0.3              # where the lead vehicle is, seen from EVERY plan's own pose (exact on NAVSIM: the lead follows its logged track)
    base_drop: float = 0.0           # share of TRAINING scenes whose base ranking is hidden: the base knows its own training scenes, so its key is too good there (L7-NS-2)
    down_detach: bool = True         # v8F: a lower level's loss does not rewrite the upper level's goal (reproduced 0-2 s gain); upward stays end to end (H-JEPA)
    sig_proj: int = 256
    sig_max: int = 2048
    path: tuple = (0, 0)             # rows, columns of the image cells every plan reads ALONG ITS OWN PATH, each level its own stretch; (0, 0) = no such reading (H-HACT-PATH-1)
    d_path: int = 96                 # numbers per such cell

    def __post_init__(self):
        if self.future not in FUTURE_MODES:
            raise ValueError(f"future {self.future!r}, expected one of {FUTURE_MODES}")
        if self.k_knots % 4:
            raise ValueError("k_knots must be a multiple of 4 (O 0.5 s, T 1 s, S 2 s)")
        if self.h_o > self.k_knots:
            raise ValueError("h_o exceeds the plan")
        if self.grid[0] % 4:
            raise ValueError("grid rows must be a multiple of 4 (O 4 rows, T 2, S 1)")
        if (self.path[0] > 0) != (self.path[1] > 0) or min(self.path) < 0:
            raise ValueError("path: rows and columns, or (0, 0)")


#: refcv10's knot times (``refcv10_labeller``: a candidate is [8, 2] metres at these times)
KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)


def resample_matrix(src=KNOT_T, n: int = 12, dt: float = 0.5) -> Tensor:
    """[n, len(src)]: natural cubic spline through (0, 0) and the knots, read at ``dt, 2 dt, ... n dt``. A spline is linear in its values, so one matrix does it."""
    t = torch.tensor((0.0,) + tuple(src), dtype=torch.float64)
    m = len(t)
    h = t[1:] - t[:-1]
    y = torch.eye(m, dtype=torch.float64)
    a, r = torch.eye(m, dtype=torch.float64), torch.zeros(m, m, dtype=torch.float64)
    for i in range(1, m - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m2 = torch.linalg.solve(a, r)                                          # second derivatives at the knots
    q = torch.arange(1, n + 1, dtype=torch.float64) * dt
    j = (torch.searchsorted(t, q, right=False) - 1).clamp(0, m - 2)
    A, B, H = (t[j + 1] - q)[:, None], (q - t[j])[:, None], h[j][:, None]
    w = (A ** 3 / (6 * H) - A * H / 6) * m2[j] + (B ** 3 / (6 * H) - B * H / 6) * m2[j + 1] + A / H * y[j] + B / H * y[j + 1]
    return w[:, 1:].float()                                                # the origin column multiplies (0, 0)


def resample_knots(knots: Tensor) -> Tensor:
    """[..., 8, 2] refcv10 knots -> [..., 12, 2] on the 0.5 s grid."""
    return resample_matrix().to(knots) @ knots


def _heading(d: Tensor) -> Tensor:
    """Displacements [..., H, 2] -> heading of each step; below 0.1 m per step the heading is held (standstill has no tangent), starting from 0."""
    raw, moving = torch.atan2(d[..., 1], d[..., 0]), d.norm(dim=-1) > 0.1
    psi, prev = [], torch.zeros_like(raw[..., 0])
    for h in range(raw.shape[-1]):
        prev = torch.where(moving[..., h], raw[..., h], prev)
        psi.append(prev)
    return torch.stack(psi, -1)


def seen_from_plan(xy: Tensor, track: Tensor) -> Tensor:
    """Where an object is as seen from the plan: plan ``xy`` and object ``track``, both [..., H, 2] in the t0 frame at the same times -> [..., H, 2] (ahead, left)."""
    psi = _heading(torch.diff(xy, dim=-2, prepend=torch.zeros_like(xy[..., :1, :])))
    d, c, s = track - xy, torch.cos(psi), torch.sin(psi)
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def plan_response(pred: Tensor, true: Tensor, ok: Tensor) -> Tensor:
    """Slope of predicted on true DIFFERENCES between the plans of one scene, [B, K] each: 1 = the imagined lead moves with the plan by the true amount, 0 = deaf.
    The lead is the same for all plans of a scene, so this reads the plan's own displacement in the imagined state, not the forecast of the lead."""
    w = ok.to(pred)
    mean = lambda t: (t * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp_min(1)
    a, b = (pred - mean(pred)) * w, (true - mean(true)) * w
    return (a * b).sum() / (b * b).sum().clamp_min(1e-9)


def plan_actions(xy: Tensor, v0: Tensor) -> Tensor:
    """Waypoints ``xy`` [..., H, 2] (ego frame at t0, metres, 0.5 s apart, t0 = origin with heading 0) -> action blocks [..., H, 6].

    One spelling for candidate plans AND for the logged path, so the dynamics never see two action conventions.
    Per step: displacement in the frame at the step's START (dx, dy), heading change, mean speed of the previous and of this step, speed change.
    The heading of a step is the direction of its displacement; below 0.1 m per step the heading is held (standstill has no tangent).
    """
    p = torch.cat([torch.zeros_like(xy[..., :1, :]), xy], -2)
    d = p[..., 1:, :] - p[..., :-1, :]
    ds = d.norm(dim=-1)
    psi = _heading(d)
    psi0 = torch.cat([torch.zeros_like(psi[..., :1]), psi[..., :-1]], -1)
    c, s = torch.cos(psi0), torch.sin(psi0)
    dx, dy = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    dpsi = torch.atan2(torch.sin(psi - psi0), torch.cos(psi - psi0))
    v = ds / 0.5
    vp = torch.cat([v0.reshape(*v.shape[:-1], 1).to(v), v[..., :-1]], -1)
    a = torch.stack([dx, dy, dpsi, vp, v, v - vp], -1)
    return a / a.new_tensor(ACT_SCALE)


# ---- where a plan lies in the image: the canonical cylindrical frame of the planner (416 x 1024, column linear in azimuth), vehicle frame = rear axle, x ahead, y left, z up
F_REF, IMG_H, IMG_W = 488.92398517830253, 416, 1024
ROAD_Z = -0.31                       # the road below the rear axle (median over the NAVSIM logs, ``road_plane``)
FRONT, HALF = 4.05, 1.15             # front bumper ahead of the rear axle, half width (nuPlan's Pacifica)
#: the plan steps (0.5 s each, 0 = 0.5 s) a level reads: O the first 2 s, T all 6 s, S the end of the plan (4.5 to 6 s)
PATH_STEPS = (tuple(range(4)), tuple(range(12)), tuple(range(8, 12)))


def front_edge(xy: Tensor) -> Tensor:
    """Plan [..., H, 2] -> [..., H, 3, 2]: left corner, middle and right corner of the front bumper at every step."""
    psi = _heading(torch.diff(xy, dim=-2, prepend=torch.zeros_like(xy[..., :1, :])))
    c, s = torch.cos(psi), torch.sin(psi)
    return torch.stack([torch.stack([xy[..., 0] + FRONT * c - w * s, xy[..., 1] + FRONT * s + w * c], -1) for w in (HALF, 0.0, -HALF)], -2)


def to_image(p: Tensor, rig: Tensor) -> tuple[Tensor, Tensor]:
    """Road points ``p`` [B, ..., 2] (metres) through the camera ``rig`` [B, 12] (rotation camera -> vehicle row by row, position) -> places [B, ..., 2] (column, row in -1 .. 1 over the
    whole image, as ``grid_sample`` reads them with align_corners=False) and whether the image shows them [B, ...]."""
    b, sh = len(p), p.shape[1:-1]
    q = torch.cat([p.reshape(b, -1, 2), p.new_full((b, p[0].numel() // 2, 1), ROAD_Z)], -1) - rig[:, None, 9:]
    c = q @ rig[:, :9].reshape(b, 3, 3)                                    # R^T (p - t): x right, y down, z ahead
    rho = c[..., [0, 2]].norm(dim=-1).clamp_min(1e-3)
    u, v = (IMG_W - 1) / 2 + F_REF * torch.atan2(c[..., 0], c[..., 2]), (IMG_H - 1) / 2 + F_REF * c[..., 1] / rho
    vis = (c[..., 2] > 0) & (u >= 0) & (u <= IMG_W - 1) & (v >= 0) & (v <= IMG_H - 1)
    g = torch.stack([(u + 0.5) / IMG_W * 2 - 1, (v + 0.5) / IMG_H * 2 - 1], -1).clamp(-1, 1)
    return g.reshape(b, *sh, 2), vis.reshape(b, *sh)


def _mlp(i, h, o, zero=False):
    last = nn.Linear(h, o)
    if zero:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), last)


def grid_code(rows: int, cols: int, d: int) -> Tensor:
    """[rows * cols, d] 2-D sine code of unit amplitude. States are whitened to unit scale by SIGReg, so a 0.02 code would be invisible beside them: without a
    readable position a scorer cannot relate WHERE something is to where a plan goes (found on the toy world: every variant picked one constant plan)."""
    q = d // 4
    f = 2.0 ** torch.arange(q).float() * torch.pi / 2
    r = (torch.arange(rows).float() + 0.5) / rows * 2 - 1
    c = (torch.arange(cols).float() + 0.5) / cols * 2 - 1
    f = torch.where(f > 32 * torch.pi, 32 * torch.pi / (1 + torch.arange(q).float()), f)
    er, ec = r[:, None] * f, c[:, None] * f
    out = torch.zeros(rows, cols, d)
    out[..., :q], out[..., q:2 * q] = torch.sin(er)[:, None], torch.cos(er)[:, None]
    out[..., 2 * q:3 * q], out[..., 3 * q:4 * q] = torch.sin(ec)[None], torch.cos(ec)[None]
    return out.reshape(rows * cols, d)


class SpatialBlock(nn.Module):
    """Self-attention over the tokens of ONE frame, layer norms modulated by the step's action (AdaLN, gates start at 1)."""

    def __init__(self, d, heads, ff, d_cond):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = _mlp(d, ff, d)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 6 * d))
        with torch.no_grad():
            self.mod[1].weight.normal_(std=0.02)
            self.mod[1].bias.zero_()
            self.mod[1].bias[2 * d:3 * d] = 1.0
            self.mod[1].bias[5 * d:] = 1.0

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:                 # x [M, N, d], cond [M, d_cond]
        s1, c1, g1, s2, c2, g2 = self.mod(cond)[:, None].chunk(6, -1)
        m, n, d = x.shape
        q, k, v = self.qkv(self.n1(x) * (1 + c1) + s1).reshape(m, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + g1 * self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(m, n, d))
        return x + g2 * self.mlp(self.n2(x) * (1 + c2) + s2)


class LevelWM(nn.Module):
    """One level's dynamics: ``z_{h+1} = z_h + f(z_h, action_h, ego)``."""

    def __init__(self, c: HActConfig, rows: int):
        super().__init__()
        self.where = nn.Parameter(grid_code(rows, c.grid[1], c.d))
        self.cond = nn.Linear(c.d_act + c.n_ego, c.d)
        self.blocks = nn.ModuleList(SpatialBlock(c.d, c.heads, c.ff, c.d) for _ in range(c.depth))
        self.out = nn.Sequential(nn.LayerNorm(c.d), nn.Linear(c.d, c.d))
        self.psi, self.gam = nn.Linear(c.d, c.d), _mlp(c.d, c.d, c.d, zero=True)     # ActWorld Eq. (2)

    def init_state(self, z: Tensor, plan: Tensor | None) -> Tensor:
        return z if plan is None else z + self.gam(plan)[:, None] * self.psi(z)

    def step(self, z: Tensor, a: Tensor, ego: Tensor) -> Tensor:
        c, x = self.cond(torch.cat([a, ego], -1)), z + self.where
        for b in self.blocks:
            x = b(x, c)
        return z + self.out(x)

    def rollout(self, z: Tensor, acts: Tensor, ego: Tensor) -> Tensor:    # z [M,N,d], acts [M,H,da] -> [M,H,N,d]
        out = []
        for h in range(acts.shape[1]):
            z = self.step(z, acts[:, h], ego)
            out.append(z)
        return torch.stack(out, 1)


class Intent(nn.Module):
    """Top-down intent of one level: a query reads this level's PRESENT tokens under (upper intent, nav, ego) -> latent subgoal + a typed goal: position (metres), speed (m/s) and stop logit at this level's horizon."""

    def __init__(self, c: HActConfig, d_up: int):
        super().__init__()
        self.q = _mlp(d_up + c.n_nav + c.n_ego, c.d, c.d)
        self.k, self.v, self.nz = nn.Linear(c.d, c.d), nn.Linear(c.d, c.d), nn.LayerNorm(c.d)
        self.g = _mlp(2 * c.d, c.d, c.d)
        self.goal = _mlp(c.d, c.d, 4)

    def forward(self, z: Tensor, cond: Tensor):
        q, z = self.q(cond), self.nz(z)
        w = torch.softmax((self.k(z) @ q[..., None])[..., 0] / q.shape[-1] ** 0.5, -1)
        g = self.g(torch.cat([q, (w[..., None] * self.v(z)).sum(1)], -1))
        y = self.goal(g)
        return g, torch.cat([y[:, :3] * 10.0, y[:, 3:]], -1)


class LeadHead(nn.Module):
    """Reads the lead vehicle from the tactical states: position seen from the plan now and after every T step, and its presence now. The query knows the STEP only, so
    a plan-specific answer has to come from the imagined state. The no-future control has no such state; there the query is given the plan, so both arms learn from the
    same labels."""

    def __init__(self, c: HActConfig, steps: int):
        super().__init__()
        self.q, self.h = nn.Parameter(torch.randn(steps, c.d)), c.heads
        self.k, self.v, self.n = nn.Linear(c.d, c.d), nn.Linear(c.d, c.d), nn.LayerNorm(c.d)
        self.out = _mlp(c.d, c.d, 3)
        self.plan = nn.Linear(c.d, c.d) if c.future == "copy" else None

    def forward(self, st: Tensor, plan: Tensor) -> Tensor:                # st [M,1+H,N,d] -> [M,1+H,3]
        m, h, n, d = st.shape
        q = self.q[:h].expand(m, h, d)
        if self.plan is not None:
            q = q + self.plan(plan)[:, None]
        x = self.n(st)
        mh = lambda t: t.reshape(m * h, -1, self.h, d // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(mh(q), mh(self.k(x)), mh(self.v(x))).transpose(1, 2).reshape(m, h, d)
        o = self.out(y)
        return torch.cat([o[..., :2] * 10.0, o[..., 2:]], -1)


class PathRead(nn.Module):
    """What the present image shows where one stretch of the plan will put the front bumper: the encoder's cells at those places, read point by point, then the strongest and the mean
    answer over the stretch. Inputs: image cells, the plan, the camera, the measured ego motion."""

    def __init__(self, c: HActConfig, steps: tuple):
        super().__init__()
        self.steps = tuple(steps)
        self.p = nn.Sequential(nn.Linear(c.d_path + 7 + c.n_ego, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.o = nn.Linear(256, c.d)

    def forward(self, cells: Tensor, rig: Tensor, xy: Tensor, ego: Tensor) -> Tensor:     # cells [B,C,h,w], rig [B,12], xy [B,K,12,2] -> [B,K,d]
        b, k = xy.shape[:2]
        with torch.autocast(xy.device.type, enabled=False):                # places need full precision: half a patch is 8 pixels of 1024
            pts = front_edge(xy.float())[:, :, list(self.steps)]           # [B,K,S,3,2]
            g, vis = to_image(pts, rig.float())
            n = len(self.steps) * 3
            f = F.grid_sample(cells.float(), g.reshape(b, k, n, 2), mode="bilinear", padding_mode="border", align_corners=False).permute(0, 2, 3, 1)
            vis = vis.reshape(b, k, n, 1).to(f)
            t = (torch.tensor(self.steps, device=f.device, dtype=f.dtype) + 1).view(1, 1, -1, 1, 1).expand(b, k, -1, 3, 1).reshape(b, k, n, 1) / 12
            side = torch.eye(3, device=f.device, dtype=f.dtype).repeat(len(self.steps), 1).expand(b, k, n, 3)
            h = torch.cat([f * vis, (pts / 20.0).reshape(b, k, n, 2), t, side, vis, ego.float()[:, None, None].expand(b, k, n, ego.shape[-1])], -1)
        h = self.p(h)
        return self.o(torch.cat([h.amax(2), h.mean(2)], -1))


class LevelScore(nn.Module):
    """ActWorld Eqs. (4)-(10) at one level, plus the relation to the level's own top-down intent."""

    def __init__(self, c: HActConfig, n_sub: int):
        super().__init__()
        d = c.d
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.gate, self.norm = nn.Linear(2 * d, d), nn.LayerNorm(d)
        self.pq, self.pk, self.pv, self.h = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), c.heads
        self.p, self.f = nn.Linear(d, d), nn.Linear(d, d)
        self.rel = nn.Sequential(nn.LayerNorm(6 * d), nn.Linear(6 * d, d), nn.GELU())
        self.res = nn.Linear(d, 2)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)
        self.sub = nn.Linear(d, n_sub)

    def fuse(self, z: Tensor, fut: Tensor, plan: Tensor, k: int) -> Tensor:   # z [B,N,d], fut [B*K,H,N,d], plan [B*K,d] -> f [B,K,d]
        """Eqs. (4)-(6), then the PLAN reads the fused tokens (attention pooling) where the paper averages them: a mean over tokens keeps what is in the scene and
        loses where it is."""
        b, n, d = z.shape
        kv = fut.reshape(b * k, -1, d)
        q = self.q(z).repeat_interleave(k, 0)
        att = F.scaled_dot_product_attention(q[:, None], self.k(kv)[:, None], self.v(kv)[:, None])[:, 0]
        zz = z.repeat_interleave(k, 0)
        al = torch.sigmoid(self.gate(torch.cat([zz, kv.mean(1, keepdim=True).expand_as(zz)], -1)))
        x = self.norm(zz + al * att)
        mh = lambda t: t.reshape(b * k, -1, self.h, d // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(mh(self.pq(plan)[:, None]), mh(self.pk(x)), mh(self.pv(x)))
        return self.f(y.transpose(1, 2).reshape(b * k, d)).reshape(b, k, d)

    def forward(self, plan: Tensor, f: Tensor, g: Tensor, along: Tensor | None = None):   # plan, f [B,K,d], g [B,d], along [B,K,d] = what the plan saw along its path
        p, g = self.p(plan), g[:, None].expand_as(f)
        r = torch.cat([p, f, p * f, f - p, g * f, g - f], -1)
        r = self.rel(r) if along is None else self.rel[2](self.rel[1](self.rel[0](r)) + along)
        ds, rho = self.res(r).unbind(-1)
        return torch.sigmoid(rho) * torch.tanh(ds), self.sub(r)


class HAct(nn.Module):
    def __init__(self, cfg: HActConfig):
        super().__init__()
        self.cfg = c = cfg
        d = c.d
        self.n_tok = (c.grid[0] * c.grid[1], c.grid[0] // 2 * c.grid[1], c.grid[0] // 4 * c.grid[1])
        self.x_in = nn.Sequential(nn.LayerNorm(c.d_in), nn.Linear(c.d_in, d))
        self.no_prev = nn.Parameter(torch.zeros(d))
        self.enc = nn.ModuleList([_mlp(2 * d, 2 * d, d), _mlp(d, 384, d), _mlp(d, 384, d)])
        self.pos = nn.ParameterList(nn.Parameter(grid_code(c.grid[0] // 2 ** i, c.grid[1], d)) for i in range(3))
        self.act1 = _mlp(N_ACT, 128, c.d_act)
        self.macro = nn.ModuleList(MacroActionEncoder(c.d_act, 2, c.d_act) for _ in range(2))
        self.act_in, self.act_pos = nn.Linear(c.d_act, d), nn.Parameter(torch.randn(c.k_knots, d) * 0.02)
        self.act_tf = nn.TransformerEncoderLayer(d, c.heads, c.ff, 0.0, batch_first=True, norm_first=True)
        self.wm = nn.ModuleList(LevelWM(c, c.grid[0] // 2 ** i) for i in range(3))
        self.idm = nn.ModuleList(IDMHead(d, N_ACT if i == 0 else c.d_act) for i in range(3))
        self.sig = SIGReg(c.sig_proj)
        self.intent = nn.ModuleList([Intent(c, d), Intent(c, d), Intent(c, 0)])
        self.route = nn.Linear(d, c.d_act * max(c.h_s_route, 1))          # S: its own macro-actions beyond the plan
        self.sc = nn.ModuleList(LevelScore(c, len(s)) for s in LEVEL_SUB)
        self.lead = LeadHead(c, 1 + c.k_knots // 2)
        self.path = nn.ModuleList(PathRead(c, s) for s in PATH_STEPS) if c.path[0] else None      # built last: with the same seed every other part starts as in the arm without it

    # -- states -------------------------------------------------------------------------------------------------------------------------------------
    def states(self, x: Tensor, x_prev: Tensor, has_prev: Tensor) -> list:
        """Frame tokens [M, N, d_in] now and 0.5 s earlier -> [z_O, z_T, z_S]. Motion enters as the token change; a missing earlier frame is a learned token."""
        a, b = self.x_in(x), self.x_in(x_prev)
        z = [self.enc[0](torch.cat([a, torch.where(has_prev[:, None, None], a - b, self.no_prev.to(a))], -1))]
        for i in (1, 2):
            z.append(self.lift(i, z[-1]))
        return z

    def lift(self, i: int, z: Tensor) -> Tensor:
        """State of level i - 1, [M, N, d], read as level i: pairs of token rows are averaged, columns are kept."""
        m, n, d = z.shape
        w = self.cfg.grid[1]
        return self.enc[i](z.reshape(m, n // w // 2, 2, w, d).mean(2).reshape(m, n // 2, d))

    def actions(self, a: Tensor) -> list:
        """Action blocks [M, H, 6] -> embeddings at 0.5 / 1 / 2 s: ``[M,H,da], [M,H//2,da], [M,H//4,da]``."""
        e = [self.act1(a)]
        for i in range(2):
            m, h, da = e[-1].shape
            e.append(self.macro[i](e[-1][:, :h // 2 * 2].reshape(m, h // 2, 2, da)))
        return e

    def plan_code(self, e0: Tensor) -> Tensor:                            # ActWorld Eq. (1), pooled
        return self.act_tf(self.act_in(e0) + self.act_pos[:e0.shape[1]]).mean(1)

    def intents(self, z: list, nav: Tensor, ego: Tensor):
        g, xy, up = [None] * 3, [None] * 3, z[0].new_zeros(len(nav), 0)
        for lv in (S, T, O):
            g[lv], xy[lv] = self.intent[lv](z[lv] + self.pos[lv], torch.cat([up, nav, ego], -1))
            up = g[lv].detach() if self.cfg.down_detach else g[lv]
        return g, xy

    def imagine(self, z: list, e: list, plan: Tensor | None, g_s: Tensor, ego: Tensor, future: str) -> list:
        """One future per row at every level. ``z`` rows already match ``e`` rows. The S rollout continues past the plan with the route intent's macro-actions."""
        c, out = self.cfg, []
        rt = self.route(g_s).reshape(len(g_s), -1, c.d_act)[:, :c.h_s_route]
        for lv in range(3):
            acts = e[lv][:, :c.h_o] if lv == O else (e[lv] if lv == T or not c.h_s_route else torch.cat([e[lv], rt], 1))
            if future == "copy":
                out.append(z[lv][:, None].expand(-1, acts.shape[1], -1, -1))
            else:
                out.append(self.wm[lv].rollout(self.wm[lv].init_state(z[lv], plan if c.plan_init else None), acts, ego))
        return out

    # -- inference ------------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def standardise(b: Tensor, ok: Tensor | None = None) -> Tensor:
        """The planner's key per scene -> zero mean, unit spread over the plans it keeps. A dropped plan (``ok`` 0, key -inf) reads the lowest kept value and must stay
        masked in the choice."""
        if ok is None:
            return (b - b.mean(-1, keepdim=True)) / b.std(-1, keepdim=True).clamp_min(1e-6)
        ok = ok.bool()
        x, w = b.masked_fill(~ok, 0.0), ok.to(b)
        n = w.sum(-1, keepdim=True)
        m = x.sum(-1, keepdim=True) / n
        sd = (((x - m) * w).pow(2).sum(-1, keepdim=True) / (n - 1).clamp_min(1)).sqrt().clamp_min(1e-6)
        z = (x - m) / sd
        return torch.where(ok, z, z.masked_fill(~ok, float("inf")).amin(-1, keepdim=True))

    def score(self, x, x_prev, has_prev, nav, ego, cand, base, *, swap: Tensor | None = None, off: tuple = (), _z=None, cells: Tensor | None = None, rig: Tensor | None = None) -> dict:
        """``cand`` [B,K,12,2] metres on the 0.5 s grid, ``base`` [B,K] the planner's own key AFTER :meth:`standardise` over ALL plans of the scene -> ``score`` [B,K].
        It is not rescaled here: training sees 32 plans of a scene and inference 149, and a spread taken over the given plans would differ between the two. ``ego`` = (v0 / 10, a0 / 3, yaw rate / 0.3).

        ``swap`` [B,K]: each candidate is judged on ANOTHER candidate's imagined future (the zero-training attribution control).
        ``off``: levels ("O", "T", "S") whose residual is removed.
        ``cells`` [B, d_path, rows, cols] of the present image and its camera ``rig`` [B, 12]: read along every plan's path when the model is built with ``path``.
        """
        c = self.cfg
        if (self.path is None) != (cells is None):
            raise ValueError("cells are given to a model that reads none, or missing for one that reads them")
        b, k = base.shape
        z = self.states(x, x_prev, has_prev) if _z is None else _z
        g, xy = self.intents(z, nav, ego)
        a = plan_actions(cand.reshape(b * k, -1, 2), (ego[:, :1] * 10.0).expand(b, k).reshape(-1))
        e = self.actions(a)
        plan = self.plan_code(e[0])
        rep = lambda t: t.repeat_interleave(k, 0)
        fut = self.imagine([rep(t) for t in z], e, plan, rep(g[S]), rep(ego), c.future)
        if swap is not None:                                               # exchanged BEFORE the plan reads them: only the imagined future is foreign
            row = (torch.arange(b, device=swap.device)[:, None] * k + swap).reshape(-1)
            fut = [t[row] for t in fut]
        out = {"base": base, "res": {}, "sub": {}, "goal": xy}
        if c.w_lead > 0:
            st = torch.cat([rep(z[T])[:, None], fut[T]], 1) + self.pos[T]
            out["lead"] = self.lead(st, plan).reshape(b, k, st.shape[1], 3)
        s = out["base"]
        for lv, name in enumerate(LEVELS):
            f = self.sc[lv].fuse(z[lv] + self.pos[lv], fut[lv] + self.pos[lv], plan, k)
            r, sub = self.sc[lv](plan.reshape(b, k, -1), f, g[lv], self.path[lv](cells, rig, cand, ego) if self.path is not None else None)
            out["res"][name] = r
            out["sub"].update({m: sub[..., i] for i, m in enumerate(LEVEL_SUB[lv])})
            if name not in off:
                s = s + c.lam[lv] * r
        out["score"] = s
        return out

    def lead_loss(self, pred: Tensor, cand: Tensor, cok: Tensor, track: Tensor, ok: Tensor):
        """``track`` [B,1+H,2] the lead in the t0 frame at 0, 1 ... H s, ``ok`` [B,1+H] (0 = no lead or beyond the log). -> loss, response of the imagined lead at 2 s."""
        b, k, h1, _ = pred.shape
        true = torch.cat([track[:, None, :1].expand(b, k, 1, 2), self._seen(cand, track)], 2)[:, :, :h1]
        w = (ok[:, None, :h1] * cok[:, :, None]).to(pred)
        err = F.smooth_l1_loss(pred[..., :2] / 10.0, true / 10.0, reduction="none").mean(-1)
        pres = F.binary_cross_entropy_with_logits(pred[:, 0, 0, 2], ok[:, 0].to(pred))
        with torch.no_grad():
            resp = plan_response(pred[:, :, 2, 0], true[:, :, 2, 0], w[:, :, 2])
        return (err * w).sum() / w.sum().clamp_min(1) + pres, resp

    @staticmethod
    def _seen(cand: Tensor, track: Tensor) -> Tensor:
        """Plan poses at 1, 2 ... s with the heading of the 0.5 s step that ends there."""
        b, k, h, _ = cand.shape
        full = track[:, None, 1:].repeat_interleave(2, 2).expand(b, k, h, 2)
        return seen_from_plan(cand, full)[:, :, 1::2]

    # -- training -------------------------------------------------------------------------------------------------------------------------------------
    def loss(self, b: dict) -> dict:
        """``b``: x [B,F,N,d_in] frames at t0 - 0.5 s, t0, t0 + 0.5 s ... with ``x_ok`` [B,F]; log_xy [B,H_log >= 12,2] the driven path at 0.5 s with ``log_ok`` [B,H_log];
        nav, ego, cand, base as in :meth:`score`; pdms [B,K] and sub {name: [B,K]} the TRUE scores of every candidate; ``cand_ok`` [B,K];
        lead [B,7,2] the lead vehicle in the t0 frame at 0, 1 ... 6 s with ``lead_ok`` [B,7]."""
        c = self.cfg
        x, ok = b["x"], b["x_ok"].bool()
        bs, nf = ok.shape
        t0 = 1
        flat = self.states(x[:, 1:].flatten(0, 1), x[:, :-1].flatten(0, 1), ok[:, :-1].flatten())
        z = [t.reshape(bs, nf - 1, *t.shape[1:]) for t in flat]           # z[lv][:, j] = state at t0 + j * 0.5 s
        zok = ok[:, 1:]
        z0 = [t[:, 0] for t in z]
        base = b["base"]
        if c.base_drop > 0:
            base = base * (torch.rand(bs, 1, device=base.device) >= c.base_drop).to(base)
        out = self.score(None, None, None, b["nav"], b["ego"], b["cand"], base, _z=z0, cells=b.get("cells"), rig=b.get("rig"))
        lo = {}
        # selection: expected true score under the softmax over candidates (full information, every candidate's true score is known)
        m = b["cand_ok"].bool()
        pi = torch.softmax((out["score"] / c.tau).masked_fill(~m, -1e4), -1)
        best = b["pdms"].masked_fill(~m, 0).amax(-1)
        lo["sel"] = (best - (pi * b["pdms"]).sum(-1)).mean()
        lo["sub"] = sum(F.binary_cross_entropy_with_logits(out["sub"][n][m], b["sub"][n][m].to(out["sub"][n])) for n in SUB) / len(SUB)
        if c.w_lead > 0:
            lo["lead"], lo["m_response"] = self.lead_loss(out["lead"], b["cand"], b["cand_ok"], b["lead"], b["lead_ok"])
        # world model on the DRIVEN path
        a = plan_actions(b["log_xy"], b["ego"][:, 0] * 10.0)
        e = self.actions(a)
        g, xy = self.intents(z0, b["nav"], b["ego"])
        lok = b["log_ok"].bool()
        plan = self.plan_code(e[0][:, :c.k_knots])
        roll = {}
        for lv, name in enumerate(LEVELS):
            st = 2 ** lv                                                   # level step in 0.5 s units
            h = min((nf - 2) // st, e[lv].shape[1], c.h_train[lv])
            tgt = z[lv][:, st::st][:, :h].detach()
            tok = zok[:, st::st][:, :h] & torch.stack([lok[:, :(j + 1) * st].all(1) for j in range(h)], 1)
            if c.future == "imagined" and c.w_fut[lv] > 0:
                pr = self.wm[lv].rollout(self.wm[lv].init_state(z0[lv], plan if c.plan_init else None), e[lv][:, :h], b["ego"])
                err = (pr - tgt).pow(2).mean((-1, -2))
                lo[f"fut_{name}"] = (err * tok).sum() / tok.sum().clamp_min(1)
                roll[lv] = pr.detach()
                with torch.no_grad():                                      # skill over "nothing changes", per level (logged, not trained)
                    cp = (z0[lv][:, None] - tgt).pow(2).mean((-1, -2))
                    lo[f"m_skill_{name}"] = 1 - (err * tok).sum() / (cp * tok).sum().clamp_min(1e-9)
                    if lv and roll[lv - 1].shape[1] >= 2 and h:           # v8F theorem T1: a slow level earns its place iff its ONE step beats two composed fast steps
                        cm = (self.lift(lv, roll[lv - 1][:, 1]) - tgt[:, 0]).pow(2).mean((-1, -2))
                        lo[f"m_jump_{name}"] = (err[:, 0] * tok[:, 0]).sum() / (cm * tok[:, 0]).sum().clamp_min(1e-9)
            v = z[lv][:, ::st]
            vok = zok[:, ::st]
            zz = v[vok].flatten(0, 1)
            if len(zz) > c.sig_max:
                zz = zz[torch.randperm(len(zz), device=zz.device)[:c.sig_max]]
            lo[f"sig_{name}"] = self.sig(zz)
            n = min(v.shape[1] - 1, e[lv].shape[1])
            pair = vok[:, :n] & vok[:, 1:n + 1] & torch.stack([lok[:, :(j + 1) * st].all(1) for j in range(n)], 1)
            pz = v.mean(2)
            ta = (a if lv == O else e[lv])[:, :n].detach()
            ie = (self.idm[lv](pz[:, :n], pz[:, 1:n + 1]) - ta).pow(2).mean(-1)
            lo[f"idm_{name}"] = (ie * pair).sum() / pair.sum().clamp_min(1)
            if lv:
                lo[f"asig_{name}"] = self.sig(e[lv].flatten(0, 1))
            # intent: the driven future at this level's horizon (latent), and the driven position (metres / 10)
            hz = {O: c.h_o, T: c.k_knots, S: c.k_knots + 4 * c.h_s_route}[lv]
            jt = min(hz, nf - 2)
            gt = z[lv][:, jt].mean(1).detach()
            w = (zok[:, jt] & (jt == hz)).to(gt)
            jp = min(hz, b["log_xy"].shape[1]) - 1
            wp = lok[:, :jp + 1].all(1).to(gt)
            lo[f"int_{name}"] = ((g[lv] - gt).pow(2).mean(-1) * w).sum() / w.sum().clamp_min(1) \
                + (self.goal_loss(xy[lv], b["log_xy"], jp) * wp).sum() / wp.sum().clamp_min(1)
        # the route macro-action: S must predict the end of the plan -> 8 s with its own route action (needs frames to 8 s)
        if c.future == "imagined" and c.h_s_route:
            i4, i8 = c.k_knots, c.k_knots + 4 * c.h_s_route
            if nf - 2 >= i8:
                rt = self.route(g[S]).reshape(bs, c.h_s_route, c.d_act)
                pr = self.wm[S].rollout(z[S][:, i4], rt, b["ego"])[:, -1]
                w = (zok[:, i4] & zok[:, i8]).to(pr)
                lo["fut_route"] = ((pr - z[S][:, i8].detach()).pow(2).mean((-1, -2)) * w).sum() / w.sum().clamp_min(1)
        tot = c.w_sel * lo["sel"] + c.w_sub * lo["sub"] + c.w_lead * lo.get("lead", 0.0)
        for lv, name in enumerate(LEVELS):
            tot = tot + c.w_fut[lv] * lo.get(f"fut_{name}", 0.0) + c.w_intent * lo[f"int_{name}"]
            tot = tot + c.beta[lv] * lo[f"sig_{name}"] + c.gamma[lv] * lo[f"idm_{name}"] + (c.act_sigreg * lo[f"asig_{name}"] if lv else 0.0)
        lo["total"] = tot + c.w_fut[S] * lo.get("fut_route", 0.0)
        lo["out"] = out
        return lo

    @staticmethod
    def goal_loss(goal: Tensor, log_xy: Tensor, j: int) -> Tensor:
        """Typed goal against the driven path at step ``j``: position and speed (L1, metres and m/s over 10) and stop (below 0.5 m/s)."""
        v = (log_xy[:, j] - log_xy[:, j - 1]).norm(dim=-1) / 0.5
        t = torch.cat([log_xy[:, j], v[:, None]], -1)
        return (goal[:, :3] - t).div(10.0).abs().mean(-1) + 0.2 * F.binary_cross_entropy_with_logits(goal[:, 3], (v < 0.5).to(goal), reduction="none")

    def built_levers(self) -> dict:
        """What was BUILT, for a declared-against-built check in a launch gate."""
        c = self.cfg
        return {"future": c.future, "plan_init": c.plan_init, "grid": tuple(c.grid), "d": self.pos[0].shape[-1], "depth": len(self.wm[0].blocks),
                "h_o": c.h_o, "h_s_route": self.route.out_features // c.d_act if c.h_s_route else 0, "w_fut": tuple(c.w_fut), "beta": tuple(c.beta),
                "gamma": tuple(c.gamma), "act_sigreg": c.act_sigreg, "path": tuple(c.path), "path_steps": [list(q.steps) for q in self.path] if self.path is not None else [], "lam": tuple(c.lam), "tau": c.tau, "w_sub": c.w_sub, "w_intent": c.w_intent,
                "w_lead": c.w_lead, "base_drop": c.base_drop, "down_detach": c.down_detach, "lead_query_has_plan": self.lead.plan is not None,
                "params": sum(p.numel() for p in self.parameters())}
