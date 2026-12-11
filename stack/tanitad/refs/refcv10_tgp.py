"""refcv10 S3 / WP2 / L8-A -- the tactical goal point (TGP): generation + selection conditioned on a predicted goal at t_g = 4.0 s.
(SPEC_REFCV10_S3.md sec. 2.1; leak rules sec. 2.5; MM decisions sec. 8: t_g = 4.0 s, Q8 = the TGP reads NOTHING from the tactical decoder's situation queries.)

STATUS: MODEL-WIRED by WP7 (`RefCV3Model.r10_attach` / `_r10_scene_feeds`, `refc.AnchoredDiffusionDecoder._r10_goal_apply` + the selection term; tests/test_r10_l8_wiring.py);
the trainer / loader hops are WP8's (refc_v3_train.py / refcv7_loader.py do not import it yet). Defaults are OFF: with no flag named, `attach` builds
nothing, `pin_args` is a no-op and `register_dvb_levers` only records five levers.

What it adds (all zero-init where it touches an existing forward, so step 0 is the base forward bit for bit)
  * `TacticalGoalPoint`   one learned query + 2 `refcv6_tactical._DecoderLayer`s (its OWN instances), cross-attending DETACHED agent + BEV tokens through its own input projections;
                          cond (11 dims) = nav_1h (4) + measured ego motion (v0, a0, omega0, kappa0) (4) + g_str (3, zeros unless L8-C); -> goal (x, y) metres at t_g + Laplace scale b.
  * `GoalModulation`      per decoder layer a zero-init Linear(6 -> 2d): q <- q (1 + gamma) + beta, from per-candidate [(x_k - g)/s, |x_k - g|/s, g/s, valid]. Multiplied by `valid`, so
                          the no-goal row contributes exactly 0.0 to weight AND bias gradients.
  * `GoalSelection`       zero-init scalar gamma_goal; term = gamma_goal * (-|x_k(t_g) - g| / max(b, 0.5 m)) * valid, appended to the planner's `r_terms`.
  * teacher schedule      per-window coin (dedicated generator) with ratio tf(step) linear START -> END: true -> the GT goal, false -> the TGP's own DETACHED prediction; with prob.
                          `--r10-tgp-drop` -> the no-goal row. EVAL ALWAYS FEEDS THE PREDICTION; the teacher setter is REFUSED in eval; a training forward with no teacher set RAISES.
  * Laplace NLL           on (x, y) at slot `V3_HORIZONS.index(10 * t_g)` (= 5), masked by `slot_valid[:, slot]`; weight `--w-r10-tgp`.

REACHABILITY (one hop per line; the wiring hops WP7/WP8 add are marked WIRE)
  argv `--r10-tgp / --w-r10-tgp / --r10-tgp-t / --r10-tgp-tf / --r10-tgp-drop` (off / 0.0 / None / None / None; ALL FIVE named in an arm's argv) -> `pin_args` (both directions; needs
  `--refcv8`) -> `attach(model, args, ...)` (head on `model.r10_tgp`; `decoder.r10_goal_mod`, `decoder.r10_goal_sel`; `model._w_r10_tgp`, `_r10_tgp_drop`, `_r10_tgp_sched`)
  -> WIRE `before_forward` (trainer, beside r8_before_forward) -> `set_teacher` -> WIRE `_scene_hook`: `predict` -> `resolve` -> feed on the decoder -> WIRE `GoalModulation.forward`
  after each `r8_mod` / `GoalSelection.forward` into `r_terms` -> WIRE `loss_term` in `compute_losses_v3` -> `.backward()`.

Warm restart: new keys = `KEY_PREFIXES` only (the union exemption, WP5).

MM answers (MM 4a3d05, 2026-12-10, at the land review)
  Q-W2-1  kappa0 ACCEPTED: it comes from the same observed window (`poses[:, :n_past]`) as v0 / a0 / omega0, i.e. measured ego motion (PI yaw-rate ruling);
          the spec's "keep" is read as this dim.
  Q-W2-2  KEEP the `valid` mask: at eval `valid` is all ones and the goal is the TGP's own detached prediction (`resolve`); in training it is only the
          random drop coin, never a label, so the mask carries no future information.
  Q-W2-3  CONFIRMED: the three flags stay None by default and the gate profiles r10s3-h / -f must NAME them (CLAUDE.md: a flag whose default disables
          the mechanism must be named in the arm's argv).
  Q-W2-4  noted for WP7: read the pose window where `refc_v3.py:2650-2655` does, before the core pops it.
MM questions (as asked by WP2)
  Q-W2-1  the 4th ego condition dim. The spec writes "(v0, a0, omega0, keep)". `refcv9_progress.ego_t0` returns only (v0, a0, omega0). This module reads `kappa0` (the other output of the
          same reader, `kinematic_prior.prior_controls("ha0_ext_pose", ...)`) as the 4th dim. If "keep" meant something else (a lane-keep flag?), say so; it changes `COND_DIMS` content only.
  Q-W2-2  `valid`-masking of the modulation OUTPUT (so bias gradients are exactly 0.0 on no-goal rows) is an addition to the spec's "Linear(6 -> 2d)". It makes `const`-mode inert for
          weights AND biases. Keep, or take the spec literally (bias would train on no-goal rows)?
  Q-W2-3  `--r10-tgp-tf` is one string "START,END" (e.g. "1.0,0.0"), `--r10-tgp-t` / `--r10-tgp-drop` have default None (so an orphan flag is detectable) and are REQUIRED named when
          `--r10-tgp` is on. Confirm the argv shape the profiles r10s3-h / -f should carry.
  Q-W2-4  `ego_t0` reads a (x, y, yaw, v) pose window; this module takes that window as given and never pops it. WP7 must read it where `refc_v3.py:2650-2655` does.
"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn

from tanitad.refs import refc_v3 as v3
from tanitad.refs import refcv6_tactical as TAC

Tensor = torch.Tensor

FLAG, DEST = "--r10-tgp", "r10_tgp"
W_FLAG, W_DEST = "--w-r10-tgp", "w_r10_tgp"
T_FLAG, T_DEST = "--r10-tgp-t", "r10_tgp_t"
TF_FLAG, TF_DEST = "--r10-tgp-tf", "r10_tgp_tf"
DROP_FLAG, DROP_DEST = "--r10-tgp-drop", "r10_tgp_drop"
WEIGHT_ATTR, DROP_ATTR, SCHED_ATTR, CFG_ATTR, TEACHER_ATTR = "_w_r10_tgp", "_r10_tgp_drop", "_r10_tgp_sched", "_r10_tgp_cfg", "_r10_tgp_teacher"
HEAD_ATTR, MOD_ATTR, SEL_ATTR = "r10_tgp", "r10_goal_mod", "r10_goal_sel"
KEY_PREFIXES = ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.")
SCHEMA = "tanitad.refcv10_tgp/1"
SEED_OFFSET = 1_010_040
D_MODEL = 128
N_COND = 11                                   # nav_1h 4 + ego 4 + g_str 3
N_NAV, N_EGO, N_STR = 4, 4, 3
N_FEAT = 6                                    # (x-g)/s (2), |x-g|/s (1), g/s (2), valid (1)
FEAT_SCALE_M = 20.0
GOAL_OUT_SCALE_M = 10.0                       # the head's raw output is multiplied by this -> metres
B_MIN_M = 0.5                                 # selection's floor on b
B_FLOOR_M = 0.05                              # softplus floor of the predicted scale (keeps the NLL finite)
BAND_LO_S, BAND_HI_S = 2.0, 6.0               # PI tactical band: 2 s < t <= 6 s
SIT_NAMES = ("situation", "goal_logits", "sit_", "tactical", "logp_lat", "logp_lon", "tac_")   # a forward / condition parameter containing one of these is a back door


def slot_for(t_g: float) -> int:
    """The `V3_HORIZONS` slot of a horizon in seconds (a plan knot), DERIVED from the model's own table, never typed."""
    tick = int(round(float(t_g) * 10.0))
    if abs(tick - float(t_g) * 10.0) > 1e-6 or tick not in v3.V3_HORIZONS:
        raise ValueError(f"t_g {t_g} s is not a plan knot of V3_HORIZONS {v3.V3_HORIZONS} (ticks of 0.1 s)")
    return v3.V3_HORIZONS.index(tick)


def band_ok(t_g: float) -> bool:
    return BAND_LO_S < float(t_g) <= BAND_HI_S + 1e-9


def parse_tf(spec) -> tuple[float, float]:
    try:
        a, b = (float(x) for x in str(spec).split(","))
    except ValueError:
        raise ValueError(f"{TF_FLAG} {spec!r} is not START,END") from None
    if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
        raise ValueError(f"{TF_FLAG} [{a}, {b}] needs both ends in [0, 1]")
    return a, b


def tf_ratio(step: int, steps: int, start: float, end: float) -> float:
    """Linear scheduled-sampling ratio (the `refcv8_train.tf_ratio` form, restated so this module has no trainer import)."""
    if steps <= 1:
        return float(end)
    a = min(max(step / float(steps - 1), 0.0), 1.0)
    return float(start + (end - start) * a)


@dataclasses.dataclass(frozen=True, slots=True)
class R10TgpConfig:
    """Declared configuration. FROZEN + slots: an undeclared attribute raises (G-HYG)."""
    enabled: bool = False
    w: float = 0.0
    t_g: float = 0.0
    tf_start: float = 0.0
    tf_end: float = 0.0
    drop: float = 0.0
    d_model: int = D_MODEL
    seed: int = 0


# ------------------------------------------------------------------------------------------------------------------------------ the head
class TacticalGoalPoint(nn.Module):
    """One query, 2 own `_DecoderLayer`s over DETACHED agent + BEV tokens. forward(agent_tokens, agent_pad, bev_tokens, bev_pad, cond) -> (mu [B, 2] metres, b [B, 2] > 0).

    ⛔ The signature is the leak rule (sec. 2.5): there is NO parameter through which a tactical-decoder tensor (situation queries, goal logits, action queries) could arrive."""

    def __init__(self, d_agent: int, d_bev: int, d_model: int = D_MODEL, n_layers: int = 2, n_heads: int = 4, t_g: float = 4.0):
        super().__init__()
        self.t_g, self.slot, self.d_model = float(t_g), slot_for(t_g), int(d_model)
        cfg = TAC.TacticalDecoderConfig(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_agent=d_agent, d_bev=d_bev)
        self.agent_in = nn.Linear(d_agent, d_model)
        self.bev_in = nn.Linear(d_bev, d_model)
        self.query = nn.Parameter(0.02 * torch.randn(1, 1, d_model))
        self.cond_in = nn.Linear(N_COND, d_model)                     # default (non-zero) init: the goal depends on the condition from step 0
        self.layers = nn.ModuleList(TAC._DecoderLayer(cfg) for _ in range(n_layers))
        for ly in self.layers:
            ly.film = TAC._QueryFiLM(d_model, N_COND)                 # the layer's FiLM sized to our 11-dim condition (zero-init, as in the recipe)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 4)                              # mu_xy, raw b_xy

    def forward(self, agent_tokens: Tensor, agent_pad: Tensor | None, bev_tokens: Tensor, bev_pad: Tensor | None, cond: Tensor) -> tuple[Tensor, Tensor]:
        kv = torch.cat([self.agent_in(agent_tokens), self.bev_in(bev_tokens)], dim=1)
        b_ = kv.shape[0]
        pad = None
        if agent_pad is not None or bev_pad is not None:
            ap = agent_pad if agent_pad is not None else torch.zeros(b_, agent_tokens.shape[1], dtype=torch.bool, device=kv.device)
            bp = bev_pad if bev_pad is not None else torch.zeros(b_, bev_tokens.shape[1], dtype=torch.bool, device=kv.device)
            pad = torch.cat([ap, bp], dim=1)
        q = self.query.expand(b_, -1, -1) + self.cond_in(cond.to(kv.dtype)).unsqueeze(1)
        for ly in self.layers:
            q, _ = ly(q, kv, pad, cond)
        o = self.out(self.norm(q[:, 0]))
        mu = o[:, :2] * GOAL_OUT_SCALE_M
        b = nn.functional.softplus(o[:, 2:]) + B_FLOOR_M
        return mu, b


def ego_condition(poses: Tensor, n_past: int, dt: float) -> Tensor:
    """[B, 4] measured ego motion (v0, a0, omega0, kappa0) at the LAST OBSERVED frame. Reads `poses[:, :n_past]` ONLY (via `refcv9_progress.ego_t0`, `refcv9_progress.py:142`)."""
    from tanitad.refs import refcv9_progress as P9
    from tanitad.models import kinematic_prior as KP
    v0, a0, om = P9.ego_t0(poses, n_past, dt)
    _a, k0 = KP.prior_controls("ha0_ext_pose", poses[:, :int(n_past)].to(torch.float32), int(n_past), None, dt=float(dt))
    if k0.dim() == 2:
        k0 = k0[:, 0]
    return torch.stack([v0, a0, om, k0.reshape(-1).to(torch.float32)], dim=1)


def build_condition(nav_1h: Tensor | None, ego: Tensor, g_str: Tensor | None = None) -> Tensor:
    """[B, 11] = [nav_1h (4; all-zero row when nav is None), ego (4), g_str.detach() (3; zeros unless L8-C)]. The ONLY inputs: no situation tensor can be named here."""
    b = ego.shape[0]
    nav = torch.zeros(b, N_NAV, dtype=ego.dtype, device=ego.device) if nav_1h is None else nav_1h.to(ego.dtype)
    st = torch.zeros(b, N_STR, dtype=ego.dtype, device=ego.device) if g_str is None else g_str.detach().to(ego.dtype)
    if nav.shape != (b, N_NAV) or ego.shape != (b, N_EGO) or st.shape != (b, N_STR):
        raise ValueError(f"[r10-tgp] condition parts {tuple(nav.shape)} / {tuple(ego.shape)} / {tuple(st.shape)} are not [B,{N_NAV}] / [B,{N_EGO}] / [B,{N_STR}]")
    return torch.cat([nav, ego, st], dim=1)


def predict(head: TacticalGoalPoint, agent_tokens: Tensor, agent_pad, bev_tokens: Tensor, bev_pad, cond: Tensor) -> tuple[Tensor, Tensor]:
    """The scene hook's call: the tokens are DETACHED here (the hierarchy reads perception and never trains it). mu / b stay ATTACHED (for the loss)."""
    return head(agent_tokens.detach(), agent_pad, bev_tokens.detach(), bev_pad, cond)


# ------------------------------------------------------------------------------------------------------------------------------ the feed (teacher / prediction)
@dataclasses.dataclass(frozen=True)
class Teacher:
    """Per-window decisions made BEFORE the forward: the GT goal, whether GT exists, and the two coins. `use_gt` already implies `gt_ok`."""
    gt: Tensor            # [B, 2]
    use_gt: Tensor        # [B] bool
    drop: Tensor          # [B] bool


@dataclasses.dataclass(frozen=True)
class Feed:
    goal: Tensor          # [B, 2] DETACHED
    b: Tensor             # [B, 2] DETACHED
    valid: Tensor         # [B] float 0/1; 0 = the no-goal row (goal and b are zeroed)


def before_forward(gen: torch.Generator, traj_tgt: Tensor, slot_valid: Tensor, step: int, steps: int, start: float, end: float, drop: float, slot: int) -> Teacher:
    """The trainer-side coin (beside `r8_before_forward`). `gen` is the DEDICATED generator (`r8_gen`): two draws per call, always, so the stream advances identically whatever the ratio."""
    b = traj_tgt.shape[0]
    r = tf_ratio(step, steps, start, end)
    dev = gen.device if hasattr(gen, "device") else "cpu"
    u_tf = torch.rand(b, generator=gen, device=dev).to(traj_tgt.device)
    u_dr = torch.rand(b, generator=gen, device=dev).to(traj_tgt.device)
    gt_ok = slot_valid[:, slot].bool()
    return Teacher(gt=traj_tgt[:, slot, :2].detach().float(), use_gt=(u_tf < r) & gt_ok, drop=u_dr < float(drop))


def const_teacher(b: int, device="cpu") -> Teacher:
    """The `const` feed (R10-F): every row is the no-goal row."""
    return Teacher(gt=torch.zeros(b, 2, device=device), use_gt=torch.zeros(b, dtype=torch.bool, device=device), drop=torch.ones(b, dtype=torch.bool, device=device))


def set_teacher(model, teacher: Teacher | None) -> None:
    """REFUSED in eval (as `set_r8_force` refuses training): eval always feeds the prediction."""
    if teacher is not None and not model.training:
        raise RuntimeError("[r10-tgp] the teacher setter is REFUSED in eval(): evaluation always feeds the TGP's own prediction")
    setattr(model, TEACHER_ATTR, teacher)


def apply_teacher(mu: Tensor, b: Tensor, t: Teacher) -> Feed:
    """The feed of an EXPLICIT teacher (pure; `resolve`'s training branch). WP7 also builds the `const` feed (R10-F, MM Q-C) with it:
    `apply_teacher(mu, b, const_teacher(B))` is the no-goal row on every row, in training AND in eval."""
    mu_d, b_d = mu.detach(), b.detach()
    one = torch.ones(mu.shape[0], device=mu.device)
    goal = torch.where(t.use_gt.unsqueeze(-1), t.gt.to(mu_d.dtype), mu_d)
    valid = one * (~t.drop).float()
    z = valid.unsqueeze(-1)
    return Feed(goal * z, torch.where(z > 0, b_d, torch.ones_like(b_d)), valid)


def resolve(model, mu: Tensor, b: Tensor) -> Feed:
    """The feed the planner reads. eval: the DETACHED prediction, always. training: the teacher's mix; a training forward with NO teacher set RAISES (never a silent prediction feed)."""
    t = getattr(model, TEACHER_ATTR, None)
    if not model.training:
        if t is not None:
            raise RuntimeError("[r10-tgp] a teacher is set on an eval() model")
        return Feed(mu.detach(), b.detach(), torch.ones(mu.shape[0], device=mu.device))
    if t is None:
        raise RuntimeError("[r10-tgp] a training forward with no teacher set: the feed would silently be the prediction. Call before_forward + set_teacher")
    return apply_teacher(mu, b, t)


# ------------------------------------------------------------------------------------------------------------------------------ generation + selection
def goal_features(x_tg: Tensor, feed: Feed, scale: float = FEAT_SCALE_M) -> Tensor:
    """[B, N, 6] = [(x_k(t_g) - g)/s (2), |x_k(t_g) - g|/s (1), g/s (2), valid (1)] from the CURRENT metric fan; every column is multiplied by `valid`, so the no-goal row is exactly 0."""
    g = feed.goal.to(x_tg.dtype).unsqueeze(1)
    d = x_tg - g
    n = torch.sqrt((d * d).sum(-1, keepdim=True) + 1e-6)
    v = feed.valid.to(x_tg.dtype).view(-1, 1, 1)
    f = torch.cat([d / scale, n / scale, (g / scale).expand_as(d), torch.ones_like(n)], dim=-1)
    return f * v


class GoalModulation(nn.Module):
    """q <- q (1 + gamma_i) + beta_i per decoder layer i, [gamma, beta] = valid * Linear(6 -> 2d)(features). ZERO-INIT: q * (1 + 0) + 0 == q exactly (the `PerCandidateModulation` argument)."""

    def __init__(self, n_layers: int, d_model: int):
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(N_FEAT, 2 * d_model) for _ in range(n_layers))
        for p in self.proj:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, i: int, q: Tensor, x_tg: Tensor, feed: Feed) -> Tensor:
        f = goal_features(x_tg, feed)
        gm, bt = (self.proj[i](f.to(q.dtype)) * feed.valid.to(q.dtype).view(-1, 1, 1)).chunk(2, dim=-1)
        return q * (1.0 + gm) + bt


class GoalSelection(nn.Module):
    """term_k = gamma_goal * (-|x_k(t_g) - g| / max(b, 0.5 m)) * valid, [B, N]. gamma_goal is a zero-init scalar."""

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x_tg: Tensor, feed: Feed) -> Tensor:
        d = x_tg - feed.goal.to(x_tg.dtype).unsqueeze(1)
        dist = torch.sqrt((d * d).sum(-1) + 1e-6)
        bm = feed.b.to(x_tg.dtype).mean(-1).clamp_min(B_MIN_M).unsqueeze(1)
        return self.gamma * (-dist / bm) * feed.valid.to(x_tg.dtype).unsqueeze(1)


# ------------------------------------------------------------------------------------------------------------------------------ loss
def laplace_nll(mu: Tensor, b: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """mean over valid windows of sum_xy (|y - mu| / b + log(2 b)); 0 (attached) when no window is valid."""
    per = ((target.to(mu.dtype) - mu).abs() / b + torch.log(2.0 * b)).sum(-1)
    m = valid.to(mu.dtype)
    return (per * m).sum() / m.sum().clamp_min(1.0)


def loss_term(model, mu: Tensor, b: Tensor, traj_tgt: Tensor, slot_valid: Tensor, extra: dict):
    """The weighted NLL, or None when the head is not built. Missing inputs refuse (never skip)."""
    head = getattr(model, HEAD_ATTR, None)
    if head is None:
        return None
    if slot_valid.shape[1] <= head.slot or traj_tgt.shape[1] <= head.slot:
        raise SystemExit(f"[r10-tgp] the batch has no slot {head.slot} (t_g {head.t_g} s)")
    nll = laplace_nll(mu, b, traj_tgt[:, head.slot, :2], slot_valid[:, head.slot])
    extra["r10_tgp_nll"] = nll.detach()
    extra["r10_tgp_n_valid"] = float(slot_valid[:, head.slot].float().sum())
    return float(getattr(model, WEIGHT_ATTR)) * nll


# ------------------------------------------------------------------------------------------------------------------------------ argv contract
def is_on(args) -> bool:
    return bool(getattr(args, DEST, False))


def config_from_args(args) -> R10TgpConfig:
    if not is_on(args):
        return R10TgpConfig()
    a, e = parse_tf(getattr(args, TF_DEST))
    return R10TgpConfig(enabled=True, w=float(getattr(args, W_DEST, 0.0) or 0.0), t_g=float(getattr(args, T_DEST)), tf_start=a, tf_end=e,
                        drop=float(getattr(args, DROP_DEST)), seed=int(getattr(args, "seed", 0) or 0))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, action="store_true", help="R10 L8-A: the tactical goal point (4 s) -> generation FiLM + selection term; train-time teacher schedule. Needs --refcv8, the four flags below")
    g.add_argument(W_FLAG, dest=W_DEST, type=float, default=0.0, help="TGP Laplace-NLL weight; REQUIRED > 0 with --r10-tgp. Default 0.0 = the zero-default invariant")
    g.add_argument(T_FLAG, dest=T_DEST, type=float, default=None, help="TGP horizon in seconds: a V3_HORIZONS knot inside the tactical band (2 s, 6 s]; REQUIRED with --r10-tgp (4.0)")
    g.add_argument(TF_FLAG, dest=TF_DEST, type=str, default=None, help="TGP teacher-forcing schedule START,END (linear in step); REQUIRED with --r10-tgp")
    g.add_argument(DROP_FLAG, dest=DROP_DEST, type=float, default=None, help="TGP no-goal-row probability in training; REQUIRED with --r10-tgp")


def pin_args(args) -> None:
    """Refusals, BOTH directions. OFF with no orphan flag: a no-op."""
    on = is_on(args)
    w = float(getattr(args, W_DEST, 0.0) or 0.0)
    t, tf, dr = getattr(args, T_DEST, None), getattr(args, TF_DEST, None), getattr(args, DROP_DEST, None)
    if not on:
        if w != 0.0 or t is not None or tf is not None or dr is not None:
            raise SystemExit(f"[r10-tgp] {W_FLAG} / {T_FLAG} / {TF_FLAG} / {DROP_FLAG} without {FLAG}: they would reach nothing (a dead flag)")
        return
    bad = []
    if not w > 0.0:
        bad.append(f"{W_FLAG} is {w:g}: the head would be built and never trained; name a positive weight")
    if t is None:
        bad.append(f"{T_FLAG} is not named (the default is not an experiment)")
    else:
        try:
            slot_for(float(t))
        except ValueError as e:
            bad.append(str(e))
        if not band_ok(float(t)):
            bad.append(f"{T_FLAG} {t} s is outside the PI tactical band ({BAND_LO_S} s, {BAND_HI_S} s]")
    if tf is None:
        bad.append(f"{TF_FLAG} is not named")
    else:
        try:
            parse_tf(tf)
        except ValueError as e:
            bad.append(str(e))
    if dr is None:
        bad.append(f"{DROP_FLAG} is not named")
    elif not (0.0 <= float(dr) < 1.0):
        bad.append(f"{DROP_FLAG} {dr} needs 0 <= p < 1")
    if not bool(getattr(args, "refcv8", False)):
        bad.append("--refcv8 is not set: the TGP rides the r8 feed")
    if bad:
        raise SystemExit(f"[r10-tgp] {FLAG} refused:\n  - " + "\n  - ".join(bad))


# ------------------------------------------------------------------------------------------------------------------------------ build
def attach(model, args, *, d_agent: int, d_bev: int, d_model: int = D_MODEL, n_layers: int | None = None, d_dec: int | None = None) -> R10TgpConfig:
    """Build iff `--r10-tgp`: `model.r10_tgp`, `model.core.decoder.r10_goal_mod` (one per decoder layer, width `d_dec`), `.r10_goal_sel`, and the attributes G-DVB reads. MUST run BEFORE
    `build_optimizer` and any resume. OFF: nothing is built or touched. All inits run in a forked RNG with a dedicated seed, so no existing draw moves."""
    cfg = config_from_args(args)
    if not cfg.enabled:
        return cfg
    dec = getattr(getattr(model, "core", None), "decoder", None)
    if dec is None:
        raise SystemExit("[r10-tgp] the model has no `core.decoder`: nothing to modulate")
    if getattr(model, HEAD_ATTR, None) is not None or getattr(dec, MOD_ATTR, None) is not None:
        raise SystemExit("[r10-tgp] the goal point is already attached")
    nl = int(n_layers if n_layers is not None else len(dec.layers))
    dd = int(d_dec if d_dec is not None else d_model)
    dev = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(cfg.seed) + SEED_OFFSET)
        head = TacticalGoalPoint(d_agent, d_bev, d_model=d_model, t_g=cfg.t_g)
        mod = GoalModulation(nl, dd)
        sel = GoalSelection()
    setattr(model, HEAD_ATTR, head.to(dev))
    setattr(dec, MOD_ATTR, mod.to(dev))
    setattr(dec, SEL_ATTR, sel.to(dev))
    setattr(model, WEIGHT_ATTR, float(cfg.w))
    setattr(model, DROP_ATTR, float(cfg.drop))
    setattr(model, SCHED_ATTR, (float(cfg.tf_start), float(cfg.tf_end)))
    setattr(model, CFG_ATTR, cfg)
    setattr(model, TEACHER_ATTR, None)
    return cfg


def stamp(model, args) -> dict | None:
    """config.json[r10_tgp]: what the launch declares AND what was built. None when OFF."""
    head = getattr(model, HEAD_ATTR, None)
    if head is None:
        return None
    dec = model.core.decoder
    return {"schema": SCHEMA, "declared": dataclasses.asdict(config_from_args(args)), "built": True, "t_g": head.t_g, "slot": head.slot, "n_params_head": int(sum(p.numel() for p in head.parameters())),
            "n_layers_mod": len(getattr(dec, MOD_ATTR).proj), "n_params_mod": int(sum(p.numel() for p in getattr(dec, MOD_ATTR).parameters())), "sched": list(getattr(model, SCHED_ATTR)),
            "drop": float(getattr(model, DROP_ATTR)), "key_prefixes": list(KEY_PREFIXES), "n_cond": N_COND,
            "inputs": "detached agent + BEV tokens; nav_1h; measured ego motion; g_str (detached); NO tactical-decoder tensor", "eval_feed": "prediction always"}


def declared_prefixes(args) -> tuple:
    """The warm-restart union exemption: exactly these key prefixes are admitted missing when `--r10-tgp` is declared, none otherwise."""
    return KEY_PREFIXES if is_on(args) else ()


# ------------------------------------------------------------------------------------------------------------------------------ G-DVB
def _dec(model):
    return getattr(getattr(model, "core", None), "decoder", None)


def dvb_check(model, args) -> list:
    """`built`: head exists <=> flag; one goal_mod per decoder layer; goal_sel exists; the loss weight/drop/schedule attributes are present."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, head, dec = is_on(args), getattr(model, HEAD_ATTR, None), _dec(model)
    out = []
    if declared != (head is not None):
        out.append(Mismatch(DEST, declared, head is not None, "model." + HEAD_ATTR, "argv and the build disagree"))
    if head is not None:
        mod, sel = getattr(dec, MOD_ATTR, None), getattr(dec, SEL_ATTR, None)
        if mod is None:
            out.append(Mismatch(DEST, "one goal_mod per decoder layer", None, "core.decoder." + MOD_ATTR, "the head is built but the generation modulation is not"))
        elif hasattr(dec, "layers") and len(mod.proj) != len(dec.layers):
            out.append(Mismatch(DEST, f"{len(dec.layers)} goal_mod layers", len(mod.proj), "core.decoder." + MOD_ATTR, "one modulation per decoder layer"))
        if sel is None:
            out.append(Mismatch(DEST, "goal_sel scalar", None, "core.decoder." + SEL_ATTR, "the head is built but the selection term is not"))
    return out


def dvb_check_weight(model, args) -> list:
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = float(getattr(args, W_DEST, 0.0) or 0.0), float(getattr(model, WEIGHT_ATTR, 0.0) or 0.0)
    out = []
    if abs(declared - built) > 1e-12:
        out.append(Mismatch(W_DEST, declared, built, "model." + WEIGHT_ATTR, "argv and the weight the LOSS multiplies by disagree"))
    if declared > 0.0 and getattr(model, HEAD_ATTR, None) is None:
        out.append(Mismatch(W_DEST, declared, "no head", "model." + HEAD_ATTR, "a weight with no head multiplies nothing"))
    return out


def dvb_check_t(model, args) -> list:
    from tanitad.train.declared_vs_built import Mismatch
    head, declared = getattr(model, HEAD_ATTR, None), getattr(args, T_DEST, None)
    out = []
    if head is None:
        if declared is not None:
            out.append(Mismatch(T_DEST, declared, None, "model." + HEAD_ATTR, "a horizon with no head"))
        return out
    if declared is None or abs(float(declared) - head.t_g) > 1e-9:
        out.append(Mismatch(T_DEST, declared, head.t_g, "model." + HEAD_ATTR + ".t_g", "argv and the built horizon disagree"))
    if int(round(head.t_g * 10)) not in v3.V3_HORIZONS or not band_ok(head.t_g):
        out.append(Mismatch(T_DEST, f"a V3_HORIZONS knot in ({BAND_LO_S}, {BAND_HI_S}] s", head.t_g, "model." + HEAD_ATTR + ".t_g", "not a plan knot inside the PI tactical band"))
    elif v3.V3_HORIZONS[head.slot] != int(round(head.t_g * 10)):
        out.append(Mismatch(T_DEST, f"slot of {head.t_g} s", head.slot, "model." + HEAD_ATTR + ".slot", "the slot is not the horizon's"))
    return out


def dvb_check_tf(model, args) -> list:
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = getattr(args, TF_DEST, None), getattr(model, SCHED_ATTR, None)
    if declared is None and built is None:
        return []
    if declared is None or built is None or tuple(parse_tf(declared)) != tuple(built):
        return [Mismatch(TF_DEST, declared, built, "model." + SCHED_ATTR, "argv and the attached schedule disagree")]
    return []


def dvb_check_drop(model, args) -> list:
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = getattr(args, DROP_DEST, None), getattr(model, DROP_ATTR, None)
    if declared is None and built is None:
        return []
    if declared is None or built is None or abs(float(declared) - float(built)) > 1e-12:
        return [Mismatch(DROP_DEST, declared, built, "model." + DROP_ATTR, "argv and the built drop probability disagree")]
    return []


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(W_DEST, "loss", dvb_check_weight)
    register(T_DEST, "built", dvb_check_t)
    register(TF_DEST, "built", dvb_check_tf)
    register(DROP_DEST, "built", dvb_check_drop)
