"""REF-C v3 — the goal-mediated strategic/tactical/operative hierarchy on the
supervised arm (the 4B-dominance proof track).

Design + pre-registration: ``TanitAD Research Lab/Architecture & Inference/
Research/2026-08-18-refc-v3-design/`` (``REFC_V3_DESIGN.md`` carries the edge
list E1..E12 this module implements; ``PREREG_REFC_V3.md`` commits the
experiment). This docstring repeats only what a reader of the CODE needs.

WHAT THIS MODULE IS
============================================================================
:class:`RefCV3Model` composes an UNMODIFIED :class:`tanitad.refs.refc.RefCModel`
with a goal cascade built from components the programme already measured:

  * strategic state  = the core's own ``StrategicCtx`` GRU (existing, trained);
    a new 771-param head reads a PREDICTED geometric route goal ``g_str`` off it
    (195 before the 2026-09-02 hierarchy rebalance widened ``d_ctx`` 64 -> 256
    to match flagship v7's ``d_str`` and refav1's ``d_ctx``);
  * tactical state   = :class:`tanitad.models.tactical.PhiTac` — the causal-TCN
    window pool that C116 found *tested, trained, and never called*. v3 WIRES
    the orphaned component instead of rebuilding it (one-implementation rule,
    the ``refc_select`` precedent). Conditioned on ``g_str`` through a
    ZERO-INIT FiLM (E4), so the cascade starts bit-inert;
  * tactical outputs = factored lat(3)/lon(3) heads (the 5-way priority
    collapse provably destroys the longitudinal decision — ``refc_tactical``),
    geometric goals ``g_tac`` [K, 4] = (x, y, heading, speed) at {2, 4, 6} s
    (the E4.1 label layout, verbatim), and a tactical latent for the decoder;
  * conditioning     = REF-C's two EXISTING external-tactical-brain ports —
    ``maneuver_logits`` (H19 anchor prior) and ``target_latent`` (zero-init
    FiLM on the decoder condition) — fed through the ``hierarchy_hook``
    argument of ``RefCModel.forward`` (one gated hook; with ``None`` the core
    forward is byte-identical to the pre-hook file);
  * selection        = distance to the predicted tactical goal at the 2 s slot,
    through :class:`tanitad.models.v6.GoalDistanceScorer` — the ONE selection
    mechanism our measurements support (candidate-INDEPENDENT reference: no
    winner's curse; error-rank FALLS with N; requirement curve measured —
    σ=0.5 m beats the trained selector separated, σ=1.0 m loses separated,
    ⇒ admission gate σ ≤ 0.8 m @ 2 s, a gate not a hope). Zero-init
    ``goal_gate`` + ``refc_select.apply_seam_clamp`` keep the emission
    bit-identical to the core at init.

GRADIENT POLICY (the v6 ``_cut()`` discipline, adopted)
============================================================================
Goals travel DOWNWARD detached: ``g_str`` into the tactical FiLM (E4), the
tactical latent into the decoder port (E7), and the goal point into selection
(E9). Each level trains by its OWN supervision; the selection objective cannot
corrupt the goal head (the ``cons_detach`` frozen-predictor discipline, applied
to goals). ⛔ CONSEQUENCE (C120): gradient probes are structurally BLIND to
these forward paths — the audit for the PI's goal/situation disjointness ruling
is therefore the INTERVENTION probe (``tanitad.eval.goal_provenance``), wired
into the tests and the launch preflight, never a doc note.

WHAT IS DELIBERATELY NOT HERE
============================================================================
* No learned fan re-scorer (SEL-1 REFUSED: winner's curse; v1.2 NOT separated).
* No roll-consistency argmin (+5.9787 m WORSE, measured).
* No MPC/CEM (C101: 35.8 % worse than CV at T1; and ``law_head`` cannot be
  iterated — argued from source in ``refc_select.py``).
* No ego state into any goal head — **TRUE FOR v3 ONLY, AND v4 REVERSES IT**
  (``ego_state_inject``). E11 refused ``v0 -> {z_tac, g_str, g_tac}`` on the
  2026-08-03 vision-only rule; the PI narrowed that rule twice (2026-09-02
  measured-``v``-at-cycle-time, 2026-09-03 *"the rule is ... anti-ECHO"*), and
  **E11'** makes the MEASURED t0 ego state a REQUIRED LIVE edge into all three
  goal nodes. The refusal is not deleted but MOVED: **E11'' refuses
  ``future_poses``/``future_actions`` into any goal node**, which is the edge
  the PI's *"and not the future one"* actually names. ⛔ With
  ``ego_state_inject=False`` (the default) this file still builds v3 and the
  original refusal still holds, pinned by
  ``test_T5b_the_ORIGINAL_E11_test_still_passes_on_a_v3_config``. See
  ``.../2026-09-03-refc-v4-design/PREREG_REFC_V4.md`` §3.
* No supplied route at inference (E12): the LAN corridor is the TRAINING LABEL
  for ``g_str`` only (``refc_goal_config`` precedent).

PARITY NOTE (the 6 s horizon). ``V3_HORIZONS`` extends the plan to 6.0 s. The
window ENUMERATION must keep ``max_horizon=20`` and fetch steps 21..60 by
CLAMP + validity mask (``tanitad/data/_contract.py:120`` re-selects windows
otherwise — REFC_V3_DESIGN.md §3). The loss helpers here therefore all take a
mask and are pinned to contribute EXACTLY ZERO gradient at masked slots.

⚠️ The 2 s-band reachability numbers (72.08 % clipped / 3.58x) were measured at
horizon_s=2.0 and MUST NOT be quoted for the 6 s band — the band is re-derived
from ``max(horizons)`` and its statistics are a property of THESE anchors at
THIS horizon (re-measure, never inherit).

Evidence classes: every number above is MEASURED with its artifact named in
REFC_V3_DESIGN.md §0; param costs of this module are MEASURED by
:func:`param_breakdown_v3` and pinned in band by ``tests/test_refc_v3.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tanitad.models.tactical import PhiTac
from tanitad.refs import goal_point as gp
from tanitad.refs import max_speed_input as msi
from tanitad.refs import refc
from tanitad.refs import refc_select as sl
from tanitad.refs import refc_tactical as tac
# ⭐ refcv6 (PI 2026-09-16). Imported at module scope, NOT lazily inside the
# constructor: a deferred import is how a build silently loses a seam when the
# module moves, and these three are cheap (no v6 model, no heavy data path).
from tanitad.refs import refcv6_max_speed as v6ms
from tanitad.refs import refcv6_selection as v6sel
from tanitad.refs import refcv6_tactical as v6tac
from tanitad.refs import refcv8_conditioning as r8c
from tanitad.refs import refcv10_scorer as _r10s
# refcv10 S3 / L8 (SPEC_REFCV10_S3 sec. 2.1-2.5). Module level, like every seam above. `refcv10_tgp` imports THIS module back; it
# reads `refc_v3` attributes only at call time, so the cycle resolves in either import order (pinned by test_r10_l8_wiring.py).
from tanitad.refs import refcv10_hier as _r10h
from tanitad.refs import refcv10_str as _r10str
from tanitad.refs import refcv10_tgp as _r10tgp
from tanitad.refs import refcv9_progress as r9p  # refcv9 R9-PF (--r9-progress-head; OFF builds nothing)
# ⭐ refcv7 (PI 2026-09-19): DrivoR's proven planning heads on the refcv6 build.
# Module scope for the same reason as the three above.
from tanitad.refs import refcv7_heads as r7h
from tanitad.refs import refcv7_oracle as r7o
from tanitad.refs import refcv7_toad as r7t
# ⛔⛔ G-HYG (SPEC_REFCV7 §2, 2026-09-26): `RefCV3Config` REFUSES an undeclared attribute at
# assignment -- see `tanitad/train/config_hygiene.py` and `refc.py`'s configs.
from tanitad.train.config_hygiene import strict_fields

__all__ = [
    "V3_HORIZONS", "SEAM_SLOT", "GOAL_TAU_STEPS", "RefCV3Config",
    "refc_v3_flat_config", "refc_v3_hier_config", "refc_v3_smoke_config",
    "refc_v3_sized_config", "refc_v3_small_config", "refc_v3_xl_config",
    "V3_SIZES", "V3_RIG_SIZES",
    "RefCV3Model", "config_delta", "param_breakdown_v3",
    "masked_goal_loss", "strategic_goal_loss", "selection_ce",
    "freeze_history_report",
    # --- v4 (E11' + E14) ---
    "WHEELBASE_CONST2P9", "EGO_DIMS", "ego_state_at_t0",
    "kinematic_goal_extrapolation", "refc_v4_config",
    "REGISTERED_DELTA_KEYS_V4",
]

#: 6.0 s @ 10 Hz — BINDING (PLAN_STEPS=60, DT=0.1). 0.5 s stride through the
#: operative band (0, 2], 1 s stride through the tactical band (2, 6].
V3_HORIZONS: tuple[int, ...] = (5, 10, 15, 20, 30, 40, 50, 60)
#: Index of step 20 (= 2.0 s) in V3_HORIZONS — the operative/tactical seam and
#: the SELECTION slot (the goal-distance admission curve was measured at 2 s
#: endpoints; the 6 s endpoint may not select until its own curve is measured).
SEAM_SLOT: int = 3
#: Tactical goal horizons in 10 Hz steps — MUST equal
#: ``refb_labels.GOAL_TAC_TAUS_STEPS`` / ``tactical.GOAL_TAC_TAUS_STEPS``
#: (asserted by tests; re-declared here because refs/ must not import scripts/).
GOAL_TAU_STEPS: tuple[int, ...] = (20, 40, 60)
#: Goal row layout, E4.1 verbatim: (x, y, heading, speed).
GOAL_DIMS: int = 4

# ============================================================================
# ⭐⭐ REF-C v4 — THE MEASURED EGO STATE AT t0 (E11', PI 2026-09-03)
# ============================================================================
# PI, verbatim: *"allow it to use the measured ego state (measured current
# speed, measured current acceleration, measured current yaw rate) and not the
# future one"*, under the narrowed vision-only rule: *"the rule is saying that
# the semantic understanding and the trajectory planning must be based on image
# frames and should avoid ECHO of the ego dynamics"*.
#
# ⭐ THE FINDING THAT MADE THIS CHEAP: neither derived channel needs a finite
# difference. MEASURED at source, `tanitad/data/physicalai.py:597-632`:
#     actions[:, 1] = ax        the dataset's OWN longitudinal accel — its
#                               docstring says explicitly "NOT d/dt(v), which
#                               differentiates interpolation noise and lags"
#     actions[:, 0] = atan(WHEELBASE * curvature)   an INVERTIBLE encoding of
#                               the dataset's OWN curvature column
# and `_contract.py:130` already returns `ep.actions[t:t+w]` in every window.
# So the brief's worst-case hazard (differencing noisy poses) does not arise:
# v4 READS two measured signals and differentiates nothing.
#
# ⚠️ THE WHEELBASE CANCELS, AND THAT IS NOT AN ACCIDENT WE MAY ASSUME.
# `WHEELBASE = 2.9` is wrong for 98.2 % of clips, but the cache stored
# `atan(2.9 * curvature)`, so `tan(steer)/2.9` recovers `curvature` EXACTLY —
# provided the cache is the LEGACY `const2p9` regime, which the parity corpus
# `physicalai-train-e438721ae894` is (`physicalai.py:82`). A `per_clip_v1`
# cache needs its per-clip L and is REFUSED below rather than silently
# mis-inverted: a wrong wheelbase would scale every curvature by L_true/2.9 and
# read exactly like a working channel.
#: The legacy wheelbase the parity caches encoded `steer` with. Inverting with
#: any OTHER value silently rescales curvature — hence the explicit refusal.
WHEELBASE_CONST2P9: float = 2.9
#: Ego block layout: (v0, a_long, yaw_rate, curvature, ego_keep). FOUR value
#: channels + the X15 validity bit.
EGO_DIMS: int = 5
#: Nav-arg block layout: (distance_norm, time_norm, args_valid) -- TWO value
#: channels from `vocab_v7.NAV_ARG_SLOTS` + the validity bit, EXACTLY the
#: `EGO_DIMS` shape above and for exactly the same reason. ⛔ The bit is not a
#: nicety: `NAV_FOLLOW_ROAD` carries `args: {}` on 2,897/2,897 train and 96/96
#: eval records, and `NavEmitter._args_for_window` defaults a missing slot to
#: 0.0, so without it the model is told "the turn is HERE, NOW" on the
#: follow-road majority. ⛔ UNITS: metres and seconds BEFORE normalisation;
#: the normalisation is fit-split-only (`NavArgStats`) and is stamped into
#: `config.json` beside the slot names.
NAV_ARG_DIMS: int = 3
#: The raw units the two value channels carry BEFORE normalisation. Written
#: into `config.json`; a run whose record lacks them is not quotable.
NAV_ARG_UNITS: tuple[str, ...] = ("distance_m:metres", "time_s:seconds")
#: Per-channel scales, so the block enters at ~unit magnitude. MEASURED on the
#: val epcache (40 ep / 7,963 frames): v std 3.671, a std 0.931, r std 0.159,
#: k std 0.055 — these are ~2 sigma, not guesses.
EGO_SCALE_V: float = 10.0
EGO_SCALE_A: float = 3.0
EGO_SCALE_R: float = 0.5
EGO_SCALE_K: float = 0.1


def ego_state_at_t0(poses_win: Tensor, actions_win: Tensor, *,
                    wheelbase_mode: str = "const2p9",
                    keep: Tensor | None = None) -> Tensor:
    """The MEASURED ego state at t0, as the ``[B, 5]`` block the model reads.

    ``poses_win``  ``[B, W, 4]`` = (x, y, yaw, speed) over the OBSERVED window.
    ``actions_win`` ``[B, W, 2]`` = (steer, accel) over the same window.
    Returns ``[B, 5]`` = ``(v0, a_long, yaw_rate, curvature, keep)`` at
    ``t0 = W-1`` — the LAST OBSERVED frame, the same index ``pose_last`` uses
    (``tanitad/data/_contract.py:137``).

    ⛔⛔ EVERY READ IS AT ``[:, -1]`` OF THE **OBSERVED** WINDOW. There is no
    index into the future here and there must never be one: the obvious wrong
    implementation of this feature is ``a0 = (future[:, 0, 3] - v0) / dt``,
    which would look identical in a config diff and would satisfy any *"does
    the goal use acceleration?"* check while violating the PI's *"not the
    future one"*. That is why the refused edge is PINNED interventionally
    (``future_poses -> any goal node`` must leave every goal node
    bit-identical) rather than asserted in a docstring — including this one.

    ⚠️ ``curvature`` is fed ALONGSIDE ``yaw_rate`` and not instead of it:
    ``yaw_rate = v0 * curvature`` VANISHES at standstill, and MEASURED 16.50 %
    of frames have ``v < 0.5 m/s``. A stopped car with the wheel turned has a
    real path geometry and a zero yaw rate. The two are algebraically dependent
    given ``v0``; that is disclosed, not hidden.
    """
    if wheelbase_mode != "const2p9":
        raise ValueError(
            f"ego_state_at_t0 can only invert the LEGACY 'const2p9' steer "
            f"encoding, got {wheelbase_mode!r}. A per-clip regime stored "
            f"atan(L_clip * curvature); inverting it with 2.9 rescales every "
            f"curvature by L_clip/2.9 and reads exactly like a working "
            f"channel. Pass the per-clip L through explicitly instead.")
    if poses_win.dim() != 3 or poses_win.shape[-1] != 4:
        raise ValueError(f"poses_win must be [B, W, 4], got "
                         f"{tuple(poses_win.shape)}")
    if actions_win.dim() != 3 or actions_win.shape[-1] != 2:
        raise ValueError(f"actions_win must be [B, W, 2], got "
                         f"{tuple(actions_win.shape)}")
    if poses_win.shape[1] != actions_win.shape[1]:
        raise ValueError("poses_win and actions_win must cover the SAME "
                         f"observed window: {poses_win.shape[1]} != "
                         f"{actions_win.shape[1]}")
    v0 = poses_win[:, -1, 3]                                # MEASURED speed
    a0 = actions_win[:, -1, 1]                              # MEASURED ax
    k0 = torch.tan(actions_win[:, -1, 0]) / WHEELBASE_CONST2P9   # curvature
    r0 = v0 * k0                                            # yaw rate [rad/s]
    if keep is None:
        keep = torch.ones_like(v0)
    return torch.stack([v0, a0, r0, k0, keep.to(v0.dtype)], dim=-1)


def ego_state_from_batch(batch: dict, *, wheelbase_mode: str = "const2p9",
                         device=None) -> Tensor:
    """The ``[B, 5]`` ego block from a ``V3Dataset`` batch. THE trainer entry.

    Reads ``pose_last`` ``[B, 4]`` (already ``ep.poses[t + w - 1]``, i.e. t0 by
    construction — ``_contract.py:137``) and ``actions`` ``[B, W, 2]`` at
    ``[:, -1]``. ⭐ Both fields are ALREADY in every window the contract
    returns; v4 adds no dataset field and no cache rebuild.

    ⛔ ``future_poses`` / ``future_poses_ext`` are NOT touched here and must
    never be: that is the refused edge E11' pins, and the pin is an
    interventional bit-identity check, not this sentence.
    """
    pose_last = batch["pose_last"]
    actions = batch["actions"]
    if device is not None:
        pose_last, actions = pose_last.to(device), actions.to(device)
    if actions.dim() != 3 or actions.shape[-1] != 2:
        raise ValueError(
            f"batch['actions'] must be [B, W, 2] = (steer, accel) over the "
            f"OBSERVED window, got {tuple(actions.shape)}. If it is missing, "
            f"the cache predates the action contract and the ego channels "
            f"cannot be derived — REFUSE rather than substitute zeros, which "
            f"would train a dead channel and read as 'ego does not help'.")
    return ego_state_at_t0(pose_last.unsqueeze(1).expand(-1, actions.shape[1],
                                                         -1),
                           actions, wheelbase_mode=wheelbase_mode)


def kinematic_goal_extrapolation(v0: Tensor, a0: Tensor, k0: Tensor,
                                 taus_s: Sequence[float]) -> Tensor:
    """⭐ ``ha0_ext`` — THE ECHO, in closed form, in the goal label's own frame.

    Constant longitudinal acceleration ``a0`` and constant curvature ``k0``
    from the measured t0 state, integrated exactly. Returns ``[B, K, 4]`` =
    ``(x, y, heading, speed)`` in the EGO FRAME OF t0 (+x forward, +y left,
    heading = wrap(yaw(t0+tau) - yaw(t0))) — which is verbatim the layout
    ``refb_labels.goal_tac_targets`` produces, so base and label live in the
    same frame and the residual is meaningful.

    ⛔⛔ THIS FUNCTION IS THE TRIVIAL SOLUTION, AND IT IS NOT SMALL. MEASURED
    2026-09-03 on the val epcache (40 ep, 1,041 windows @2 s / 801 @6 s):

        horizon   ha0 (const v)   ha0_ext (this)   ext beats ha0 by
          2.0 s     0.7040 m        0.4449 m           +36.80 %
          6.0 s     5.3547 m        4.4652 m           +16.61 %

    **0.4449 m at 2 s from ZERO PIXELS** is the same league as flagship v1's
    deployed 0.452 m. ⇒ any arm handed (v0, a0, k0) can reproduce the
    programme's headline 2 s number without reading the image, and the
    anti-echo bar at 2 s is 0.4449, NOT the 0.7040 of the old ``ha0`` control.

    ⚠️ Those two numbers are a corpus-kinematic property of THOSE windows. They
    are the design input and the gate's construction; they are NOT decision
    numbers. ``echo_gate`` recomputes both controls on the SAME windows as the
    model, paired — quoting 0.4449 against a differently-windowed model would
    be the ``df``/``step_s`` scope error in a new costume.

    A vehicle that would reverse under constant ``a0`` is STOPPED instead of
    run backwards: ``tau`` is clamped at ``-v0/a0`` when ``a0 < 0``. Physical,
    and it keeps the arc length monotone (a negative arc would rotate the
    heading the wrong way through ``theta = k0 * s``).
    """
    tau = torch.as_tensor(list(taus_s), dtype=v0.dtype,
                          device=v0.device).reshape(1, -1)      # [1, K]
    v0, a0, k0 = (t.reshape(-1, 1) for t in (v0, a0, k0))       # [B, 1]
    # Stop time under a deceleration; +inf when a0 >= 0 (never binds).
    t_stop = torch.where(a0 < 0, -v0 / a0.clamp(max=-1e-6),
                         torch.full_like(a0, float("inf")))
    ts = torch.minimum(tau.expand_as(v0 * tau), t_stop)         # [B, K]
    ts = ts.clamp_min(0.0)
    s = (v0 * ts + 0.5 * a0 * ts * ts).clamp_min(0.0)            # arc length
    speed = (v0 + a0 * ts).clamp_min(0.0)
    theta = k0 * s                                              # heading @ tau
    # x = sin(theta)/k, y = (1 - cos(theta))/k, with the k->0 limits x = s,
    # y = k s^2 / 2 taken by a Taylor branch (a bare divide is NaN at k = 0,
    # and k IS exactly 0 on straight windows — 0.40 % of frames carry a zero
    # steer and every synthetic corpus is entirely straight).
    small = k0.abs() < 1e-6
    k_safe = torch.where(small, torch.ones_like(k0), k0)
    x = torch.where(small, s, torch.sin(theta) / k_safe)
    y = torch.where(small, 0.5 * k0 * s * s, (1.0 - torch.cos(theta)) / k_safe)
    return torch.stack([x, y, theta, speed], dim=-1)            # [B, K, 4]


# ============================================================================
# Configs — the dominance pair differs in EXACTLY the registered lever set,
# and config_delta() below is the instrument that PINS that (C122's rule:
# "an ablation's 'everything else identical' must be DERIVED and pinned").
# ============================================================================

@strict_fields
@dataclass
class RefCV3Config:
    #: ⭐ v7 mandate default; the kinematic trainer passes "kin3"
    #: explicitly because its labels are the 3x3 kinematic classes.
    tac_vocab_version: str = "v7.0"
    """v3 = a core RefCConfig + the goal-cascade switch + shared sizing.

    ``hier`` is THE dominance lever (one switch builds/withholds the cascade).
    Every other field holds the SAME value in both arms, so the derived config
    delta is {hier, core.graft_target_latent} and nothing else — the decoder's
    target-latent FiLM must be CONSTRUCTED on the H arm (a port that is silently
    ignored is the bug class the seam refuses; ``refc.py:1313`` skips a None
    film), and that construction is part of the registered, measured delta.
    """
    core: refc.RefCConfig = field(default_factory=refc.RefCConfig)
    hier: bool = False                # THE lever: goal cascade on/off
    d_tac: int = 512                  # PhiTac output width (tactical state)
    tac_hidden: int = 256             # PhiTac conv width (1.71 M at 512/256/512)
    d_gcond: int = 64                 # strategic-goal conditioning embed (E4)
    goal_tau_steps: tuple[int, ...] = GOAL_TAU_STEPS
    scorer_tau_m: float = 1.0         # GoalDistanceScorer distance temperature
    seam_clamp: float = 1.0           # S4 cap on the selection graft (E9)
    seam_fail: float = 1.5
    seam_fail_frac: float = 0.75
    seam_fail_patience: int = 50
    #: MEASURED admission (v6.GoalDistanceScorer requirement curve, 881 w /
    #: 40 ep): the goal head must reach ≤ this 1-sigma endpoint error at 2 s
    #: before goal-selection deltas may be READ as improvements (PREREG §5).
    #: An eval-read rule, not a runtime switch — the zero-init gate + CE learn
    #: freely either way, and the read discipline lives in the prereg.
    admission_sigma_m: float = 0.8

    # --- D-ROLL-1: the tactical-goal TOKEN head is OPT-IN (2026-09-06) ------
    # ⭐⭐ THE FIELD EXISTS SO A BANKED CHECKPOINT REBUILDS WITH THE PARAMETER
    # SET IT WAS TRAINED WITH. D-TACGOAL-1 built `tac_goal_tok_head`
    # UNCONDITIONALLY under any non-`kin3` vocabulary. Every v7.0 checkpoint in
    # the programme was trained BEFORE that head existed, so a rebuild carried
    # 11,286 params (22 tokens x (d_tac + 1)) that the recorded
    # `param_breakdown` does not name -- and `refcv3_arm.cross_check_config`
    # correctly REFUSED, which made refcv4b@40284, all three local refcv3
    # checkpoints AND the LIVE refcv5 run on the A40 unrollable and
    # unresumable. MEASURED 2026-09-06: none of those five records carries a
    # `tac_goal_tok_head` ledger line; refcv4b/refcv5 `total` are 107,058,488
    # and 108,246,216 with the line ABSENT.
    #
    # ⚠️ Default OFF, for the reason this file already states twice --
    # `nav_args_inject` ("no banked arm's recipe changes") and the v4 pins
    # ("a default that moved would silently change a training in flight").
    # A new module that changes an existing arm's parameter set is a silent
    # capacity confound; opting in is a launch decision, recorded in `argv`.
    #
    # ⛔ THE VOCABULARY REMAINS A NECESSARY CONDITION, NOT A SUFFICIENT ONE.
    # `kin3` has no tactical goal vocabulary at all, so the head can never be
    # built there whatever this flag says -- 22 logits that can never be
    # supervised are the defect `effective_mask` exists to prevent.
    #
    # ⭐ ONE PREDICATE, ONE CONSUMER. `param_breakdown_v3` reports this line
    # by reading the BUILT OBJECT (`model.tac_goal_tok_head is not None`), never
    # by re-deriving this condition, so the ledger cannot go stale against the
    # constructor the way `refcv3_arm`'s `a_star` comment went stale against the
    # trainer ("exactly as the trainer computes it" -- true until 2026-09-04).
    # `test_refc_v3_rollability.py::test_ledger_line_tracks_the_built_object`
    # pins that there is no second copy of the condition to drift.
    tac_goal_tok_head: bool = False

    # --- E13: nav to the tactical and strategic layers (PI 2026-09-02) ------
    # BINDING: *"No training without feeding nav command to all layers."*
    # Before this, nav_cmd reached `self.core` and nowhere else. Additive and
    # ZERO-INIT, so a v3 checkpoint trained without it is unchanged at step 0.
    # ⛔ Does NOT relax E11 — `v0` remains refused into every goal node; nav is
    # a route command, which the admissibility ruling permits.
    nav_inject: bool = True

    # --- E13b: the nav command's CONTINUOUS ARGS (D-GSTR-1 P3, 2026-09-06) ---
    # ⭐ THE FIELD ALREADY EXISTS IN THE LABEL AND WAS NEVER FED. MEASURED:
    # `vocab_v7.NAV_ARG_SLOTS = ("distance_m", "time_s")`, written by
    # `s2_geom_emit_v7.nav_command()` on EVERY turn token (train TURN_L median
    # 27.3 m / 7.2 s, TURN_R 36.6 m / 7.4 s, max ~690 m / 33.6 s). v6/v7f FEED
    # both through `NavConditioner.arg_proj = Linear(2, d_embed)`; refav1
    # DISCARDS them; refcv3/refcv4b NEVER READ them -- the join takes
    # `nav.get("token")` and stores one integer. So refcv4b's nav input is
    # exactly the stripped BEARING that is separated WORSE by +2.3632 m, while
    # a goal carrying RANGE recovers 57.1 % of the longitudinal ceiling.
    #
    # ⛔ THREE SLOTS, NOT TWO -- the third is a VALIDITY CHANNEL and it is
    # not optional. MEASURED: `NAV_FOLLOW_ROAD` carries `args: {}` -- EMPTY on
    # 2,897/2,897 train and 96/96 eval records -- and the consumer's
    # `_args_for_window` defaults a missing slot to 0.0. A silent 0.0 is a LIE
    # that reads "the turn is HERE, NOW"; it is the `_ensure_ego` default trap
    # in a nav costume.
    #
    # ⛔ UNITS ARE DECLARED, NOT REMEMBERED. `distance_m` is METRES,
    # `time_s` is SECONDS, and both arrive ALREADY NORMALISED by fit-split
    # statistics (`tanitad.models.nav_conditioning.NavArgStats`). Units,
    # constants and semantics are stamped into `config.json` by the trainer.
    #
    # ⚠️ Default OFF: no banked arm's recipe changes.
    nav_args_inject: bool = False
    n_nav_commands: int = 4           # == len(refb.NAV_COMMANDS), test-pinned
    d_nav: int = 64

    # --- CAVEAT-A lever: is the hierarchy CONDITIONED or OPTIMISED? ---------
    # The E4/E7 `.detach()` buys clean attribution and costs joint optimisation:
    # the strategic goal head never learns whether its goal HELPED. Design item
    # D-4 registers the non-detached variant as a lever; the PI asked for it to
    # be addressed, so it is a switch with both settings runnable.
    # ⛔ E9's goal detach is deliberately NOT under this flag — that one is the
    # winner's-curse firewall (SEL-1's refusal), a different failure mode.
    uplink_grad: bool = True

    # --- ⭐⭐ v4: E11' + E14 (PI 2026-09-03) --------------------------------
    # ⛔ BOTH DEFAULT FALSE. With both off this class builds today's refcv3
    # BIT-IDENTICALLY (pinned by tests/test_refc_v4.py::test_v3_parity) — the
    # live 40,284-step run resumes through this file, so a default that moved
    # would silently change a training in flight.
    #
    # E11' — the measured ego state at t0 reaches {z_tac, g_str, g_tac}. This
    # RELAXES E11, which refused it. The relaxation is the PI's, twice narrowed:
    # the line is TIME (measured at t0, never future) plus ANTI-ECHO, not
    # MODALITY. What stays refused is unchanged and is listed in
    # `provenance_roles`.
    ego_state_inject: bool = False
    d_ego: int = 32                   # ego embed width (~= d_nav's 64 / 2)

    # --- ⭐⭐ E16: the MAX-SPEED (map/nav posted-limit) INPUT ---------------
    # PI 2026-09-01, reaffirmed 2026-09-06: *"introduce an input in the models
    # which corresponds the upper band value of speed band"*, then *"good idea
    # with quantization"*.
    #
    # ⛔ DEFAULT FALSE. With it off this class builds today's refcv3/refcv4b/
    # refcv5 BIT-IDENTICALLY — no module is constructed, so not one RNG draw
    # moves — which matters because a live 40,284-step run resumes through this
    # file. Pinned by tests/test_max_speed_wiring.py::test_v3_parity_when_off,
    # which compares against the PRE-PATCH file itself.
    #
    # ⭐ WHY IT IS ADMISSIBLE. `v_max_ms` STANDS IN FOR A MAP/NAV SPEED-LIMIT
    # SERVICE exactly as `nav_command` stands in for the nav system, and the PI
    # has ruled that class is an INPUT, not a training signal. We have no map;
    # this is the simulator for one.
    #
    # ⚠️ WHAT IT IS TRAINED ON, STATED SO NOTHING IS OVERSOLD. The label's
    # provenance is `ego-future`: max of the ego's OWN REALISED speed over
    # [anchor+2 s, +6 s]. That is a TRAIN/DEPLOY MISMATCH, not a leak — at
    # deployment the supplier is a posted limit the driver may not reach.
    # Quantization is COSMETIC as a leak fix (bin + v0 recovers R^2 0.9702 vs
    # v0-alone 0.8789, i.e. 75.4 % of the future survives) and REAL as a
    # SEMANTICS fix (raw v_hi sits BELOW the ego's own current speed on 34.8 %
    # of clips — incoherent for a ceiling; quantized, 8.4 %).
    # ⚠️ AND ITS RESIDUAL DEFECT: snapping UP from a STOPPED ego reports the
    # LOWEST limit (75 % of intersection clips get <= 30 km/h where a map would
    # say 50), so the channel can teach "slow ego => low limit". Not fixable in
    # this design; it needs a real map.
    #
    # ⛔ EVAL OBLIGATION, inseparable from this edge and identical to E13's: any
    # max-speed-conditioned result carries a SHUFFLE control (serve another
    # clip's ceiling) and a WITHHOLD control (valid = 0). Without them "the arm
    # improved" cannot be separated from "the arm gained a parameter".
    max_speed_input: bool = False
    max_speed_cfg: msi.MaxSpeedConfig = field(
        default_factory=msi.MaxSpeedConfig)

    # --- ⭐⭐ E15: the PREDICTED METRIC GOAL POINT (goal-point agent, 2026-09-06) ----
    # ⛔ DEFAULT FALSE. With it off this class builds today's refcv4b/refcv5 BIT-
    # IDENTICALLY (pinned by tests/test_goal_point_wiring.py::test_v3_parity_when_off),
    # which matters because a live run resumes through this file.
    #
    # WHY IT EXISTS, measured, not argued. E13's categorical nav is a PRESENCE-GATED
    # BIAS: inverting the token on all 1,743 commanded windows costs +0.0022 m
    # [-0.0006, +0.0052] ADE (NOT separated) while removing it costs +0.0961 m
    # separated — content 2.3 %, presence 97.7 %. And on the anchor fan an ORACLE 3-way
    # command's best deterministic decoding of the LATERAL index is "go straight" for
    # ALL THREE classes: it is bit-identical to the no-information goal and separated
    # WORSE than the model's own pick. A metric goal point at a fixed TIME beyond the
    # scored horizon recovers 78.4 % of the lateral and 57.1 % of the LONGITUDINAL
    # selection ceiling, both separated — and the longitudinal half is unreachable by a
    # bearing (separated worse by +2.36 m) or by a categorical command (which has no
    # longitudinal vocabulary at all).
    # `…/Research/2026-09-06-goal-point/{RESULT.md,PREREG.md}`.
    #
    # ⛔ The goal is PREDICTED from the strategic context (vision). It carries NO
    # situation-classifier output in any form — see goal_point.goal_point_provenance(),
    # which is written into the run's config.json rather than left in a docstring.
    goal_point_inject: bool = False
    goal_point_cfg: gp.GoalPointConfig = field(default_factory=gp.GoalPointConfig)
    # E14 — echo-quotiented goal supervision: g_tac = ha0_ext + delta, with a
    # ZERO-INIT delta head, so the model STARTS at the kinematic extrapolation
    # and every learned parameter is spent on what the ego state cannot
    # explain. Emits `g_tac_delta_absmean` / `echo_base_absmean` every step, so
    # "is it echoing?" is read off the LOG rather than inferred from an eval
    # three days later (the Caveat-B discipline applied to the echo).
    echo_base: bool = False

    # --- refcv6 §4: the DETR behaviour decoder over the scene embedding -----
    # ⭐ PI 2026-09-16: *"The tactical layer must learn to emitt the valid
    # tactical behaviors, choose the best architecture for it. It should learn
    # them from the scene embeddings, for the agent and the map."*
    #
    # ⛔ DEFAULT FALSE, like every other new seam in this file: a default that
    # moved would silently change a training in flight, and refcv5-v2 resumes
    # THROUGH this class. With it off, `tac_decoder_v6 is None` and the forward
    # is bit-identical to today's (pinned by
    # tests/test_refcv6_tactical.py::test_v3_parity_when_off).
    #
    # ⚠️ IT NEEDS THE SCENE. The decoder's keys/values are the agent slots and
    # the BEV tokens, so a build with `core.agents.enable = False` and no BEV
    # port has nothing to attend to; `__init__` REFUSES that combination rather
    # than constructing 2.23 M parameters (MEASURED, agents-only at d = 256 /
    # 2 layers) that read the unconditional prior and report as "behaviours
    # cannot be learned from the scene".
    tac_decoder_v6: bool = False
    tac_decoder_cfg: "v6tac.TacticalDecoderConfig" = field(
        default_factory=v6tac.TacticalDecoderConfig)
    #: The sigmoid threshold at which a behaviour counts as VALID for the
    #: selection gate and for the per-class report. ⛔ Not a free parameter to
    #: tune after seeing the result: it is stamped into `config.json` and the
    #: report carries precision beside recall at exactly this value.
    tac_decoder_valid_threshold: float = 0.5

    # --- refcv7 (PI 2026-09-19): DrivoR's proven planning heads -------------
    # `Project Steering/SPEC_REFCV7.md`. refcv7 = refcv6 + a WTA proposal
    # decoder (64 learned queries, one token per trajectory) + a DISENTANGLED
    # scorer trained against the PhysicalAI oracle (`refcv7_oracle`) + scorer-
    # driven selection. ⛔ Default False keeps every refcv6 / earlier build
    # bit-identical: the modules are built AFTER every existing module (so no
    # existing parameter's RNG draw moves) and the forward block is skipped.
    # ⛔ It NEEDS the refcv6 scene hook (the agent slots, the BEV tokens and the
    # [nav, max-speed, v0, a0] condition exist only there): `__init__` refuses
    # refcv7 without `tac_decoder_v6`.
    refcv7: bool = False
    refcv7_head_cfg: "r7h.Refcv7HeadConfig" = field(
        default_factory=r7h.Refcv7HeadConfig)
    #: average-pool factor on the stride-16 map before it becomes scorer/WTA
    #: image tokens (416x1024: 26x64 -> 13x32 = 416 tokens at 2)
    refcv7_img_pool: int = 2
    #: True: the DEPLOYED pick (`out["traj"]`) is the refcv7 scorer's argmax
    #: over the anchor fan + the WTA proposals; the refcv6 pick is kept as
    #: `out["traj_v3"]`. False: the scorer trains but does not select (arm).
    refcv7_select: bool = True
    #: the behaviour profile (DrivoR §3.4): QUALITY weights of the aggregate.
    #: Default = PDMS. Stamped; changing it at inference changes the driving
    #: style without retraining — never tuned on the scored split.
    refcv7_w_ttc: float = 5.0
    refcv7_w_ep: float = 5.0
    refcv7_w_comf: float = 2.0
    #: SPD hard mask margin above the fed set speed (m/s)
    refcv7_speed_margin_ms: float = 0.5
    #: ⭐ TOAD test-time search (arXiv 2606.07170) over the deployed pick.
    #: ⛔ EVAL/INFERENCE ONLY — never in `model.training`: a search inside the
    #: training loop would optimise the plan against a scorer that is still
    #: being fitted to it, and the trained weights would then depend on a
    #: procedure the loss never saw.
    refcv7_toad: bool = False
    refcv7_toad_iters: int = 5
    refcv7_toad_samples: int = 64
    refcv7_toad_fit_steps: int = 120
    #: the INFERENCE seed. Varying it on purpose is how the inference-variance
    #: floor is measured (the refav1 lesson: iCEM's own seed floor was ~0.30 m).
    refcv7_toad_seed: int = 0
    #: ⛔ **OFF is the PI's ruling, not a default someone picked.** 2026-09-17,
    #: verbatim: *"you can backpropagate to the trunk"*. With this False the BEV
    #: tokens reach the behaviour decoder ATTACHED, so the tactical loss shapes
    #: the shared ResNet trunk. True is the ABLATION — runnable, stamped into
    #: `config.json`, and never selected silently. ⚠️ The cost the ruling names
    #: is attribution: with it off the trunk is optimised FOUR ways (planner,
    #: map head, box head, tactical decoder) and the named mitigation is
    #: per-head `grad_abs_sum` plus the gradient-conflict detector, both of
    #: which must be ON for every arm from here.
    tac_decoder_bev_detach: bool = False

    # --- refcv6 §5: max speed as a FOUR-VALUE ONE-HOT INPUT -----------------
    # ⭐ The PI's correction of 2026-09-16: max speed is an INPUT, not a
    # tactical target, and it takes FOUR discrete values {30, 50, 100, 120}
    # km/h. This is a DIFFERENT channel from `max_speed_input` (E16), which is
    # a continuous scalar over an EIGHT-step ladder; both may not be on at once
    # (`__init__` refuses), because two ceilings in one condition make the arm
    # non-attributable.
    #
    # ⛔ EGO-FUTURE DERIVED. The trainer must stamp `speed_max_derivation_v6`
    # into `config.json` and `refcv6_max_speed.assert_speed_max_stamp_v6`
    # refuses to start without it — AND refuses the mirror, a control that
    # carries the stamp with the channel off.
    max_speed_onehot_v6: bool = False

    # --- v7F R1 EQUIVALENT (PI 2026-09-27: the max speed "must not be exceeded"); refcv8 audit 2026-10-18 ---
    # ⛔ `speed_ceiling_filter` only CHOOSES among the fan: a row with no compliant candidate keeps its whole
    # fan (`refcv6_selection.SpeedCeilingFilter`, `e9_rank`), so the EMITTED plan can exceed the fed ceiling.
    # True adds a CLAMP on the emitted plan (`refcv6_selection.cap_plan_to_limit`), INFERENCE ONLY
    # (`not self.training`: the label is the ego's own realised max, so the training plan must stay uncapped).
    # Default False = byte-identical to every banked arm. Needs `max_speed_onehot_v6` (the ceiling channel).
    plan_vmax_clamp: bool = False

    # --- refcv6 arm D: `--sampler ddim` with `--w-u0 0` (PI RULING 2026-09-11) -------------
    # ⛔ A DECLARED FIELD since 2026-09-26 (G-HYG). `_pin_refcv5_seams` set it as an AD-HOC
    # attribute, which survived only because nothing rebuilt `RefCV3Config` -- and nothing read
    # it either: `--ack-ddim-no-u0`'s help promises it is STAMPED into config.json, and the live
    # refcv6-r101-s0 config.json carries no such key (MEASURED 2026-09-26). `None` = not
    # acknowledged; the trainer now stamps it under `seams.u0_absent_under_ddim`.
    u0_absent_under_ddim: str | None = None
    # ⭐ SPEC_REFCV7 §7 (A2): the BANKED τ file behind `core.nav_compliance_tau_rad` and its sha256,
    # stamped under `seams.nav_compliance_tau_file`. Provenance only -- the decoder reads the float.
    # DECLARED (G-HYG): the pin sets the path, `train()` the sha256 after reading the file.
    nav_compliance_tau_file: str | None = None
    nav_compliance_tau_sha256: str | None = None
    # ⭐ refcv8 WP-B (DESIGN.md sec. 3): the tactical-conditioning switches. `enable=False` (the default) builds
    # nothing -- a refcv7 config is unchanged, field for field, in everything it builds.
    refcv8: "r8c.R8Config" = field(default_factory=lambda: r8c.R8Config())
    # ⭐ refcv9 R9-PF (REFCV9_INMODEL_DESIGN.md): the clean-split, regime-factored progress head. `enable=False`
    # (the default) builds nothing and enters no code path -- a refcv8 config is unchanged in everything it builds.
    refcv9: "r9p.R9Config" = field(default_factory=lambda: r9p.R9Config())

    @property
    def n_goal_taus(self) -> int:
        return len(self.goal_tau_steps)

    @property
    def goal_tau_seconds(self) -> tuple[float, ...]:
        """``goal_tau_steps`` in SECONDS at the binding 10 Hz (DT = 0.1).

        The E14 base is integrated in seconds while the taus are stored in
        10 Hz steps; deriving the conversion here (rather than at each call
        site) is the C-class rule that a derived constant is re-derived, never
        re-typed — a hardcoded 2/4/6 would silently become a different
        experiment the moment `goal_tau_steps` moves."""
        return tuple(float(s) * 0.1 for s in self.goal_tau_steps)


def _v3_core_base() -> refc.RefCConfig:
    """The SHARED core both arms train — every choice cites REFC_V3_DESIGN §2.

    small-class trunk (fan quality measured equal at matched K), base-class
    decoder geometry (base≈XL tie; decoder is ~1.7 ms of the tick), 128 anchors
    (the measured fan lever), 6 s horizons (binding), factored tactical head
    (collapse defect + Alpamayo 40.62 % dual-axis), reach clamp (measured inert
    on ADE, precondition for per-candidate work).
    """
    cfg = refc.RefCConfig()
    cfg.encoder = refc.CNNEncoderConfig(in_channels=9, image_size=256,
                                        base_width=64, blocks=(3, 6, 16, 6))
    cfg.decoder = refc.DecoderConfig(d=384, n_heads=8, layers=4, ff_mult=4,
                                     aux_hidden=384, diffusion_steps=2,
                                     noise_std=0.1)
    cfg.anchors = refc.AnchorConfig(n_anchors=128, pool_size=4096)
    cfg.trajectory = refc.TrajectoryConfig(horizons=V3_HORIZONS)
    # ⭐⭐ HIERARCHY REBALANCE (PI 2026-09-02, "very important"): the STRATEGIC
    # width is matched to the other arms so a cross-arm hierarchy comparison
    # attributes to DESIGN, not to CAPACITY.
    #   flagship v7 (train_v6_staged defaults):  d_tac 512 | d_str 256
    #   refav1 (RefAV1Config + brains):          d_model 512 / d_intent 256
    #                                            | d_ctx 256, str_dim 256
    #   refc v3 BEFORE this change:              d_tac 512 | d_ctx 64  <- 4x narrow
    # The tactical side already matched at 512; the strategic side did not, and
    # a 4x-narrower strategic context is a capacity confound sitting inside the
    # exact claim v3 exists to test (that the hierarchy earns its place).
    # ⚠️ `refc_v3_sized_config` moves the ENCODER ONLY, so this width is the
    # same at small/base/xl — the rebalance is a property of the arm, not of a
    # rung, which is what makes it comparable across the ladder too.
    cfg.strategic = refc.StrategicCtxConfig(hidden=512, d_ctx=256)
    cfg.factored_maneuver = True      # action space: both arms, never a lever
    # ⚠️ WHAT THIS FLAG MEANS CHANGED WHEN E11' LANDED, AND THE OLD COMMENT
    # ("goal path stays vision-pure") IS NOW FALSE IN A v4 BUILD. It is kept
    # False in BOTH v3 and v4, but for a different reason in each:
    #   v3: it IS the E11 refusal -- no ego reaches any goal head at all.
    #   v4: the ego reaches the hierarchy's goal path through its OWN embedding
    #       (`ego_state_inject`), so leaving this False keeps the CORE's own
    #       pooled aux lat/lon heads ego-free -- a control that sits inside the
    #       same arm -- and keeps the registered v4 delta at three keys instead
    #       of silently widening a second head's input.
    cfg.tactical_speed_input = False
    cfg.sel_reach_clamp = True        # precondition, measured inert on ADE
    # ⛔ AND `sel_accel_max` IS NOW RE-DERIVED AT THE PLANNED HORIZON, not
    # inherited. `refc.py:652` sets `horizon_s = max(horizons)*0.1`, so at
    # V3_HORIZONS the band is a*6.0. MEASURED 2026-09-04 on the refcv4
    # data-driven vocabulary, 19,602 held-out eval + 635,331 train windows:
    #   a=2.5 (the 2 s default) -> +-15.0 m/s, kills 18.02 %  <- near-vacuous
    #   a=2.0                   -> +-12.0 m/s, kills 26.23 %  <- the pick
    #   a=1.5                   -> +- 9.0 m/s, kills 38.18 %
    # The binding criterion is GT DELETION, not kill rate: a band that removes
    # the trajectory the ego actually flew is wrong, not conservative. At a=2.0
    # it deletes 0.000 % of eval and 0.007 % of train ground truth and moves the
    # oracle-in-vocabulary ADE by +0.00000 m. The trainer pins it through
    # `--sel-accel-max` (applied to BOTH arms, so the hier/flat delta is
    # unchanged). ⚠️ The 72.08 % / 77.28 % / 3.58x figures elsewhere in this
    # file are 2 s statistics and are NOT reproduced at 6 s -- see the module
    # docstring's standing warning, which this block is the discharge of.
    return cfg


#: ⭐ THE TWO SIZE RUNGS (PI 2026-08-21: "let have two versions of refcv3 small
#: and xl"). ONLY ``encoder.base_width``/``blocks`` differ — every other choice
#: in :func:`_v3_core_base` is shared, so the pair is a clean SCALE axis and not
#: a bundle of levers.
#:
#: ⛔ WHY XL EXISTS. ``D-008`` (2026-07-05, accepted by Sayed) sets model scale
#: **>= 250 M**, and it ties that to *"a scale where hierarchy is expressible"* —
#: which is precisely what v3 exists to test. The small rung MEASURES
#: 62,930,419, i.e. **4x under the decision**. The design justified small on
#: FAN-QUALITY grounds (*"small's fan is at least as tight as base's at every
#: matched K"*, *"base≈XL tie"*), and ⚠️ a tie on one metric does not retire a
#: SCALE decision.
#:
#: MEASURED 2026-08-21 by rebuilding at each rung:
#:     small  bw=64   core  60,882,074   hierarchy 2,048,345   TOTAL  62,930,419
#:     base   bw=88   core 104,707,298   hierarchy 2,097,497   TOTAL 106,804,795
#:     XL     bw=124  core 215,589,550   hierarchy 2,171,225   TOTAL 217,760,775
#: ⭐ The hierarchy cost is essentially CONSTANT across the ladder, so SCALE and
#: HIERARCHY are independent decisions — which is why they are separate configs.
V3_SIZES: dict[str, tuple[int, tuple[int, ...]]] = {
    "small": (64, (3, 6, 16, 6)),
    "base": (88, (3, 6, 16, 6)),
    "xl": (124, (3, 8, 20, 6)),
}

#: ⭐ THE VALIDATION RIG RUNG — **deliberately NOT in** :data:`V3_SIZES`.
#:
#: ``TanitAD_ValidateAIDesign`` §2 requires a design change to be validated on a
#: tiny rig (~19 M, ~29 min/arm on the dev box) BEFORE it earns compute. REF-C's
#: smallest REGISTERED rung is 63 M and does not fit that budget on the dev
#: box's 8,187 MiB RTX 4060, so v4's gate needed a rung of its own.
#:
#: MEASURED by building: ``tiny`` = **16,989,725** params (``small`` 63,158,525
#: at the same v7.0 heads) — inside the skill's band, and it moves the
#: **ENCODER ONLY**, exactly like every registered rung.
#:
#: ⛔⛔ WHY IT IS A SEPARATE DICT AND NOT A FOURTH ENTRY ABOVE. ``V3_SIZES`` is
#: read by ``refc_v3_scale_matrix`` and by the D-008 package decision, and
#: ``tests/test_refc_v3_scale_matrix.py`` asserts *"the hierarchy cost is near
#: constant across the ladder"* (spread < 10 %) — an assertion about the
#: REGISTERED ladder whose ``aligned`` adapter tracks the encoder's ``feat_dim``.
#: Adding a 2x-narrower encoder to that dict would break a guard that exists to
#: catch exactly this kind of quiet geometry drift, and "the test went red so I
#: widened the band" is how a guard stops guarding. The rig rung is therefore
#: reachable by name and invisible to the ladder.
#:
#: ⛔ NOTHING MEASURED AT THIS RUNG IS A MODEL CLAIM. It validates the DESIGN
#: (does the wiring fire, does the gate fail what it must fail) and never the
#: architecture's quality. No registry row may cite it.
V3_RIG_SIZES: dict[str, tuple[int, tuple[int, ...]]] = {
    "tiny": (32, (2, 2, 4, 2)),
}


#: ⭐⭐ THE v4 LEVER SET — pinned, not asserted (the C122 rule). The launch
#: preflight refuses unless ``config_delta(cfg_v4, cfg_v3)`` equals EXACTLY
#: this. `core.ego_valid_channel` is in the set ON PURPOSE and is NOT a hidden
#: second lever: admitting four channels whose withheld state is
#: indistinguishable from a real physical state would multiply the X15 defect,
#: so the flag is a PRECONDITION of the lever — the same relationship
#: `graft_target_latent` has to `hier` in refcv3's own registered delta.
REGISTERED_DELTA_KEYS_V4: frozenset = frozenset({
    "ego_state_inject", "echo_base", "core.ego_valid_channel",
})


def refc_v4_config(size: str = "small", *, hier: bool = True,
                   echo_base: bool = True) -> RefCV3Config:
    """⭐⭐ REF-C v4 — v3 at the same rung, plus E11' and (by default) E14.

    ``config_delta(refc_v4_config(s), refc_v3_sized_config(s))`` is
    :data:`REGISTERED_DELTA_KEYS_V4` exactly — asserted by
    ``tests/test_refc_v4.py``, so the "everything else identical" claim of
    ``PREREG_REFC_V4.md`` is DERIVED from the dataclasses rather than believed.

    ``echo_base=False`` builds the one-variable intermediate arm ``A-ego``
    (ego admitted, no echo quotient), which is what makes v3 -> A -> v4 two
    single-variable steps instead of one bundle.
    """
    cfg = refc_v3_sized_config(size, hier=hier)
    cfg.ego_state_inject = True
    cfg.echo_base = bool(echo_base)
    cfg.core.ego_valid_channel = True        # X15 — precondition, not option
    return cfg


def refc_v3_sized_config(size: str = "small", *, hier: bool = True
                         ) -> RefCV3Config:
    """v3 at one rung of the REF-C size ladder.

    ⚠️ ``size`` moves the ENCODER ONLY. The decoder, anchors, horizons, tactical
    factoring and reach clamp are ``_v3_core_base``'s and do not vary — so a
    small-vs-XL comparison attributes to scale, not to a config bundle. That is
    the C122 lesson applied to the size axis.

    ⭐ ``size`` may also name a rung of :data:`V3_RIG_SIZES` (``tiny``) — the
    validation-rig geometry. It is resolved here so the rig runs through the
    SAME builder as every registered rung (one implementation), but it is not a
    member of the registered ladder and nothing measured at it is a model claim.
    """
    table = (V3_SIZES if size in V3_SIZES
             else V3_RIG_SIZES if size in V3_RIG_SIZES else None)
    if table is None:
        raise ValueError(
            f"size must be one of {sorted(V3_SIZES)} "
            f"(or the validation rig rung {sorted(V3_RIG_SIZES)}), got {size!r}")
    bw, blocks = table[size]
    cfg = refc_v3_hier_config() if hier else refc_v3_flat_config()
    cfg.core.encoder = refc.CNNEncoderConfig(
        in_channels=cfg.core.encoder.in_channels,
        image_size=cfg.core.encoder.image_size,
        base_width=bw, blocks=blocks)
    return cfg


def refc_v3_small_config(hier: bool = True) -> RefCV3Config:
    """v3-small — the AS-REGISTERED rung (`PREREG_REFC_V3.md`). 62,930,419."""
    return refc_v3_sized_config("small", hier=hier)


def refc_v3_xl_config(hier: bool = True) -> RefCV3Config:
    """⭐ v3-XL — the ``D-008`` rung. 217,760,775 with the current hierarchy.

    ⚠️ Adopting this VOIDS the registered cost line in ``PREREG_REFC_V3.md``
    (~7-9 h A40/run at small). Amending a pre-registration BEFORE any read is
    legitimate; after a read it is not.
    """
    return refc_v3_sized_config("xl", hier=hier)


def refc_v3_flat_config() -> RefCV3Config:
    """v3-F — the flat arm. Incumbent REF-C seams only (ctx token + own-head
    H19), at the shared v3 sizing/horizon/action space."""
    return RefCV3Config(core=_v3_core_base(), hier=False)


def refc_v3_hier_config() -> RefCV3Config:
    """v3-H — the goal-cascade arm. Delta vs flat = {hier,
    core.graft_target_latent}, pinned by test_dominance_delta_is_pinned."""
    cfg = RefCV3Config(core=_v3_core_base(), hier=True)
    cfg.core.graft_target_latent = True
    return cfg


def refc_v3_smoke_config(hier: bool = True) -> RefCV3Config:
    """Tiny CPU pair for tests — same structure, same 8-slot horizon layout."""
    core = refc.refc_smoke_config()
    core.trajectory = refc.TrajectoryConfig(horizons=V3_HORIZONS)
    core.factored_maneuver = True
    core.sel_reach_clamp = True
    cfg = RefCV3Config(core=core, hier=hier, d_tac=32, tac_hidden=16,
                       d_gcond=8)
    if hier:
        cfg.core.graft_target_latent = True
    return cfg


# ============================================================================
# ⛔⛔ FIX-4 (D-REFCV6-CONFIG-BUILD, 2026-09-26): the refcv6 SELECTION surface, READ OFF THE
# BUILT MODEL. `provenance_roles()["selection_inputs"]` was a static literal emitted whenever
# the v6 decoder was on; refcv6-r101-s0's config.json declared the 8x8 tactical prior, the
# nav-compliance term and the max-speed argmax filter, and its decoder had built none of the
# three (no trainer flag reached `graft_tac8_prior` / `graft_nav_compliance` /
# `speed_ceiling_filter`). The declaration is now derived from the modules, keyed by name so
# G-DVB (`tanitad/train/declared_vs_built.py`) can check argv -> built -> declared by KEY.
# ============================================================================

#: ``(key, phrase)`` -- the phrase is what `selection_inputs` has always said for that mechanism.
REFCV6_SELECTION_MECHANISMS: tuple[tuple[str, str], ...] = (
    ("anchor_confidence", "anchor confidence (the decoder's own)"),
    ("maneuver_prior_5way", "image-only 5-way maneuver prior -> anchor prior (H19)"),
    ("image_prior_lat3_lon3",
     "image-only lat3/lon3 prior -> anchor prior (D-TAC1 factored head; in use because the "
     "8x8 tactical posterior does NOT replace it on this build)"),
    ("tac8_prior", "tactical lat/lon posterior -> anchor prior (DETACHED, "
                   "zero-init 8 -> n_anchors)"),
    ("behaviour_set", "valid-behaviour set over the 17 ADMISSIBLE tokens (DETACHED, "
                      "zero-init; the 5 situation columns are structurally dead)"),
    ("nav_compliance", "nav compliance (PARAMETER-FREE geometric predicate, one "
                       "zero-init gate)"),
    ("speed_ceiling", "max-speed ceiling (ARGMAX FILTER, no parameters)"),
)


def refcv6_selection_built(model) -> dict[str, bool]:
    """``{key: built}`` for every refcv6 selection mechanism, read off the MODULES.

    ⚠️ "Built" means the forward can act through it: the speed ceiling needs a fed limit
    (``max_speed_1h_v6``; without it ``v_limit_ms`` is +inf on every row and the filter is
    inert), and the behaviour set needs the gate that produces ``behaviour_term``.
    """
    dec = model.core.decoder
    tac8 = getattr(dec, "tac8_lat_to_anchor", None) is not None
    return {
        "anchor_confidence": True,
        "maneuver_prior_5way": getattr(dec, "maneuver_to_anchor", None) is not None,
        "image_prior_lat3_lon3": (getattr(dec, "lat_to_anchor", None) is not None
                                  and not tac8),
        "tac8_prior": tac8,
        "behaviour_set": (bool(getattr(dec, "graft_behaviour_sel", False))
                          and getattr(model, "tac_behaviour_gate_v6", None) is not None),
        "nav_compliance": getattr(dec, "navc_gate", None) is not None,
        "speed_ceiling": (bool(getattr(dec, "speed_ceiling_filter", False))
                          and getattr(model, "max_speed_1h_v6", None) is not None),
    }


def refcv6_selection_mechanisms(model) -> list[tuple[str, bool]]:
    """``[(phrase, built)]`` in the declared order -- the source of both
    ``selection_inputs`` (built) and ``selection_inputs_not_built`` (off)."""
    built = refcv6_selection_built(model)
    return [(phrase, bool(built[key])) for key, phrase in REFCV6_SELECTION_MECHANISMS]


# ============================================================================
# ⛔⛔ refcv7 RESTART FREEZE -- G-LIVE's ten ADMITTED dead groups, declared model-side
# ============================================================================
# At launch (fec3a0d) the launch gate ADMITTED these ten leaf groups by FLAG
# (`launch_gate.PROFILES["refcv7"]["live_dead_admitted"]`, PI 2026-09-27 ~20:55: "We dont need
# these modules for refcv7") and owed the model-side declaration at the next restart, because it
# touches code the binding runs recorded. Each is BYPASSED BY CONSTRUCTION under a flag of the
# launch argv; none is a wiring defect. MEASURED twice:
#   * G-LIVE's launch smoke (Thor, 100 steps, b16): exactly these ten of 474 leaf groups took
#     ZERO gradient (4,256,324 parameters, 20 tensors);
#   * the live run's own checkpoint at step 1,500 (ckpt.pt md5 c35966f7...): these 20 tensors are
#     the ONLY 20 of 808 optimiser entries with NO AdamW state -- AdamW creates state on the first
#     step a parameter has a `.grad`, so they had `.grad is None` on every one of 1,500 steps and
#     were never moved (not even by the decoupled weight decay, which AdamW applies only to
#     parameters with a gradient).
# ⇒ Freezing them leaves every OTHER parameter's trajectory bit-identical: `clip_grad_norm_` and
# AdamW both skip `.grad is None` tensors, so the frozen and the unfrozen build hand them the SAME
# tensor lists. What changes is the RECORD: they leave the optimiser and stop being counted as
# trained (`_gradreach.py`: a dead trainable tensor is a MEASUREMENT DEFECT).
# ⚠️ DECLARED, NOT DELETED: `requires_grad` is not serialised, so every banked checkpoint loads
# strictly. A resumed OPTIMISER is a different matter -- its param groups shrink by 20 entries;
# `…/2026-09-28-refcv7-restart-options/code/freeze/ckpt_freeze_convert.py` remaps a pre-freeze
# `ckpt.pt['opt']` and REFUSES if any dropped entry carries state.
# ⛔ The ARGV mirror of this table is `declared_vs_built.GRAD_UNREACHABLE_BYPASS_RULES`, written
# independently; G-DVB holds the two against each other.
#: (module path, the CORE-config flag that bypasses it, why)
BYPASS_DECLARATIONS: tuple[tuple[str, str, str], ...] = (
    ("core.strategic.gru", "no_strategic",
     "--no-strategic: the strategic context is computed only as a diagnostic (out['ctx']); "
     "no training loss reads it"),
    ("core.strategic.proj", "no_strategic",
     "--no-strategic: the strategic context projection, bypassed with the layer"),
    ("nav_to_str", "no_strategic",
     "--no-strategic: nav -> strategic ctx feeds only the diagnostic ctx; nav still reaches "
     "tactical (nav_to_tac) and operative (meas_in)"),
    ("str_goal_head", "no_strategic",
     "--no-strategic: the strategic goal head; its hindsight loss is dropped with the layer "
     "(goal_str_loss_applied False)"),
    ("gstr_embed", "no_strategic",
     "--no-strategic (S-BYPASS-2): the strategic goal's FiLM on the tactical latent is skipped"),
    ("gstr_film", "no_strategic",
     "--no-strategic (S-BYPASS-2): the strategic goal's FiLM on the tactical latent is skipped"),
    ("core.decoder.ctx_to_cond", "no_strategic",
     "--no-strategic (S-BYPASS-1): the decoder receives ctx=None, so ctx_to_cond never runs"),
    ("core.route_head", "no_strategic",
     "--no-strategic: the route readout; route_loss_applied is False and the route graft is off"),
    ("core.decoder.lat_to_anchor", "graft_tac8_prior",
     "--graft-tac8-prior (refcv6 sec. 4): the tactical 8x8 posterior REPLACES the image-only "
     "lat3 prior; the call site passes lat_prior=None"),
    ("core.decoder.lon_to_anchor", "graft_tac8_prior",
     "--graft-tac8-prior (refcv6 sec. 4): the tactical 8x8 posterior REPLACES the image-only "
     "lon3 prior; the call site passes lon_prior=None"),
)


def _module_at(root: nn.Module, path: str):
    node = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node if isinstance(node, nn.Module) else None


def declare_bypassed_by_flag(model: nn.Module) -> dict[str, str]:
    """Freeze + declare every BYPASS_DECLARATIONS module whose flag is ON in the core config and
    which this build constructed. -> ``{path: why}`` of what was declared (empty with both flags
    off: a build without them is untouched, bit for bit)."""
    from tanitad.models._gradreach import declare_grad_unreachable
    core_cfg = model.cfg.core
    done: dict[str, str] = {}
    for path, flag, why in BYPASS_DECLARATIONS:
        if not bool(getattr(core_cfg, flag, False)):
            continue
        mod = _module_at(model, path)
        if mod is None:
            continue
        declare_grad_unreachable(mod, why)
        done[path] = why
    return done


# ============================================================================
# ⛔ PI QUESTION Q8 (SPEC_REFCV10_S3 sec. 5 / 8, ESCALATED, OPEN) -- the situation queries inside the behaviour decoder
# ============================================================================
# `refcv6_tactical._DecoderLayer.forward` runs self-attention over ALL 38 queries (`refcv6_tactical.py:404`), so the five
# situation queries (YIELD + the four TRAFFIC_LIGHT_* tokens: `SITUATION_OUTPUT_TOKENS`) are mixed into the 16 lat/lon action
# queries, whose readouts are the refcv8 posterior / constraints that feed allocation, phi, selection and the tac8 prior.
# The only guard (`refcv8_conditioning.assert_no_situation_feed`) checks hypothesis NAMES. Until the PI rules, two DEFAULT-OFF
# instruments live here: `measure_tac_situation_mixing` (E-5: how much the situation queries move the action queries) and
# `RefCV3Model.set_tac_situation_mask` behind `--r10-tac-sit-mask` (the masking option, flag helpers below; WP8 wires the
# flag only after the ruling). Nothing in this file switches either on.
R10_SIT_MASK_FLAG, R10_SIT_MASK_DEST = "--r10-tac-sit-mask", "r10_tac_sit_mask"
R10_SIT_MASK_SCOPES: tuple[str, ...] = ("all", "action")


def add_r10_sit_mask_argument(g) -> None:
    """The Q8 option's argv switch (default OFF). For WP8 to add WITH `register_r10_sit_mask_dvb`, and only after the PI rules."""
    g.add_argument(R10_SIT_MASK_FLAG, dest=R10_SIT_MASK_DEST, action="store_true",
                   help="PI Q8 (OPEN): mask the five situation queries out of every non-situation query's self-attention in "
                        "the behaviour decoder. Default OFF. Changes a trained model's forward (breaks A1's warm-restart identity)")


def r10_sit_mask_dvb_check(model, args) -> list:
    """`built`: the mask hooks are on <=> the flag."""
    from tanitad.train.declared_vs_built import Mismatch
    declared = bool(getattr(args, R10_SIT_MASK_DEST, False))
    built = getattr(model, "_r10_sit_mask", None) is not None
    if declared != built:
        return [Mismatch(R10_SIT_MASK_DEST, declared, built, "model._r10_sit_mask", "argv and the built self-attention mask disagree")]
    return []


def register_r10_sit_mask_dvb(register) -> None:
    register(R10_SIT_MASK_DEST, "built", r10_sit_mask_dvb_check)


def tac_situation_query_index(dec) -> tuple[int, ...]:
    """The behaviour decoder's query rows that are situation OUTPUTS, read off its own token tuple (never typed)."""
    return tuple(i for i, t in enumerate(dec.tokens) if t in v6tac.SITUATION_OUTPUT_TOKENS)


def tac_action_query_index(dec) -> tuple[int, ...]:
    """The lat/lon ACTION query rows ([22 goals | 8 lat | 8 lon], the decoder's frozen order)."""
    n_g = len(dec.tokens)
    return tuple(range(n_g, n_g + len(dec.lat_actions) + len(dec.lon_actions)))


def tac_situation_attn_mask(dec, scope: str = "all") -> Tensor:
    """[Q, Q] bool, True = may NOT attend. Rows in ``scope`` (``all`` = every non-situation query; ``action`` = the action
    queries) lose the situation queries' KEYS. Situation rows keep their own view; no row is left without a key."""
    if scope not in R10_SIT_MASK_SCOPES:
        raise ValueError(f"[r10-q8] scope {scope!r} not in {R10_SIT_MASK_SCOPES}")
    sit = list(tac_situation_query_index(dec))
    if not sit:
        raise ValueError("[r10-q8] the behaviour decoder has no situation query: nothing to mask")
    q = int(dec.queries.weight.shape[0])
    rows = ([i for i in range(q) if i not in sit] if scope == "all" else list(tac_action_query_index(dec)))
    m = torch.zeros(q, q, dtype=torch.bool)
    m[torch.tensor(rows)[:, None], torch.tensor(sit)[None, :]] = True
    return m


def measure_tac_situation_mixing(model, run_forward, *, kinds: Sequence[str] = ("swap", "zero")) -> dict:
    """⭐ E-5 (SPEC_REFCV10_S3 sec. 2.5; MM Q8 = escalated): HOW MUCH do the situation queries move the action queries?
    A measurement for the PI, never a gate. ``run_forward() -> out`` is ONE deterministic forward of ``model`` (the caller fixes
    seeds and inputs). Reported:
      * ``attn_mass``: per layer, the self-attention weight the ACTION rows put on the situation KEYS (mean over batch and rows;
        heads averaged), beside the uniform share 5/38 -- read off the weights of the real forward;
      * per intervention ``kind`` on the situation queries' KEY/VALUE rows inside every self-attention (``swap`` = another
        window's states, a roll by one row of the batch; ``zero`` = zeroed) -- the query rows are untouched, so only the mixing
        edge is cut: max |delta| of the lat/lon logits, of the refcv8 posterior (``r8_logp_lat3`` / ``r8_logp_lon6``), of
        ``traj``, and the count of rows whose ``sel_idx`` flips.
    No parameter is changed; every hook is removed before returning."""
    dec = model.tac_decoder_v6
    sit, act = list(tac_situation_query_index(dec)), list(tac_action_query_index(dec))
    keys = ("tacv6_lat_logits", "tacv6_lon_logits", "r8_logp_lat3", "r8_logp_lon6", "traj")

    def _run_with(hooks):
        hs = []
        try:
            for mod, fn, kw in hooks:
                hs.append(mod.register_forward_pre_hook(fn, with_kwargs=True) if kw else mod.register_forward_hook(fn))
            with torch.no_grad():
                return run_forward()
        finally:
            for h in hs:
                h.remove()

    w_seen: list[Tensor] = []

    def _need_w(_m, args, kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"], kwargs["average_attn_weights"] = True, True
        return args, kwargs

    def _grab_w(_m, _inp, out):
        w_seen.append(out[1].detach())

    _run_with([(ly.self_attn, _need_w, True) for ly in dec.layers] + [(ly.self_attn, _grab_w, False) for ly in dec.layers])
    attn = []
    for w in w_seen:
        a = w[:, act][:, :, sit].sum(-1)                 # [B, n_act]: mass on the situation keys
        attn.append({"mean": float(a.mean()), "max": float(a.max()), "uniform_share": len(sit) / float(w.shape[-1])})
    def _kv_hook(kind):
        def _kv(_m, args, kwargs):
            q_, k_, v_ = args[0], args[1], args[2]
            k2, v2 = k_.clone(), v_.clone()
            if kind == "swap":
                k2[:, sit], v2[:, sit] = k_.roll(1, 0)[:, sit], v_.roll(1, 0)[:, sit]
            elif kind == "zero":
                k2[:, sit], v2[:, sit] = 0.0, 0.0
            return (q_, k2, v2) + tuple(args[3:]), kwargs
        return _kv

    # ⚠ the BASELINE goes through the same hook with nothing replaced: cloned key / value tensors take torch's general MHA
    # path, while `self_attn(h, h, h)` with one tensor may take the fused one in eval -- two kernels would make a delta
    # out of nothing. Baseline and intervention therefore run the SAME kernel and differ only in the replaced rows.
    base = _run_with([(ly.self_attn, _kv_hook("none"), True) for ly in dec.layers])
    rep = {"situation_queries": sit, "action_queries": act, "tokens": [dec.tokens[i] for i in sit],
           "n_layers": len(dec.layers), "attn_mass": attn, "interventions": {}}
    for kind in kinds:
        if kind not in ("swap", "zero"):
            raise ValueError(f"[r10-q8] intervention kind {kind!r} not in ('swap', 'zero')")
        pert = _run_with([(ly.self_attn, _kv_hook(kind), True) for ly in dec.layers])
        d = {k: (float((pert[k].float() - base[k].float()).abs().max()) if k in base and k in pert else None) for k in keys}
        d["sel_idx_rows_changed"] = int((pert["sel_idx"] != base["sel_idx"]).sum())
        d["n_rows"] = int(base["sel_idx"].shape[0])
        rep["interventions"][kind] = d
    rep["_reads"] = ("attn_mass: the share of the action queries' self-attention spent on the situation queries' states; "
                     "interventions: what replacing those states does downstream with nothing else changed. 0.0 under "
                     "set_tac_situation_mask(True) is the cut; a non-zero value is the size of the OPEN Q8 path, not a verdict.")
    return rep


# ============================================================================
# The model
# ============================================================================

def e9_rank(blended: Tensor, out: dict) -> tuple[Tensor, dict]:
    """E9's selection mask: the decoder's reach mask AND its speed-ceiling mask.

    ⛔ SPEC_REFCV7 A2 / PI R1: the fed set speed is a HARD cap on the EMITTED plan.
    `ceil_keep` exists only when the decoder's ceiling filter ran (inference; never in
    training while `speed_ceiling_in_training` is False), so training is unchanged.
    A row with no candidate under both masks keeps its reach-only ranking (the decoder's
    own empty-row rule: an unsatisfiable window is a measurement failure, not a licence
    to emit nothing) and is COUNTED, so obedience below 1.0 is always explained.
    """
    rank = blended
    tele = {}
    if "reach_keep" in out:            # post-guard mask (dead rows full)
        rank = blended.masked_fill(~out["reach_keep"], float("-inf"))
    ck = out.get("ceil_keep")
    if ck is not None:
        both = rank.masked_fill(~ck, float("-inf"))
        dead = ~torch.isfinite(both).any(dim=1)
        rank = torch.where(dead[:, None], rank, both)
        tele["e9_ceil_dead_frac"] = dead.float().mean().detach()
    # ⭐ refcv8 WP-B: a candidate not yet allowed to be EMITTED (allocated / prior-free before its flag) never wins;
    # with every candidate emittable the mask is all-True and this is a no-op (bit-identity).
    ek = out.get("r8_emit_keep")
    if ek is not None:
        r2 = rank.masked_fill(~ek, float("-inf"))
        dead = ~torch.isfinite(r2).any(dim=1)
        rank = torch.where(dead[:, None], blended.masked_fill(~ek, float("-inf")), r2)
    return rank, tele


#: refcv8 WP-B input widths, scaled by `refcv8_train.scale_nav` / `scale_rc` from the v9 release (WP-A INTEGRATION
#: sec. 3.2): nav args = (log1p(d_next/50), log1p(d_end/50), dyaw_next/90 deg, side +-1, log1p(lookahead/50), known)
#: and the route checkpoint = (x/50, y/50, psi/90 deg, valid) in the NOW vehicle frame. The validity bit is RE-APPLIED
#: in the model (the X15 rule): an invalid row is exactly zeros next to a 0.
R8_NAV_DIMS: int = 6
#: the refcv8 seams' DEDICATED init stream = cfg.refcv8.seed + this (enable_refcv8 forks the global RNG)
R8_INIT_SEED_OFFSET: int = 880_008
R8_RC_DIMS: int = 4


class RefCV3Model(nn.Module):
    """Core RefCModel + (gated) goal cascade. With ``hier=False`` this class is
    a TRANSPARENT wrapper: forward defers to the core untouched, and the
    state_dict is the core's under the ``core.`` prefix — pinned by tests."""

    def __init__(self, cfg: RefCV3Config, perc_rig: bool = False):
        super().__init__()
        self.cfg = cfg
        self._perc_rig = bool(perc_rig)      # refcv9 C7 (E1 perception rig); a plain bool, False everywhere else
        # ⭐⭐ S7 / E15 (GP-1) — THE RANKED-SCORE SEAM'S SLOT AND SCALE ARE
        # DERIVED HERE, BEFORE THE CORE IS BUILT, AND NEVER TYPED.
        #
        # ⛔ The failure this closes is not hypothetical, it is the derived-
        # constant trap (`HORIZON = round(6.0 * 10 / STRIDE)`): a hand-set
        # `gp_slot` compares the goal at t = 4 s against the anchor at some
        # OTHER time, and that arm trains, converges, and reports a plausible
        # number. Deriving it from THIS core's OWN horizons and THIS config's
        # OWN `t_goal_s` makes the two un-desyncable, and `goal_slot_index`
        # raises when the time is not a slot at all.
        if cfg.goal_point_inject:
            cfg.core.gp_slot = gp.goal_slot_index(
                cfg.goal_point_cfg.t_goal_s, cfg.core.trajectory.horizons)
            cfg.core.gp_scale_m = float(cfg.goal_point_cfg.range_norm_m)
        elif cfg.core.graft_gp_point:
            # The gate would exist with nothing to feed it: `gp_point` stays
            # None, the `r_terms` entry is skipped on every forward, and the
            # arm reads as "the geometric goal prior does nothing" while never
            # having had a goal. Refuse rather than manufacture that negative.
            raise ValueError(
                "core.graft_gp_point=True needs goal_point_inject=True — the "
                "S7 ranking term is fed by the E15 head's own prediction "
                "through the hierarchy hook. Without the head the gate is "
                "built, the term is never appended, and the arm would report "
                "the seam as inert while it was never wired.")
        # ⛔ E16 IS A HIERARCHY EDGE, AND A FLAT BUILD MUST SAY SO RATHER THAN
        # DROP IT. The two injection sites are `z_tac` and `ctx`, both of which
        # exist only under `hier`; a flat arm would construct the conditioner,
        # never call it, and report as +max-speed while running without it —
        # the same silent-drop class the `ego_state` / `nav_args` / `gp_point`
        # guards below refuse. Raised BEFORE the `not cfg.hier` return so it is
        # reached on the flat path too (the `preflight`-only lesson).
        if getattr(cfg, "max_speed_input", False) and not cfg.hier:
            raise ValueError(
                "max_speed_input=True on a FLAT build: the ceiling's two"
                " injection sites (z_tac, ctx) exist only in the hierarchy,"
                " so the channel would be built and never read. Use"
                " --arm hier, or turn the flag off.")
        # ⛔ refcv6's TWO new edges are hierarchy edges for exactly the same
        # reason, and are refused on the flat path for exactly the same reason.
        # Raised BEFORE the `not cfg.hier` return — the `preflight`-only lesson:
        # a guard placed after the early return covers one launch path of two.
        if (getattr(cfg, "tac_decoder_v6", False)
                or getattr(cfg, "max_speed_onehot_v6", False)) and not cfg.hier:
            raise ValueError(
                "[refcv6] ⛔ tac_decoder_v6 / max_speed_onehot_v6 on a FLAT "
                "build: the behaviour decoder and the 4-way ceiling are read "
                "through the hierarchy hook, which exists only under `hier`. "
                "A flat arm would construct them, never call them, and report "
                "as refcv6 while running refcv5. Use --arm hier, or turn the "
                "flags off.")
        if getattr(cfg, "plan_vmax_clamp", False):
            # ⛔ a clamp whose limit is +inf on every row is BUILT and INERT -- the false-provenance class
            if not getattr(cfg, "max_speed_onehot_v6", False):
                raise ValueError(
                    "[refcv8] plan_vmax_clamp without max_speed_onehot_v6: the clamp's limit IS the fed 4-way "
                    "set speed; with no channel every row's limit is +inf and the clamp is built and INERT.")
            # ⛔ the refcv7 scorer pick REPLACES out["traj"] after E9, so it would emit an unclamped plan
            if bool(getattr(cfg, "refcv7_select", False)):
                raise ValueError(
                    "[refcv8] plan_vmax_clamp with refcv7_select: the scorer's pick replaces the emitted plan "
                    "after the E9 block where the clamp sits -- the cap would not reach the plan.")
        self.core = refc.RefCModel(cfg.core, perc_rig=self._perc_rig)
        if self._perc_rig:
            return                  # refcv9 C7: NO hierarchy / tactical / goal modules are built on the rig
        if not cfg.hier:
            return
        if not cfg.core.hierarchy:
            raise ValueError("v3 hier needs core.hierarchy=True (pooled_seq)")
        if not cfg.core.graft_target_latent:
            raise ValueError(
                "v3 hier needs core.graft_target_latent=True — the decoder "
                "skips a None film (refc.py tgt_film), so feeding the port of "
                "a build that never constructed it would be a silently-ignored "
                "external prior, the exact bug class the seam refuses.")
        feat = self.core.encoder.feat_dim
        d_ctx = cfg.core.strategic.d_ctx
        k = cfg.n_goal_taus
        # E5 — the tactical state. THE existing, tested implementation
        # (tactical.py:99), first wiring (C116). Window = the core's window.
        self.phi_tac = PhiTac(d_op=feat, d_tac=cfg.d_tac,
                              window=cfg.core.window, hidden=cfg.tac_hidden)
        # E3 — strategic goal head (predicted geometric route goal off z_str).
        self.str_goal_head = nn.Linear(d_ctx, 3)
        # E4 — g_str conditions the tactical state. ZERO-INIT FiLM: at init the
        # cascade is exactly PhiTac (bit-inert conditioning), so the edge's
        # effect is attributable from step 0 (the H19/zero-init discipline).
        self.gstr_embed = nn.Linear(3, cfg.d_gcond)
        self.gstr_film = nn.Linear(cfg.d_gcond, 2 * cfg.d_tac)
        nn.init.zeros_(self.gstr_film.weight)
        nn.init.zeros_(self.gstr_film.bias)

        # E13 — nav into the TACTICAL and STRATEGIC states (PI 2026-09-02).
        # Its own embedding, never the core's: the core's nav path is a
        # measurement-encoder condition and sharing the table would couple two
        # unrelated conditioning surfaces through one gradient. ZERO-INIT
        # projections keep the arm bit-identical to a nav-less v3 at step 0, so
        # the delta this edge buys is attributable to training, not to init.
        # ⭐⭐ E15 — THE PREDICTED METRIC GOAL POINT. Structurally the E13 nav block
        # with the 4-row categorical table replaced by an MLP over a METRIC vector, and
        # deliberately so: same sites, same additive form, same zero-init, so the ONE
        # variable between the arms is the TYPE of the conditioning signal.
        # ⛔ The head is a bare Linear on purpose. Giving the goal more capacity than
        # E13's embedding would make the comparison a CAPACITY comparison (C34: match
        # capacity before attributing an effect to information).
        if cfg.goal_point_inject:
            self.gp_head = gp.GoalPointHead(cfg.core.strategic.d_ctx)
            self.gp_cond = gp.GoalPointConditioning(
                cfg.goal_point_cfg.d_goal, cfg.d_tac, cfg.core.strategic.d_ctx)
            # DERIVED from THIS core's horizons, not from the module-global
            # V3_HORIZONS: a build whose trajectory horizons were resized would
            # otherwise carry a slot that indexes a bank it does not have.
            self.gp_slot = gp.goal_slot_index(
                cfg.goal_point_cfg.t_goal_s, cfg.core.trajectory.horizons)
        else:
            self.gp_head = None
            self.gp_cond = None
            self.gp_slot = None

        if cfg.nav_inject:
            # ctx is the StrategicCtx token the hook receives — d_ctx (64),
            # read from the CORE'S OWN config so a resize cannot desync them.
            d_ctx = cfg.core.strategic.d_ctx
            self.nav_inj = nn.Embedding(cfg.n_nav_commands, cfg.d_nav)
            self.nav_to_tac = nn.Linear(cfg.d_nav, cfg.d_tac)
            self.nav_to_str = nn.Linear(cfg.d_nav, d_ctx)
            for lin in (self.nav_to_tac, self.nav_to_str):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            # ⭐ E13b -- the args ride the SAME embedding by ADDITION, which
            # is `NavConditioner.encode`'s contract verbatim
            # (`embed(token_id) + arg_proj(args)`), not a new one. Following
            # that class rather than importing it is deliberate: its
            # `arg_proj` is `Linear(2, d_embed)` and widening it to 3 would
            # change the shape every v6/v7f checkpoint loads.
            # ⛔ NOT zero-init, and that is the CORRECT reading of the
            # contract: in `NavConditioner` it is the OUTPUT projection
            # (`layer_proj`) that is zeroed, never `arg_proj`. Here
            # `nav_to_tac`/`nav_to_str` ARE the output projections and are
            # already zeroed above, so the whole nav term is exactly 0 at
            # step 0 with or without this line -- bit-identity is already
            # bought, and a second zero would only stall this projection's
            # gradient by one step for nothing.
            self.nav_arg_proj = (nn.Linear(NAV_ARG_DIMS, cfg.d_nav)
                                 if cfg.nav_args_inject else None)
        else:
            self.nav_inj = None
            self.nav_arg_proj = None

        # ⭐⭐ E11' — THE MEASURED EGO STATE INTO THE TACTICAL AND STRATEGIC
        # STATES (PI 2026-09-03). Structurally the E13 nav block one edge over,
        # and deliberately so: its own embedding (never the core's measurement
        # encoder — sharing would couple two unrelated conditioning surfaces
        # through one gradient) and ZERO-INIT projections.
        #
        # ⚠️ WHAT ZERO-INIT DOES AND DOES NOT BUY HERE — stated precisely,
        # because the first draft of this comment OVERCLAIMED and the tiny-rig
        # test caught it. It buys that **the EDGE is bit-inert at init**:
        # within one v4 model, changing `ego_state` leaves `z_tac`, `ctx`,
        # `g_str` and `traj` bit-identical, so any later delta is attributable
        # to TRAINING (`test_T6_the_ego_edge_is_bit_inert_at_init`).
        # ⛔ It does NOT buy that a v4 model equals a v3 model at step 0: the
        # required `core.ego_valid_channel=True` widens `d_meas_in` by one, so
        # the measurement Linear has a different SHAPE and every subsequent RNG
        # draw shifts. Seeding does not fix that, it HIDES it. The two arms are
        # compared by TRAINING them, never by an init identity that is false.
        #
        # ⛔ WHAT THIS DOES NOT RELAX. The situation classifier's output is
        # still refused into every goal node (PI 2026-08-03, UNCHANGED), the
        # LAN corridor is still label-only at inference (E12, UNCHANGED), and
        # ANY future ego quantity is refused — that last one is now the audit's
        # PINNED NEGATIVE EDGE, because E11's negative became a positive and a
        # provenance audit with no refused edge left has no teeth.
        if cfg.ego_state_inject:
            if not cfg.core.ego_valid_channel:
                raise ValueError(
                    "ego_state_inject requires core.ego_valid_channel=True. "
                    "With ego_dropout > 0 and no validity bit, a WITHHELD ego "
                    "channel is byte-identical to a genuine physical zero, and "
                    "the mechanism is DIFFERENT PER CHANNEL — MEASURED, val "
                    "epcache (census_val40.json / zero_probe_val40.json): "
                    "v0 is EXACTLY 0.0 on 11.00 % of frames and its [0, 0.1) "
                    "bin holds 12.63x the next (a hard atom: withheld reads as "
                    "a genuine standstill); curvature is exactly 0.0 on "
                    "0.387 % (reads as a genuinely straight wheel); yaw_rate "
                    "on 11.34 %. "
                    "⚠ a_long is NEVER exactly 0.0 (0.000 % of 7,963 frames) "
                    "— an earlier version of this message claimed 0 was its "
                    "MODE and that was an inherited plausibility, not a "
                    "measurement. It is still unsafe to zero-fill: 0.0 sits at "
                    "the CENTRE of its density (mean -0.1607, std 0.9312), so "
                    "a withheld value reads as an ordinary cruise and the "
                    "model cannot tell 'no reading' from 'not accelerating'. "
                    "Admitting three more channels whose withheld state is a "
                    "confident lie would multiply the X15 defect by four, so "
                    "the flag is a PRECONDITION of the lever, not an option "
                    "beside it.")
            self.ego_inj = nn.Linear(EGO_DIMS, cfg.d_ego)
            self.ego_to_tac = nn.Linear(cfg.d_ego, cfg.d_tac)
            self.ego_to_str = nn.Linear(cfg.d_ego, d_ctx)
            for lin in (self.ego_to_tac, self.ego_to_str):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        else:
            self.ego_inj = None
        # ⭐ E16 — the speed ceiling gets its own conditioner, structurally
        # identical to `nav_to_tac`/`nav_to_str` (E13) and `ego_to_tac`/
        # `ego_to_str` (E11'). `MaxSpeedConditioner` zero-inits BOTH output
        # projections itself, so an ON build's EMISSION is bit-identical at
        # step 0 and an ON-vs-OFF comparison is attributable.
        # ⛔ ONE CONSTRUCTION SITE, GATED. The D-ROLL-1 regression was a head
        # built unconditionally: 11,286 params no recorded `param_breakdown`
        # named, which made refcv4b, three refcv3 checkpoints and a LIVE
        # refcv5 run unrollable. The gate is the flag, and
        # `param_breakdown_v3` reads the BUILT OBJECT rather than re-deriving
        # this condition, so the ledger cannot drift from the constructor.
        if cfg.max_speed_input:
            self.max_speed_cond = msi.MaxSpeedConditioner(
                cfg.d_tac, d_ctx, cfg.max_speed_cfg)
        else:
            self.max_speed_cond = None
        # E6 — factored tactical decision heads on z_tac (the H arm's decision
        # supplier; the core's own pooled-based heads keep training as the
        # shared aux surface in BOTH arms, so the supervision surface is
        # identical and only the DECISION SOURCE differs).
        # ⭐ v7 mandate (PI 2026-08-27), with the SUPERVISION fact stated:
        # these heads TRAIN against `tac.window_factored_labels` — the
        # KINEMATIC 3x3 — so "kin3" is what today's trainer can supervise;
        # v7.0 (8x8, the FlyWheel space) is the go-forward head and NEEDS
        # v7 labels. The trainer PINS its version and `refc_v3_train`
        # refuses a head/label width mismatch loudly.
        _vv = getattr(cfg, "tac_vocab_version", "kin3")
        if _vv == "kin3":
            _nlat, _nlon = tac.N_LAT, tac.N_LON
        else:
            from tanitad.models.v6 import (tactical_lat_actions,
                                           tactical_lon_actions_v)
            _nlat = len(tactical_lat_actions(_vv))
            _nlon = len(tactical_lon_actions_v(_vv))
        self.tac_vocab_version = _vv
        self.lat_head_tac = nn.Linear(cfg.d_tac, _nlat)
        self.lon_head_tac = nn.Linear(cfg.d_tac, _nlon)
        # ⭐⭐ D-TACGOAL-1 — THE TACTICAL GOAL *TOKEN* HEAD (2026-09-06).
        # The v7 emitter mints a 22-token tactical goal SET on every clip
        # — including the traffic-light COLOUR — and until now nothing
        # was sized on it, so no gradient could reach it. That structural
        # absence is why the model never brakes for a red light and why
        # lane changes never activate: the labels existed, nothing taught
        # them (audit `2026-09-06-label-vocab-audit/AUDIT_RESULT.json`).
        #
        # ⚠️ NOT `tac_goal_head` — that name is TAKEN, by the GEOMETRIC
        # goal regressor two lines below. Two different objects called
        # "the tactical goal head" is how one arm's number gets quoted
        # for the other.
        #
        # ⚠️ It exists ONLY under a v7 vocabulary. `kin3` has no tactical
        # goal vocabulary at all, so building it there would be 22 dead
        # logits that can never be supervised — the same defect
        # `effective_mask` exists to prevent one layer down.
        #
        # ⛔⛔ D-ROLL-1 (2026-09-06) — AND IT IS OPT-IN, because a v7
        # vocabulary is NECESSARY BUT NOT SUFFICIENT. Built on the vocabulary
        # alone, this head added 11,286 params to every rebuild of a checkpoint
        # trained before it existed, so the recorded `param_breakdown` no longer
        # described the weights and `refcv3_arm.cross_check_config` REFUSED —
        # refcv4b@40284, three local refcv3 checkpoints and the LIVE refcv5 A40
        # run all became unrollable, and refcv5 unresumable, in one commit.
        # The guard was right; the CONSTRUCTION was wrong. See
        # `RefCV3Config.tac_goal_tok_head` for why the default is OFF.
        self.tac_goal_tok_head = None
        if _vv != "kin3" and bool(getattr(cfg, "tac_goal_tok_head", False)):
            from tanitad.models.v6 import TACTICAL_GOAL_VOCAB_VERSIONS
            from tanitad.refs.tac_goal_head import TacGoalTokenHead
            _goal_toks = TACTICAL_GOAL_VOCAB_VERSIONS[_vv]
            self.tac_goal_tok_head = TacGoalTokenHead(
                cfg.d_tac, n_tokens=len(_goal_toks))
            self.tac_goal_tokens = tuple(_goal_toks)
        # ⭐⭐ refcv6 §4 — THE DETR BEHAVIOUR DECODER OVER THE SCENE EMBEDDING.
        #
        # ⛔ IT IS NOT A SECOND COPY OF `tac_goal_tok_head`. That head reads
        # `z_tac` — a POOLED IMAGE latent plus nav plus ego — and emits the same
        # 22 logits. This one attends to the AGENT SLOTS and the BEV TOKENS,
        # which is what the PI asked for and what `z_tac` structurally cannot
        # do: a pooled vector has no addressable agents and no map. Running both
        # would put two heads on one loss and make neither attributable, so
        # `__init__` refuses the pair.
        self.tac_decoder_v6 = None
        self.max_speed_1h_v6 = None
        if bool(getattr(cfg, "tac_decoder_v6", False)):
            if _vv == "kin3":
                raise ValueError(
                    "[refcv6] ⛔ tac_decoder_v6 needs a v7 tactical vocabulary "
                    "(tac_vocab_version='v7.0'); `kin3` has no 22-token goal "
                    "set, so 22 validity logits could never be supervised — "
                    "the defect `effective_mask` exists to prevent, one layer "
                    "up.")
            if self.tac_goal_tok_head is not None:
                raise ValueError(
                    "[refcv6] ⛔ tac_goal_tok_head AND tac_decoder_v6 are both "
                    "on. Two heads emitting the same 22 tokens under one loss "
                    "is not an ablation, it is a confound: neither head's "
                    "per-class number could be attributed. Pick one.")
            _ag = getattr(cfg.core, "agents", None)
            _has_agents = bool(_ag is not None and getattr(_ag, "enable", False))
            _has_bev = int(getattr(cfg.tac_decoder_cfg, "d_bev", 0)) > 0
            if not _has_agents and not _has_bev:
                raise ValueError(
                    "[refcv6] ⛔ tac_decoder_v6 is on but this build has "
                    "NEITHER agent slots (core.agents.enable) NOR a BEV port "
                    "(tac_decoder_cfg.d_bev > 0). The decoder's keys and values "
                    "ARE the scene; with none it would attend to nothing, emit "
                    "the unconditional prior, and read as 'tactical behaviours "
                    "cannot be learned from the scene' — a refutation "
                    "manufactured by a wiring gap (the refcv5 WP-6 rule).")
            _tdc = cfg.tac_decoder_cfg
            if _has_agents:
                # ⛔ THE AGENT TOKEN WIDTH IS READ OFF THE CORE, NEVER TYPED.
                # `refc.py:2966` builds `AgentTokenEmbed(cfg.decoder.d, ...)`,
                # so the tokens are exactly `decoder.d` wide; a hand-set
                # `d_agent` that disagreed would raise only at the first
                # forward — after the ledger was written.
                _tdc.d_agent = int(cfg.core.decoder.d)
            else:
                _tdc.d_agent = 0
            self.tac_decoder_v6 = v6tac.TacticalBehaviourDecoder(_tdc)
            # The valid-behaviour set -> SELECTION, as a zero-init graft whose
            # five situation columns are structurally dead (PI 2026-08-03).
            self.tac_behaviour_gate_v6 = v6sel.BehaviourSelectionGate(
                int(cfg.core.anchors.n_anchors))
            # ⛔ PROVEN BY MUTATION AT BUILD TIME, not inspected. See
            # `refcv6_selection.assert_situation_columns_dead`: it drives the
            # refused columns and refuses if the output moves, then drives the
            # admissible ones and refuses if it does NOT.
            self.tac_gate_mutation_proof_v6 = \
                v6sel.assert_situation_columns_dead(self.tac_behaviour_gate_v6)
        if bool(getattr(cfg, "max_speed_onehot_v6", False)):
            if getattr(self, "max_speed_cond", None) is not None:
                raise ValueError(
                    "[refcv6] ⛔ BOTH max-speed channels are on: E16's "
                    "continuous 8-step `max_speed_input` and refcv6's 4-way "
                    "one-hot. Two ceilings in one condition make the arm "
                    "non-attributable — and they carry DIFFERENT provenance "
                    "stamps, so the run record could not say which one fed it. "
                    "Pick one.")
            self.max_speed_1h_v6 = v6ms.MaxSpeedOneHotEncoder()
        # ⛔⛔ THE ADMISSIBILITY RULING, CHECKED ON EVERY BUILD. PI 2026-08-03:
        # no situation classifier may feed a goal input. Called HERE, in
        # `__init__`, because `goal_provenance.audit_arm` measures the edge
        # interventionally only where someone runs it, while this runs on every
        # build. Both ship; this one cannot be skipped.
        v6tac.assert_situation_tokens_are_targets_only(
            self.provenance_roles(), where="RefCV3Model.provenance_roles")
        # E8 — tactical geometric goals, E4.1 layout (x, y, heading, speed)@tau.
        self.tac_goal_head = nn.Linear(cfg.d_tac, k * GOAL_DIMS)
        # ⭐ E14 — under `echo_base` this head predicts the RESIDUAL over the
        # kinematic extrapolation, so it is ZERO-INIT: the model starts exactly
        # AT `ha0_ext` (a known, MEASURED 0.4449 m @2 s) instead of at random,
        # and every parameter it learns is spent on what the ego state cannot
        # explain — which is the scene. ⚠️ This changes the head's init, so a
        # v3 checkpoint must NOT be resumed into an `echo_base` build; v4 is a
        # fresh run and `ckpt_compat` refuses the cross-load.
        if cfg.echo_base:
            nn.init.zeros_(self.tac_goal_head.weight)
            nn.init.zeros_(self.tac_goal_head.bias)
        # E7 — tactical latent into the decoder's target-latent FiLM port.
        self.tac_latent_proj = nn.Linear(cfg.d_tac, cfg.core.tactical_latent_dim)
        # E9 — selection by distance to the predicted goal. THE v6 scorer,
        # imported (one implementation; its docstring carries the winner's-curse
        # measurements and the admission curve). Deferred import: v6 is a heavy
        # module and refs/ must not pay it unless the cascade is built.
        from tanitad.models.v6 import GoalDistanceScorer
        self.scorer = GoalDistanceScorer(d_goal_embed=cfg.d_tac,
                                         n_candidates=cfg.core.anchors.n_anchors,
                                         tau_m=cfg.scorer_tau_m)
        # ⛔⛔ BATCH 3 (a), 2026-09-27: E9 ALWAYS hands the scorer the STRUCTURED goal
        # (`goal_point=g2` in `forward`), so its FREE decode `goal_point` (zero-init,
        # `v6.GoalDistanceScorer`) is bypassed BY CONSTRUCTION: it is returned only as
        # `goal_point_free` (the E-AG2 control) and read by no loss -- the launch gate's G-LIVE
        # MEASURED it at zero gradient on the refcv7 argv. Declared, not deleted
        # (`tanitad/models/_gradreach.py`): it stays built (strict checkpoint loads), leaves the
        # optimizer, and G-DVB holds the declaration against argv.
        # ⚠️ E-AG2's free-vs-structured comparison therefore compares against an UNFITTED (zero)
        # decode on this model; fitting it would need its own loss -- a design decision.
        from tanitad.models._gradreach import declare_grad_unreachable
        declare_grad_unreachable(
            self.scorer.goal_point,
            "E9 always passes goal_point=g2 (the structured goal); the free decode is returned "
            "only as out['goal_point_free'] and read by no training loss")
        self.goal_gate = nn.Parameter(torch.zeros(()))   # zero-init: bit-inert
        self._seam = sl.SeamState()                      # not a buffer (no ckpt key)
        # ⭐ refcv7 — built LAST, so an OFF build draws exactly the same RNG
        # stream for every existing parameter (bit-identity is a test, not a
        # hope: `test_refcv7_model.py`).
        self.refcv7_wta = None
        self.refcv7_scorer = None
        self.refcv7_sources: dict[str, int] = {}
        if bool(getattr(cfg, "refcv7", False)):
            if self.tac_decoder_v6 is None:
                raise ValueError(
                    "[refcv7] ⛔ refcv7 needs the refcv6 SCENE HOOK "
                    "(`tac_decoder_v6`): the agent slots, the BEV tokens and the "
                    "[nav, max-speed, v0, a0] condition exist only there. A "
                    "refcv7 without them would score trajectories against no "
                    "scene and no nav — the WP-6 wiring-gap refutation.")
            _tdc = cfg.tac_decoder_cfg
            src: dict[str, int] = {}
            if int(getattr(_tdc, "d_agent", 0) or 0) > 0:
                src["agents"] = int(_tdc.d_agent)
            if int(getattr(_tdc, "d_bev", 0) or 0) > 0:
                src["bev"] = int(_tdc.d_bev)
            # the image tokens are the stride-16 map; its width is READ from
            # timm's feature_info (`s16_dim` raises for a non-timm trunk)
            src["img"] = int(cfg.core.encoder.s16_dim)
            if int(cfg.refcv7_img_pool) < 1:
                raise ValueError("[refcv7] refcv7_img_pool must be >= 1")
            hc = cfg.refcv7_head_cfg
            hc.cond_dim = 10                      # v6tac.build_condition width
            hc.n_slots = len(V3_HORIZONS)
            slot_t = tuple(h * 0.1 for h in V3_HORIZONS)
            self.refcv7_sources = src
            self.refcv7_wta = r7h.WTAProposalDecoder(hc, src, slot_t)
            self.refcv7_scorer = r7h.DisentangledScorer(hc, src, slot_t)
        # ⭐ refcv8 WP-B -- built AFTER every refcv7 module (RNG order: an OFF build is byte-identical), BEFORE the
        # freeze declaration (which reads the finished module tree). Plain one-shot attributes, never state.
        self._r8_teacher = None
        self._r8_force = None
        self._r8_derange_feed = False      # DIAGNOSTIC (deliberate-regression arm): roll the planner feed by one row
        self.r8_enabled = False
        #: refcv8: the drivable-area critic (`--r8-critic-drivable`), built by enable_refcv8 iff asked
        self.r8_drv = None
        self.r8_n_params = 0
        _r8 = getattr(cfg, "refcv8", None)
        if _r8 is not None and _r8.enable:
            self.enable_refcv8(_r8)
        # ⭐ refcv9 R9-PF -- built AFTER refcv8, from a DEDICATED stream inside a forked RNG (the refcv8 lesson): an OFF
        # build, and every module the trainer builds after the model, are byte-identical to refcv8's.
        self.r9_prog = None
        _r9 = getattr(cfg, "refcv9", None)
        if _r9 is not None and _r9.enable:
            self.enable_refcv9(_r9)
        # R10-RL WP-A1: the gen / rank split of the decoder's last layer, driven by `cfg.core.decoder.r10_rl_split` alone (default False: nothing
        # is built). AFTER refcv8 (its `r8_mod` slot is copied too) and consuming no RNG (a deep copy), so every other parameter's init is unchanged.
        if bool(getattr(cfg.core.decoder, "r10_rl_split", False)):
            self.core.decoder.build_rl_split()
        # ⛔⛔ refcv7 RESTART FREEZE: LAST, after every module exists (BYPASS_DECLARATIONS).
        # Consumes no RNG, so every parameter's init is exactly what it was before.
        self._bypass_declared = declare_bypassed_by_flag(self)

    # --- provenance (the PI's admissibility ruling, as data + roles) --------
    def provenance_roles(self) -> dict:
        """Role map for ``tanitad.eval.goal_provenance.audit_arm``. GOAL nodes:
        g_str, g_tac, goal_point. SITUATION_OUTPUT nodes: NONE IN GRAPH — and
        the audit MEASURES that (positive control on frames, pinned negative
        edge) rather than trusting this declaration.

        ⭐⭐ v4 MOVES THE PINNED NEGATIVE EDGE, AND THE AUDIT GETS STRONGER.
        Under v3 the refused edge was ``v0 -> goal``. E11' admits it, so an
        audit that only ever refused ``v0`` would be left with no teeth at
        exactly the moment new ego plumbing arrives. The replacement is the
        edge the PI's constraint actually names — *"and not the future one"*:

            ⛔ future_poses / future_actions -> ANY goal node : REFUSED

        ⚠️ Why that is the right one, mechanically. The obvious wrong
        implementation of this feature is ``a0 = (future[:, 0, 3] - v0) / dt``.
        It would look identical in a config diff, satisfy every *"does the goal
        use acceleration?"* check, produce a BETTER-looking result — and be a
        future read. Under v3 nothing probed that edge because no ego plumbing
        existed. v4 adds the plumbing, so v4 adds the probe.
        """
        v4 = bool(self.cfg.ego_state_inject)
        v6 = bool(getattr(self, "tac_decoder_v6", None) is not None)
        refused = ["lan -> inference (E12; label-only)",
                   "situation classifier output -> any goal node "
                   "(PI 2026-08-03, UNCHANGED)"]
        refused.append(
            "future_poses/future_actions -> any goal node (E11'; the PI's "
            "'not the future one', pinned interventionally)" if v4
            else "v0 -> any goal node (E11)")
        if v6:
            # ⛔⛔ refcv6 EXTENDS THE RULING TO SELECTION, because refcv6 is the
            # first arm in which the tactical BEHAVIOUR SET reaches the ranked
            # score at all. `tac_SIT`, the four traffic-light tokens and YIELD
            # are situation OUTPUTS: they may be auxiliary TARGETS of the
            # behaviour head (they are supervised, and reported per class) and
            # they may NEVER be inputs to a goal node or to selection.
            # ⭐ THE REFUSAL IS STRUCTURAL, NOT DECLARATIVE: the five columns of
            # `BehaviourSelectionGate` are zeroed on EVERY forward and the
            # deadness is proven by MUTATION at build time
            # (`tac_gate_mutation_proof_v6` carries the two measured deltas).
            refused.append(
                "tac_SIT / TRAFFIC_LIGHT_* / YIELD -> selection (PI "
                "2026-08-03, extended to the refcv6 behaviour gate; the "
                "columns are structurally dead and proven so by mutation)")
        roles = {
            "goal": ["g_str", "g_tac", "goal_point_tac"],
            # ⭐ The situation tokens are declared HERE, as TARGETS. This key is
            # what makes the distinction auditable: a token listed here and
            # absent from the two input lists is supervised and inadmissible as
            # an input, which is exactly the PI's ruling.
            "situation_output": (sorted(v6tac.SITUATION_OUTPUT_TOKENS)
                                 if v6 else []),
            "situation_output_role": ("auxiliary TARGETS of the refcv6 "
                                      "behaviour head; never inputs"
                                      if v6 else "none in graph"),
            "inference_inputs_of_goals": (
                ["frames (via pooled_seq/ctx)",
                 "ego_state @ t0 = (v0, a_long, yaw_rate, curvature, keep) "
                 "— MEASURED at the last OBSERVED frame (E11')"]
                if v4 else ["frames (via pooled_seq/ctx only)"]),
            # ⛔ refcv6 ADDS THIS KEY, and `assert_situation_tokens_are_targets_
            # _only` REFUSES a declaration that omits it. Selection now has
            # declared inputs, so the ruling applies to them; a missing key is
            # refused rather than assumed empty, because a guard that passes on
            # an absent declaration is a guard proven by inspection.
            # ⛔⛔ FIX-4 (D-REFCV6-CONFIG-BUILD, 2026-09-26): READ OFF THE BUILT DECODER. This
            # list used to be a STATIC literal emitted whenever v6 was on, so refcv6-r101-s0's
            # config.json declared five selection inputs while its decoder had built two of
            # them (MEASURED on ckpt_30000: 0 `tac8_*` and 0 `navc_*` keys, and
            # `speed_ceiling_filter` False). Each refcv6 mechanism is now listed ONLY when the
            # decoder holds it, and every one that is off is NAMED under
            # `selection_inputs_not_built` -- an omission a reader can see, never a silence.
            "selection_inputs": (
                [s for s, on in refcv6_selection_mechanisms(self) if on] if v6 else [
                    "anchor confidence (the decoder's own)",
                    "the D-SEL grafts this build has on (route/goal/gp/cons)",
                ]),
            "selection_inputs_not_built": (
                [s for s, on in refcv6_selection_mechanisms(self) if not on]
                if v6 else []),
            # the same facts, machine-readable by KEY (G-DVB compares argv against these)
            "selection_mechanisms_built": (refcv6_selection_built(self) if v6 else None),
            "required_live_edges": (
                ["ego_state -> {z_tac, g_str, g_tac}", "frames -> every goal"]
                if v4 else ["frames -> every goal"]),
            "refused_edges": refused,
            "shared_trunk": "encoder (common ancestor, declared; zero-init "
                            "gates carry attributability)",
            "_reads": ("`required_live_edges` is not decoration: an arm where "
                       "the SCENE edge does not fire is ECHOING, and an arm "
                       "where the EGO edge does not fire is v3 wearing a v4 "
                       "config. Both are failures and both are measured."),
        }
        # ⭐ refcv10 S3 E-1 (SPEC_REFCV10_S3 sec. 2.5): the L8 nodes, ONLY when an L8 mechanism is attached (an OFF build's
        # declaration -- and config.json -- is the tip's). The goal node `r10_tgp_mu` joins the goal list; the situation NODES
        # (the 5 logits and their query states) are declared for `goal_provenance.audit_arm`, which MEASURES the edge.
        r10 = self.r10_provenance()
        if r10 is not None:
            if r10["tgp"] is not None:
                roles["goal"] = roles["goal"] + ["r10_tgp_mu"]
                roles["inference_inputs_of_goals"] = roles["inference_inputs_of_goals"] + [
                    "r10_tgp_mu <- " + ", ".join(r10["tgp"]["inputs"])]
                roles["selection_inputs"] = roles["selection_inputs"] + [
                    "tactical goal point distance at t_g (refcv10 L8-A; DETACHED prediction, zero-init gamma_goal)"]
                roles["required_live_edges"] = roles["required_live_edges"] + ["agent + BEV tokens -> r10_tgp_mu"]
            roles["r10"] = r10
        return roles

    # --- the in-forward hierarchy supplier ----------------------------------
    def _hook(self, cache: dict, nav_cmd: Tensor | None = None,
              ego_state: Tensor | None = None,
              nav_args: Tensor | None = None,
              v_max_ms: Tensor | None = None,
              v_max_valid: Tensor | None = None):
        cfg = self.cfg
        # ⭐⭐ STRATEGIC BYPASS (`--no-strategic`, PI 2026-09-06). Read from
        # the CORE config so there is exactly ONE source of truth for the flag
        # across `refc.py` and this file -- a second copy is how two halves of
        # one switch drift apart. `getattr` so an older pickled config without
        # the field still builds (it reads False = today's behaviour).
        bypass = bool(getattr(cfg.core, "no_strategic", False))
        # ⭐ refcv10 S3 L8-C (SPEC_REFCV10_S3 sec. 2.3): `--no-strategic` made ONE flag do four things. `bypass_split` is the ONE
        # definition of the split: `bypass_ctx` (= `no_strategic`) keeps E15 cut here and ctx_dec / the route prior cut in refc.py;
        # `bypass_tac` (= `no_strategic and not --r10-strategic-tac`) gates the E4 FiLM g_str -> z_tac. Flag absent: both equal
        # `bypass`, so this hook is the tip's bit for bit.
        bypass_ctx, bypass_tac = _r10str.bypass_split(bypass, bool(getattr(self, _r10str.FLAG_ATTR, False)))

        def hook(pooled_seq: Tensor, ctx: Tensor) -> dict:
            b = pooled_seq.shape[0]
            z_tac_raw = self.phi_tac(pooled_seq)                  # [B, d_tac]
            # ⭐ E13 — NAV REACHES THE TACTICAL AND STRATEGIC LAYERS
            # (PI 2026-09-02, BINDING: "No training without feeding nav command
            # to all layers"). Before this, `nav_cmd` went to `self.core` and
            # NOWHERE else: PhiTac and StrategicCtx never saw the route.
            # ⛔ WHAT THIS DOES **NOT** RELAX: E11 still refuses `v0` into every
            # goal node — nav is a ROUTE COMMAND, not ego state, and the
            # admissibility ruling permits a goal/route input while forbidding
            # the situation classifier's output. The intervention audit that
            # pins the v0 edge is unchanged and still runs in the preflight.
            # ⚠️ EVAL OBLIGATION, inseparable from this edge: nav is CONSTANT
            # (`follow`) on ~75-79 % of windows and is `nav_cmd=None -> index 0`
            # at eval — the C6 confound. Any nav-conditioned result carries a
            # NAV-SHUFFLE control, or it is not evidence.
            nav_t = nav_s = None
            if self.nav_inj is not None and nav_cmd is not None:
                e = self.nav_inj(nav_cmd.reshape(-1).long())      # [B, d_nav]
                # ⭐ E13b -- RANGE AND TIME, ADDED TO THE TOKEN'S OWN CODE.
                # `NavConditioner.encode` is `embed(id) + arg_proj(args)`; this
                # is that line with a third, VALIDITY slot. The token still
                # says WHICH way; the args say HOW FAR and HOW SOON, which is
                # the half the published goal-conditioning wins are about.
                if self.nav_arg_proj is not None and nav_args is not None:
                    a = nav_args.to(e.dtype).reshape(e.shape[0], -1)
                    if a.shape[-1] != NAV_ARG_DIMS:
                        raise ValueError(
                            f"nav_args must be [B, {NAV_ARG_DIMS}] = "
                            f"(distance_norm, time_norm, args_valid), got "
                            f"{tuple(nav_args.shape)}. The validity slot is "
                            f"NOT optional: NAV_FOLLOW_ROAD carries empty "
                            f"args and a silent 0.0 says 'the turn is here, "
                            f"now'.")
                    # ⛔ THE BIT GATES THE VALUES, IN THE MODEL, NOT ONLY
                    # IN THE LOADER. X15's rule: the consumer re-applies the
                    # flag so a caller that forgot to zero an invalid row
                    # cannot leak a phantom range. The bit itself always
                    # passes, so "no range known" stays a distinct, learnable
                    # input rather than collapsing onto "0 m away".
                    a = torch.cat([a[:, :NAV_ARG_DIMS - 1]
                                   * a[:, NAV_ARG_DIMS - 1:],
                                   a[:, NAV_ARG_DIMS - 1:]], dim=-1)
                    e = e + self.nav_arg_proj(a)
                nav_t, nav_s = self.nav_to_tac(e), self.nav_to_str(e)
                z_tac_raw = z_tac_raw + nav_t                     # -> tactical
                ctx = ctx + nav_s                                 # -> strategic
            # ⭐⭐ E11' — THE MEASURED EGO STATE REACHES THE GOAL PATH (v4).
            # Additive and ZERO-INIT, exactly like E13 above, so a v4 build is
            # bit-identical to v3 at step 0. `ego_state` is [B, 5] =
            # (v0, a_long, yaw_rate, curvature, keep), every channel read at
            # the LAST OBSERVED frame by `ego_state_at_t0`.
            ego_e = None
            if self.ego_inj is not None and ego_state is not None:
                es = ego_state.to(pooled_seq.dtype)
                keep_b = es[:, 4:5]
                # Scale to ~unit, then RE-APPLY `keep`: a withheld block must
                # be exactly zeros next to a keep bit of 0, never a scaled
                # leftover. The X15 rule is that "withheld" and "genuinely
                # zero" differ in the FLAG, and that only works if the values
                # really are zero when the flag is.
                es = torch.cat([
                    es[:, 0:1] / EGO_SCALE_V, es[:, 1:2] / EGO_SCALE_A,
                    es[:, 2:3] / EGO_SCALE_R, es[:, 3:4] / EGO_SCALE_K,
                ], dim=-1) * keep_b
                ego_e = self.ego_inj(torch.cat([es, keep_b], dim=-1))
                z_tac_raw = z_tac_raw + self.ego_to_tac(ego_e)    # -> tactical
                ctx = ctx + self.ego_to_str(ego_e)                # -> strategic
            # ⭐⭐ E16 — THE MAX-SPEED CEILING REACHES THE SAME TWO NODES.
            # It enters EXACTLY where `v0` and the nav command already enter and
            # nowhere else; nothing downstream is reshaped.
            # ⚠️ MEASURED on the linear readout: a SHUFFLED ceiling collapses
            # EXACTLY onto ego-only on every longitudinal target (delta +0.0002,
            # NOT separated), so the shuffle control has teeth — which is why
            # it is an obligation on every result this edge produces.
            ms_injected = False
            if getattr(self, "max_speed_cond", None) is not None \
                    and v_max_ms is not None:
                ms_tac, ms_str = self.max_speed_cond(v_max_ms, v_max_valid)
                z_tac_raw = z_tac_raw + ms_tac                    # -> tactical
                ctx = ctx + ms_str                                # -> strategic
                ms_injected = True
            # ⭐⭐ E15 — the predicted metric goal point, read off the STRATEGIC
            # context BEFORE its own conditioning is added (a feed-forward residual, not
            # a cycle) and fed back as a CONTINUOUS, per-window, metric signal.
            # ⚠️ At train time the LABEL supervises `g_point`; at inference nothing else
            # is read — the ego's future path never enters the forward.
            g_point = None
            # S-BYPASS-4: the E15 metric goal point is read OFF `ctx`, so it
            # is a STRATEGIC readout and a "goal constraint" in exactly the
            # sense the PI's directive names. Bypassed with the rest of the
            # layer. (Inert on refcv4b, whose argv carries no goal-point flag.)
            if self.gp_cond is not None and not bypass_ctx:      # refcv10 L8-C: E15 stays with the CTX side of the split
                g_point = self.gp_head(ctx)                       # [B, 2] normalised
                feats = torch.cat(
                    [g_point.clamp(-cfg.goal_point_cfg.xy_clip,
                                   cfg.goal_point_cfg.xy_clip),
                     torch.ones_like(g_point[:, :1])], dim=-1)    # [B, 3], valid = 1
                gp_t, gp_s = self.gp_cond(feats)
                z_tac_raw = z_tac_raw + gp_t                      # -> tactical
                ctx = ctx + gp_s                                  # -> strategic
            g = self.str_goal_head(ctx)                           # [B, 3]
            bearing = g[:, :2] / torch.linalg.vector_norm(
                g[:, :2], dim=-1, keepdim=True).clamp_min(1e-6)
            g_str = torch.cat([bearing, torch.tanh(g[:, 2:3])], dim=-1)
            # E4: strategic goal conditions tactical.
            # ⭐ CAVEAT-A LEVER (PI 2026-09-02). The `.detach()` here and on E7
            # is the v6 `_cut()` discipline: it buys clean ATTRIBUTION (each
            # level trains only by its own supervision) at the cost of the
            # hierarchy never being OPTIMISED as one — the strategic goal head
            # is trained by its hindsight label, never by whether its goal
            # helped the trajectory. `uplink_grad=True` opens that path; it is
            # design item D-4, a pre-registered lever, not a new invention.
            # ⛔ E9's goal detach is NOT covered by this flag and stays hard —
            # it is a different mechanism (the winner's-curse firewall: letting
            # selection train the goal toward the fan is the failure SEL-1 was
            # refused for). Two detaches, two reasons, one flag.
            # ⭐⭐ S-BYPASS-2 -- THE TACTICAL SEAM. This FiLM is the ONLY
            # in-graph consumer of `g_str` (every other reference is the cache,
            # the aux loss or the intervention audit), so skipping it is what
            # makes "the strategic layer sets no goal constraint for tactical"
            # TRUE rather than merely intended.
            # ⛔ `g_str` is still COMPUTED and still cached: the strategic
            # head's opinion stays visible in the record -- which is the whole
            # reason to prefer a bypass over a deletion, since the route head's
            # kappa 0.4852 is exactly the quantity this arm is testing.
            # ⚠ The `else` branch below is the pre-flag code VERBATIM, so with
            # the flag OFF this block is byte-identical to today.
            # ⭐ refcv10 L8-C: `--r10-strategic-tac` re-opens THIS edge only (bypass_tac False) while bypass_ctx stays True.
            if bypass_tac:
                z_tac = z_tac_raw
            else:
                g_down = g_str if cfg.uplink_grad else g_str.detach()
                gcond = self.gstr_embed(g_down)
                gamma, beta = self.gstr_film(gcond).chunk(2, dim=-1)
                z_tac = z_tac_raw * (1.0 + gamma) + beta          # zero-init
            lat = self.lat_head_tac(z_tac)
            lon = self.lon_head_tac(z_tac)
            # ⛔⛔ DEFECT A — RESOLVED 2026-09-04 (option (a), pre-registered).
            # `derive_man5_logprobs` is DEFINED on [B, 3] x [B, 3] and indexes
            # the LAT_/LON_ constants POSITIONALLY. Fed the 8-wide v7 heads it
            # did not raise: it silently read the WRONG classes — `turn_left`
            # <- LANE_CHANGE_L, `turn_right` <- LANE_CHANGE_R, `accelerate` <-
            # YIELD_MERGE, `brake_stop` <- FOLLOW, and 10 of the 16 classes were
            # never read at all — and still returned a valid-looking
            # distribution, which then reweighted `refc.py:1405`, the LIVE H19
            # anchor prior. It ran that way for all of refcv3 and for refcv4's
            # first 6,400 steps.
            #
            # ⇒ The push-forward is now called ONLY on the kin3 vocabulary its
            # positional contract is defined on. Under a v7 vocabulary the hook
            # supplies NO `maneuver_logits`, so `refc.py` falls back to the
            # CORE's own 3-wide kin3-derived 5-way (`refc.py:2115-2117`, heads
            # sized `N_LAT_MAN`/`N_LON_MAN` = 3) — the documented intent, and no
            # invented 8->5 mapping is shipped.
            #
            # ⚠️ STATED HONESTLY, because it is a real reduction: under a v7
            # vocabulary the TACTICAL BRAIN no longer drives the anchor prior.
            # H19 stays live but is fed by the core's aux head, so the tactical
            # level reaches the decoder through E7 (`target_latent`) and E9
            # (goal selection) only. That is the price of removing a scrambled
            # input rather than adding an unvalidated mapping.
            man5 = (tac.derive_man5_logprobs(lat, lon)
                    if self.tac_vocab_version == "kin3" else None)
            # ⭐⭐ THE STAMP, ON THE FORWARD PATH ITSELF (2026-09-06). The guard
            # above is silent by construction, so until now NOTHING in a run's
            # artifacts recorded which side of it that run took — a v7.0 arm and
            # a kin3 arm were indistinguishable on this axis. A bool, in the
            # SAME cache and the same style as `ego_injected`/`nav_injected`
            # three statements below, so it reaches `out` through the existing
            # `out.update(cache)` and no consumer meets a new value type.
            # ⛔ IT MUST BE EMITTED HERE, NOT IN `preflight`. MEASURED the same
            # night on the sibling D-ROLL-1 defect: `refc_v3_train.main` runs
            # `preflight` ONLY under `--preflight` and otherwise calls `train()`
            # directly, so a stamp wired into preflight alone covers one launch
            # path of two. `h19_prior_stamp()` is the record-level companion;
            # this is the one that cannot be bypassed by an entry point.
            # ⚠️ `False` here does NOT mean the H19 prior is off — `refc.py`
            # falls back to the CORE's own 5-way, so the prior stays live and
            # only the TACTICAL feed is cut. See `h19_prior_stamp`.
            cache["h19_tactical_feed"] = man5 is not None
            g_delta = self.tac_goal_head(z_tac).reshape(
                b, cfg.n_goal_taus, GOAL_DIMS)
            # ⭐⭐ E14 — ECHO-QUOTIENTED GOAL SUPERVISION. The head predicts the
            # RESIDUAL over the kinematic self-extrapolation, so the trivial
            # solution is FREE and gradient descent has no incentive to re-derive
            # it. `echo_base` is multiplied by `keep`, which makes the withheld
            # regime (keep=0) an absolute-prediction regime — i.e. refcv4 trains
            # its OWN vision-only arm, and the eval reads it at keep=0 with no
            # second run and no second config.
            #
            # ⚠️ STATED HONESTLY: this does NOT make echoing impossible. A lazy
            # model outputs delta ~ 0 and scores exactly ha0_ext. What E14 buys
            # is that this outcome is VISIBLE FROM STEP 1 and attributable —
            # `g_tac_delta_absmean / echo_base_absmean` is the readout. The
            # thing that CATCHES echoing is the gate (`tanitad.eval.echo_gate`);
            # E14 is what makes its verdict interpretable. Both ship.
            echo_base = None
            if cfg.echo_base and ego_state is not None:
                es_raw = ego_state.to(z_tac.dtype)
                echo_base = kinematic_goal_extrapolation(
                    es_raw[:, 0], es_raw[:, 1], es_raw[:, 3],
                    cfg.goal_tau_seconds) * es_raw[:, 4].reshape(-1, 1, 1)
                g_tac = echo_base + g_delta
            else:
                g_tac = g_delta
            # ⭐ D-TACGOAL-1: the 22-token goal-SET logits ride the same
            # `z_tac` the two action heads read, so a goal and the action
            # that serves it are predicted from ONE tactical latent.
            if self.tac_goal_tok_head is not None:
                cache["tac_goal_logits"] = self.tac_goal_tok_head(z_tac)
            cache.update(z_tac=z_tac, g_str=g_str, g_str_raw=g,
                         lat_logits_tac=lat, lon_logits_tac=lon,
                         g_tac=g_tac, g_tac_delta=g_delta,
                         ego_injected=bool(ego_e is not None),
                         nav_injected=bool(nav_t is not None),
                         max_speed_injected=bool(ms_injected),
                         goal_point=g_point,
                         goal_point_injected=bool(g_point is not None))
            if echo_base is not None:
                cache.update(
                    echo_base=echo_base,
                    echo_base_absmean=echo_base.detach().abs().mean(),
                    g_tac_delta_absmean=g_delta.detach().abs().mean())
            # E6 live (the H19 seam is live-from-step-0 by design); E7 detached
            # unless the Caveat-A lever is open.
            z_up = z_tac if cfg.uplink_grad else z_tac.detach()
            hook_out = {"target_latent": self.tac_latent_proj(z_up)}
            if getattr(self, _r10h.FEED_ATTR, None) == _r10h.CONST:
                # ⭐ refcv10 L8-D F4 (R10-F): the E7 FiLM input becomes `tac_latent_proj(0)` -- the projection's bias, a learned
                # but scene-independent constant (MM Q-B). The live latent is still computed (its shape), never consumed.
                hook_out["target_latent"] = _r10h.feed_target_latent(
                    hook_out["target_latent"], _r10h.CONST, self.tac_latent_proj(torch.zeros_like(z_up)))
            if g_point is not None:
                # ⛔ Emitted, not yet CONSUMED: the param-free geometric ranking term
                # (`goal_point.anchor_goal_prior_at_time`) needs one gated `r_terms`
                # entry in `refc.py`'s ranked-score block, which is a different owner's
                # file. Shipping the value here means that patch is one line and needs
                # no second forward. Named as an integration item in PREREG.md §8.
                hook_out["goal_point"] = g_point
            if man5 is not None:
                hook_out["maneuver_logits"] = man5
            # ⭐ H-EGO-LIT-4: the model's OWN 2 s speed, DETACHED, for the
            # decoder's `pred` withheld-bank mode (`refc.py`). On a withheld
            # row `g_tac` is a function of the image, nav and constants only:
            # the ego block is multiplied by keep = 0 before `ego_inj` (above)
            # and `tactical_speed_input` is False, so the measured v0 cannot
            # reach the bank through it. Emitted on EVERY forward and stored
            # in the output; the decoder ignores it unless its mode is "pred".
            bank_speed_pred = g_tac[:, self._tau_slot_2s(), 3].detach()
            cache["bank_speed_pred"] = bank_speed_pred
            hook_out["bank_speed_pred"] = bank_speed_pred
            return hook_out

        return hook

    # ------------------------------------------------------------------
    # refcv6 §4/§5 — the SCENE hook
    # ------------------------------------------------------------------
    def _scene_hook(self, cache: dict, nav_cmd: Tensor | None = None,
                    ego_state: Tensor | None = None,
                    v_max_ms: Tensor | None = None,
                    v_max_valid: Tensor | None = None,
                    r8_nav: Tensor | None = None,
                    r8_rc: Tensor | None = None,
                    r10_ego: Tensor | None = None):
        """A SECOND in-forward supplier, for the layer that needs the SCENE.

        ``r10_ego`` [B, 4] (refcv10 L8-A): the TGP's measured ego motion, read by ``forward`` off the OBSERVED pose
        window before the core pops it (MM Q-W2-4). None unless the goal point is built.

        ⛔⛔ WHY A SECOND HOOK AND NOT THE EXISTING ONE. ``hierarchy_hook`` is
        called at ``refc.py``'s pooled/ctx stage — MEASURED by reading the file:
        it fires at ``refc.py:3170``, and ``agent_slots`` are not decoded until
        ``refc.py:3365``, ~200 lines later. The behaviour decoder's keys and
        values ARE those slots (plus the BEV tokens), so calling it from the
        existing hook would hand it a scene that does not exist yet. The hook
        below is called AFTER the slots are built and BEFORE the operative
        decoder, which is the only point in the forward where both are true.
        ⚠️ That ordering fact is the whole content of the ``refc.py`` patch;
        everything else it does is passing three tensors through.

        Called as ``scene_hook(agent_tokens, agent_pad, bev_tokens, bev_pad)``
        and returns a dict of DETACHED planner feeds:

          ``lat_prior`` / ``lon_prior``  ``[B, 8]`` log-probabilities — the
              anchor prior, replacing the image-only ``lat3``/``lon3``.
          ``behaviour_term`` ``[B, N]`` additive log-space selection term.
          ``v_limit_ms`` ``[B]`` the fed ceiling, for the argmax filter.

        Returns ``None`` (and the patch skips every seam) when the decoder is
        not built, so an arm without ``--tac-decoder-v6`` is bit-identical.
        """
        if self.tac_decoder_v6 is None:
            return None
        cfg = self.cfg

        def scene_hook(agent_tokens: Tensor | None = None,
                       agent_pad: Tensor | None = None,
                       bev_tokens: Tensor | None = None,
                       bev_pad: Tensor | None = None) -> dict:
            # -- the condition: [nav(4), max_speed(4), v0, a0] --------------
            ref = (agent_tokens if agent_tokens is not None else bev_tokens)
            if ref is None:
                raise ValueError(
                    "[refcv6] ⛔ the scene hook was called with neither agent "
                    "tokens nor BEV tokens. Behaviours are learned FROM THE "
                    "SCENE (PI 2026-09-16); a call with no scene would emit "
                    "the unconditional prior and read as 'the tactical layer "
                    "learned nothing'.")
            b, dev = ref.shape[0], ref.device
            nav_1h = torch.zeros(b, v6tac.N_NAV_COMMANDS, device=dev,
                                 dtype=ref.dtype)
            if nav_cmd is not None:
                # ⛔ nav_cmd=None is the nav-ZERO intervention and must stay an
                # ALL-ZERO row, not one_hot(0)='follow'. The core collapses to
                # `follow` (refc.py:2021-2024) and that collapse is why the
                # zero arm is only a LOWER BOUND on nav dependence there. Here
                # the honest null is available, so it is used — and T-ZERO is
                # read on THIS channel.
                nav_1h = F.one_hot(nav_cmd.reshape(-1).long(),
                                   v6tac.N_NAV_COMMANDS).to(ref.dtype)
            if self.max_speed_1h_v6 is not None and v_max_ms is not None:
                vmax_1h, over = self.max_speed_1h_v6(
                    v_max_ms.reshape(-1).to(ref.dtype), v_max_valid)
                cache["vmax_over_ceiling_frac"] = float(
                    over.to(torch.float32).mean())
                v_lim = v6ms.limit_ms_of_bin(vmax_1h.argmax(dim=-1)).to(dev)
                # An all-zero (unknown) row has no ceiling: the argmax filter
                # must be INERT there, so the limit is +inf rather than 30 km/h.
                v_lim = torch.where(vmax_1h.sum(dim=-1) > 0.5, v_lim,
                                    torch.full_like(v_lim, float("inf")))
                if str(getattr(self.cfg.refcv8, "speed_input", "") or ""):      # also a speed-only arm (V0)
                    # ⭐ refcv8 X3: with the PAST-ONLY proxy the ceiling is never BELOW the fed value. N2 = 130 km/h
                    # (the ego went above 120 in the last 20 s; 1.98 % of train rows) bins to the 4-way top step,
                    # and the inherited rule would cap the plan at 120 km/h -- below a speed the ego just drove.
                    # Every other fed value snaps UP, so the bin limit already is >= the value there (unchanged).
                    v_lim = torch.where(over.reshape(-1) & (vmax_1h.sum(dim=-1) > 0.5),
                                        v_max_ms.reshape(-1).to(device=dev, dtype=v_lim.dtype), v_lim)
                    if bool(getattr(self.cfg.refcv8, "speed_enc8", False)):
                        # refcv8 (B): with the 8-step encoding the ceiling IS the fed N2 value (70 km/h stays 70,
                        # not the 4-way 100); an unknown row keeps no ceiling
                        v_lim = torch.where(vmax_1h.sum(dim=-1) > 0.5,
                                            v_max_ms.reshape(-1).to(device=dev, dtype=v_lim.dtype),
                                            torch.full_like(v_lim, float("inf")))
            else:
                vmax_1h = torch.zeros(b, v6ms.N_SPEED_MAX_BINS_V6, device=dev,
                                      dtype=ref.dtype)
                v_lim = torch.full((b,), float("inf"), device=dev,
                                   dtype=torch.float32)
            if bool(getattr(self.cfg, "plan_vmax_clamp", False)):
                cache["plan_v_lim_ms"] = v_lim.detach()          # the E9 block clamps the EMITTED plan to it
            if ego_state is not None:
                es = ego_state.to(ref.dtype)
                keep = es[:, 4:5]
                v0c, a0c = es[:, 0:1] * keep, es[:, 1:2] * keep
            else:
                v0c = torch.zeros(b, 1, device=dev, dtype=ref.dtype)
                a0c = torch.zeros(b, 1, device=dev, dtype=ref.dtype)
            cond = v6tac.build_condition(nav_1h, vmax_1h, v0c, a0c,
                                         v_scale=EGO_SCALE_V,
                                         a_scale=EGO_SCALE_A)
            if self.refcv7_wta is not None:
                # ⭐ refcv7 reads the SAME scene and the SAME condition the
                # behaviour decoder reads — one definition, no second spelling.
                cache.update(r7_cond=cond, r7_agent_tokens=agent_tokens,
                             r7_agent_pad=agent_pad, r7_bev_tokens=bev_tokens,
                             r7_bev_pad=bev_pad, r7_v_lim=v_lim)
            _ce = None
            if self.r8_enabled:
                # ⭐ refcv8 R8-2/R8-3: nav args + route checkpoint into the tactical condition. Missing = an
                # explicitly INVALID row (zeros, valid 0), never a fabricated value.
                def _gated(x, k):
                    if x is None:
                        return torch.zeros(b, k, device=dev, dtype=torch.float32)
                    x = x.to(torch.float32).reshape(b, k)
                    return torch.cat([x[:, :k - 1] * x[:, k - 1:], x[:, k - 1:]], -1)
                _ce = torch.cat([_gated(r8_nav, R8_NAV_DIMS), _gated(r8_rc, R8_RC_DIMS)], -1)
            _cs8 = None
            if self.r8_enabled and bool(getattr(cfg.refcv8, "speed_enc8", False)):
                # refcv8 (B): the 8-step N2 encoding of the SAME (treated) fed value the 4-way channel reads;
                # no value reached the model -> the unknown row
                _cs8 = (r8c.speed_enc8(v_max_ms.reshape(-1).to(dev), v_max_valid) if v_max_ms is not None
                        else torch.zeros(b, r8c.SPEED_ENC8_DIMS, device=dev))
                cache["r8_speed_enc8"] = _cs8
            out = self.tac_decoder_v6(cond, agent_tokens=agent_tokens,
                                      agent_pad=agent_pad,
                                      bev_tokens=bev_tokens, bev_pad=bev_pad,
                                      **({} if _ce is None else {"cond_extra": _ce}),
                                      **({} if _cs8 is None else {"cond_speed8": _cs8}))
            # ⛔ THE RAW LOGITS GO IN THE CACHE, ATTACHED, because that is what
            # the LOSS reads. Only the PLANNER feeds below are detached.
            cache.update(tacv6_goal_logits=out["goal_logits"],
                         tacv6_goal_conf=out["goal_conf"],
                         tacv6_lat_logits=out["lat_logits"],
                         tacv6_lon_logits=out["lon_logits"],
                         tacv6_n_scene=out["n_scene"],
                         tacv6_injected=True)
            r8_feed = None
            tch = None                                  # refcv10 L8-B: the r8 teacher this forward consumed (its GT hyp)
            if self.r8_enabled:
                # the constraint heads' raw outputs, ATTACHED, for the constraint loss (the trainer)
                cache.update(r8_cons_lat=out["cons_lat"], r8_cons_lon=out["cons_lon"])
                if "v9_lat_c" in out:                       # refcv8 Q2: the v9 constraint heads, ATTACHED, for the loss
                    cache.update(r8_v9_lat_c=out["v9_lat_c"], r8_v9_lon_c=out["v9_lon_c"],
                                 r8_v9_speed=out["v9_speed"])
                out, r8_force = self._r8_apply_force(out, b, dev)
                lp_l, lp_o = r8c.hypothesis_posteriors(out["lat_logits"], out["lon_logits"])
                r8_feed = {"logp_lat3": lp_l, "logp_lon6": lp_o,
                           "cons_lat8": out["cons_lat"].detach().to(torch.float32),
                           "cons_lon8": out["cons_lon"].detach().to(torch.float32),
                           "rc": (None if r8_rc is None else _ce[:, R8_NAV_DIMS:])}
                if self._r8_derange_feed and b > 1:
                    # ⛔ DIAGNOSTIC ONLY: the planner sees ANOTHER window's tactical output (the T1d regression arm);
                    # the tactical LOSS (cache above) still trains on this window's own outputs.
                    for _k in ("logp_lat3", "logp_lon6", "cons_lat8", "cons_lon8"):
                        r8_feed[_k] = torch.roll(r8_feed[_k], 1, 0)
                tch = r8_force if r8_force is not None else self._r8_teacher
                self._r8_teacher = None
                if tch is not None and self._r8_derange_feed and b > 1 and r8_force is None:
                    tch = {k: (torch.roll(v, 1, 0) if torch.is_tensor(v) else v) for k, v in tch.items()}
                if tch is not None:
                    r8_feed.update(force_hyp=tch["hyp"], force_cons=tch["cons"], force_tf=tch["tf"],
                                   force_min=int(tch.get("min", 4)))
                    if tch.get("pool") is not None:                 # refcv9 --r9-alloc-force-schedule only
                        r8_feed["force_pool"] = tch["pool"]
                cache.update(r8_logp_lat3=lp_l, r8_logp_lon6=lp_o)
            feeds = v6tac.planner_feeds(
                out, valid_threshold=cfg.tac_decoder_valid_threshold)
            cache["tacv6_valid_frac"] = float(
                feeds["valid_mask"].to(torch.float32).mean())
            # ⭐ refcv10 S3 / L8 (SPEC_REFCV10_S3 sec. 2.1, 2.2, 2.4): F1/F2/F3/F3t (const), F7 (man-TF), F6 (the goal point).
            # Every L8 switch OFF: the very same objects come back, so the tip's planner feeds are unchanged bit for bit.
            lat_p, lon_p, v_beh, r8_feed = self._r10_scene_feeds(
                cache, feeds, r8_feed, tch, nav_1h, r10_ego,
                agent_tokens, agent_pad, bev_tokens, bev_pad)
            return {
                "lat_prior": lat_p,
                "lon_prior": lon_p,
                "behaviour_term": self.tac_behaviour_gate_v6(v_beh),
                "v_limit_ms": v_lim,
                **({} if r8_feed is None else {"r8": r8_feed}),
            }

        return scene_hook

    # ------------------------------------------------------------------
    # refcv8 WP-B: one-shot teacher / force channels (the `set_ego_window` pattern)
    # ------------------------------------------------------------------
    def enable_refcv8(self, r8cfg) -> int:
        """Build the refcv8 seams on THIS model -- at construction (`cfg.refcv8.enable`) or POST HOC on a model
        already loaded from a refcv7 checkpoint (the warm start: every new tensor is zero-init or gated, so the
        loaded model's forward is unchanged). Returns the new-parameter count. The new modules are created on
        the CPU; the caller moves the model."""
        if self.r8_enabled:
            raise ValueError("[refcv8] seams already built")
        if self.tac_decoder_v6 is None:
            raise ValueError("[refcv8] the tactical conditioning reads the refcv6 behaviour decoder "
                             "(`tac_decoder_v6`); this build has none")
        if self.refcv7_wta is not None:
            raise ValueError("[refcv8] refcv8 WP-B and the refcv7 WTA/scorer heads both re-rank the fan; "
                             "combining them is not attributable -- refused")
        self.cfg.refcv8 = r8cfg
        r8cfg.enable = True
        _v9d = ((r8c.V9_LAT_DIMS, r8c.V9_LON_DIMS, r8c.V9_SPEED_DIMS) if bool(getattr(r8cfg, "v9_cons", False))
                else None)
        _e8 = r8c.SPEED_ENC8_DIMS if bool(getattr(r8cfg, "speed_enc8", False)) else 0
        # ⛔ THE SEAMS CONSUME NO GLOBAL RNG (MEASURED 2026-10-05, the ladder's I-0 arm-level identity on the dev
        # box): built inside the model they drew from the global stream, and the TRAINER builds the perception branch
        # (box3d) and the 10 cm map branch AFTER the model -- so V-R8's map / box heads started from a DIFFERENT
        # init than V0's (the agent head, built before the seams, was identical), a second variable in every
        # refcv8-vs-refcv7 comparison. The seams' init now comes from a DEDICATED stream (refcv8 seed + a constant)
        # inside a forked RNG, so the global stream leaves this call exactly as it entered.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(getattr(r8cfg, "seed", 0)) + R8_INIT_SEED_OFFSET)
            if bool(getattr(r8cfg, "critic_drivable", False)):
                self.r8_drv = (r8c.DrivableCritic(n_feats=5) if bool(getattr(r8cfg, "critic_banded", False))     # refcv9 C8 W-MAP-1
                               else r8c.DrivableCritic())
            self.r8_n_params = (self.tac_decoder_v6.attach_refcv8_heads(R8_NAV_DIMS + R8_RC_DIMS, v9_dims=_v9d,
                                                                        speed_enc8_dims=_e8)
                                + (0 if self.r8_drv is None else sum(p.numel() for p in self.r8_drv.parameters()))
                                + self.core.decoder.attach_refcv8(r8cfg, d_rc=R8_RC_DIMS))
        self.r8_enabled = True
        return self.r8_n_params

    def enable_refcv9(self, r9cfg) -> int:
        """Build the R9-PF progress head on THIS model -- at construction or POST HOC on a loaded checkpoint (the
        calibration stage). It reads only `z_tac` (detached), the observed pose window's t0 scalars, the fed ceiling and
        the residual prior's path; refused on a build that lacks any of them. Returns the new-parameter count."""
        from tanitad.models import kinematic_prior as _kp9
        if self.r9_prog is not None:
            raise ValueError("[refcv9] the progress head is already built")
        if getattr(self.core, "ego_hist", None) is None:
            raise ValueError("[refcv9] the progress head reads the OBSERVED pose window's t0 scalars; this build has no "
                             "ego-history encoder (--ego-history)")
        if getattr(self.core.decoder, "residual_prior", _kp9.RESIDUAL_PRIOR_OFF) == _kp9.RESIDUAL_PRIOR_OFF:
            raise ValueError("[refcv9] the progress target is the residual over the PRIOR's arc; this build has no "
                             "residual prior (--residual-prior)")
        hz = [int(h) for h in self.core.decoder.anchor_horizons]
        if 50 not in hz or 60 not in hz:
            raise ValueError(f"[refcv9] the decision needs the 5.0 s and 6.0 s slots; the plan's horizons are {hz}")
        if r9cfg.decision not in r9p.DECISIONS:
            raise ValueError(f"[refcv9] unknown decision {r9cfg.decision!r}")
        self.cfg.refcv9 = r9cfg
        r9cfg.enable = True
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(r9cfg.seed) + r9p.R9_INIT_SEED_OFFSET)
            self.r9_prog = r9p.R9ProgressHead(int(self.cfg.d_tac), len(hz), int(r9cfg.hidden),
                                             n_profiles=(1 if r9cfg.decision == "none" else r9p.N_REGIMES),
                                             scalar_only=bool(getattr(r9cfg, "scalar_only", False)))
        return r9p.count_params(self.r9_prog)

    def _r9_forward(self, out: dict, cache: dict, traj: Tensor, v_max_ms: Tensor | None,
                    v_max_valid: Tensor | None, win: tuple) -> Tensor:
        """R9-PF in the E9 block: head outputs always (the calibration loss reads them); the RE-TIMING of the selected
        path only in eval(), BEFORE the ceiling clamp. The path's vertices are detached; lateral is untouched."""
        c = self.cfg.refcv9
        if "z_tac" not in cache and not c.scalar_only:      # PR-S (--r9-prog-scalar-only): the head has no z_tac input
            raise ValueError("[refcv9] the progress head reads z_tac; this forward produced none (hierarchy arm only)")
        if "residual_prior_path" not in out:
            raise ValueError("[refcv9] the forward exported no residual_prior_path: the target progress is undefined")
        poses, n_past = win
        n_past = int(self.core.cfg.window if n_past is None else n_past)
        v0w, a0, om = r9p.ego_t0(poses, n_past, float(self.core.ego_hist.cfg.dt))
        x = r9p.admissible_scalars(v0w, a0, om, v_max_ms, v_max_valid).to(traj.device)
        s_p = r9p.arc_at_slots(out["residual_prior_path"].to(torch.float32))
        lon = cache.get("tacv6_lon_logits", cache.get("lon_logits_tac"))
        _z = cache.get("z_tac")
        r9o = r9p.head_forward(self.r9_prog, c, None if _z is None else _z.to(torch.float32), x, s_p, lon)
        out.update(r9o)
        if not self.training:
            out["traj_preretime"] = traj
            traj = r9p.retime(traj, r9o["r9_s_target"]).to(traj.dtype)
        return traj

    def set_r8_teacher(self, hyp: Tensor, cons: Tensor, tf: Tensor, pool: Tensor | None = None) -> None:
        """TRAINING: the window's GT hypothesis (joint id, -1 = none) [B], its normalised constraint [B, 4] and the
        scheduled-sampling coin [B] (True = teacher-force the GT constraint). Consumed by the next forward.
        ``pool`` [B] bool (refcv9 ``--r9-alloc-force-schedule``; None = every refcv8 run): True = force the GT
        hypothesis into the window's allocated pool, False = the predicted posterior's pool alone (as at inference)."""
        if not self.r8_enabled:
            raise ValueError("[refcv8] set_r8_teacher on a build without the refcv8 seams")
        self._r8_teacher = {"hyp": hyp, "cons": cons, "tf": tf.to(torch.bool),
                            "min": int(self.cfg.refcv8.alloc_min_each) * 2}
        if pool is not None:
            self._r8_teacher["pool"] = pool.to(torch.bool)

    def set_r8_force(self, lat3: int | None = None, lon6: int | None = None,
                     cons: Tensor | None = None, min_alloc: int | None = None) -> None:
        """EVAL interventions (R8-4 ii): force the tactical decision on the same scene. ``lat3`` / ``lon6`` are
        hypothesis indices; ``cons`` [B, 4] (normalised) forces the constraint of the forced hypothesis (e.g.
        STOP at d: lon BRAKE_TO with prog6 = d, v_end = 0). The forced posterior reaches EVERY planner feed of
        the tactical layer (tac8 prior, phi, allocation, the factorised score). Consumed by the next forward."""
        if not self.r8_enabled:
            raise ValueError("[refcv8] set_r8_force on a build without the refcv8 seams")
        if self.training:
            raise ValueError("[refcv8] forcing is an EVAL intervention; refused in training")
        self._r8_force = {"lat3": lat3, "lon6": lon6, "cons": cons,
                          "min": int(self.cfg.refcv8.n_alloc if min_alloc is None else min_alloc)}

    def _r8_apply_force(self, out: dict, b: int, dev) -> tuple[dict, dict | None]:
        fz, self._r8_force = self._r8_force, None
        if fz is None:
            return out, None
        out = dict(out)
        big = 20.0
        if fz["lat3"] is not None:
            lat = torch.full_like(out["lat_logits"], -big)
            lat[:, r8c.LAT3_V7_IDS[int(fz["lat3"])]] = big
            out["lat_logits"] = lat
        if fz["lon6"] is not None:
            lon = torch.full_like(out["lon_logits"], -big)
            lon[:, r8c.LON6_V7_IDS[int(fz["lon6"])]] = big
            out["lon_logits"] = lon
        lp_l, lp_o = r8c.hypothesis_posteriors(out["lat_logits"], out["lon_logits"])
        hl = lp_l.argmax(-1)
        ho = lp_o.argmax(-1)
        cl = out["cons_lat"].detach().clone()
        co = out["cons_lon"].detach().clone()
        ar = torch.arange(b, device=dev)
        rl = torch.as_tensor(r8c.LAT3_V7_IDS, device=dev)[hl]
        ro = torch.as_tensor(r8c.LON6_V7_IDS, device=dev)[ho]
        if fz["cons"] is not None:
            # a NaN entry keeps the head's own prediction (e.g. STOP-at-d forces progress and v_end only)
            c = fz["cons"].to(cl.dtype)
            cl[ar, rl] = torch.where(torch.isfinite(c[:, :r8c.C_LAT]), c[:, :r8c.C_LAT], cl[ar, rl])
            co[ar, ro] = torch.where(torch.isfinite(c[:, r8c.C_LAT:]), c[:, r8c.C_LAT:], co[ar, ro])
        out["cons_lat"], out["cons_lon"] = cl, co
        if fz["cons"] is None:
            # a CLASS-only force: the one-hot posterior alone drives allocation (top-k inside the forced class)
            # and the factorised score; no single joint hypothesis is imposed.
            return out, None
        cons = torch.cat([cl[ar, rl], co[ar, ro]], -1)
        return out, {"hyp": r8c.joint_id(hl, ho), "cons": cons,
                     "tf": torch.ones(b, dtype=torch.bool, device=dev), "min": fz["min"]}

    # ------------------------------------------------------------------
    # refcv10 S3 / L8 (SPEC_REFCV10_S3 sec. 2.1-2.5, WP7): the hierarchy-to-planner wiring
    # ------------------------------------------------------------------
    # ⛔ NOTHING is built in `__init__`: every L8 module is attached POST HOC by `r10_attach(args)` (the TGP in its own forked
    # RNG stream, refcv10_tgp.SEED_OFFSET), so an L8-off build -- and the global RNG stream of every module the trainer builds
    # after the model -- is byte-identical. The forward reads plain attributes the attaches set; absent = the tip's path.
    def r10_attach(self, args) -> dict:
        """Attach every L8 lever ``args`` declares, with the widths READ OFF THIS BUILD (agent / BEV token widths from the
        behaviour decoder's config, the modulation width and depth from the operative decoder), then open the L8-C edge and the
        default-OFF Q8 mask if named. MUST run before ``build_optimizer`` and any resume. All flags OFF: touches nothing, ``{}``."""
        on_tgp, on_str = _r10tgp.is_on(args), _r10str.is_on(args)
        on_hier = (getattr(args, _r10h.FEED_DEST, None) is not None) or (getattr(args, _r10h.TF_DEST, None) is not None)
        on_mask = bool(getattr(args, R10_SIT_MASK_DEST, False))
        if not (on_tgp or on_str or on_hier or on_mask):
            return {}
        if not self.cfg.hier or getattr(self, "tac_decoder_v6", None) is None:
            raise ValueError("[r10] the L8 levers wire the tactical layer into the plan: they need --arm hier and the refcv6 "
                             "scene hook (--tac-decoder-v6)")
        rec: dict = {}
        if on_tgp:
            if not self.r8_enabled:
                raise ValueError("[r10-tgp] the goal point rides the refcv8 planner feed; this build has no refcv8 seams")
            tdc, dec = self.tac_decoder_v6.cfg, self.core.decoder
            if int(tdc.d_agent) <= 0 or int(tdc.d_bev) <= 0:
                raise ValueError(f"[r10-tgp] the goal point cross-attends agent AND BEV tokens; the behaviour decoder declares "
                                 f"d_agent {tdc.d_agent} / d_bev {tdc.d_bev}")
            rec["r10_tgp"] = _r10tgp.attach(self, args, d_agent=int(tdc.d_agent), d_bev=int(tdc.d_bev),
                                            n_layers=len(dec.layers), d_dec=int(dec.cfg.d))
            self._r10_fan_slot()                    # refuses a t_g that is not a knot of THIS plan
        if on_hier:
            rec["r10_hier"] = _r10h.attach(self, args)
        if on_str:
            rec["r10_str"] = _r10str.attach(self, args)      # calls `r10_open_strategic_tac` (below)
        if on_mask:
            rec["r10_tac_sit_mask"] = self.set_tac_situation_mask(True)
        if getattr(self, _r10h.FEED_ATTR, None) == _r10h.CONST:
            self._r10_const_guard()
        return rec

    #: the strategic -> tactical path `--r10-strategic-tac` re-opens under `--no-strategic`: these BYPASS_DECLARATIONS rows are
    #: UN-declared (trainable again). `core.decoder.ctx_to_cond` and `core.route_head` stay declared: ctx_dec / the route prior stay cut.
    R10_STR_TAC_MODULES: tuple = ("core.strategic.gru", "core.strategic.proj", "nav_to_str", "str_goal_head", "gstr_embed",
                                  "gstr_film")

    def r10_open_strategic_tac(self) -> tuple:
        """refcv10 L8-C (SPEC_REFCV10_S3 sec. 2.3), called by ``refcv10_str.attach``: (1) un-freeze + un-declare the strategic ->
        tactical modules (``R10_STR_TAC_MODULES``) that ``declare_bypassed_by_flag`` froze under ``--no-strategic``; (2) the
        strategic context reads the trunk DETACHED (v1). -> the module paths opened. ⛔ ``ctx_to_cond`` / ``route_head`` stay frozen."""
        from tanitad.models._gradreach import GRAD_UNREACHABLE_FLAG
        if not bool(getattr(self.cfg.core, "no_strategic", False)):
            raise ValueError("[r10-str] the strategic -> tactical edge is re-opened ONLY under --no-strategic")
        opened = []
        for path in self.R10_STR_TAC_MODULES:
            mod = _module_at(self, path)
            if mod is None:
                continue
            if hasattr(mod, GRAD_UNREACHABLE_FLAG):
                delattr(mod, GRAD_UNREACHABLE_FLAG)
            mod.requires_grad_(True)
            self._bypass_declared.pop(path, None)
            opened.append(path)
        self.core._r10_str_detach = True
        self._r10_str_opened = tuple(opened)
        return tuple(opened)

    def set_r10_tgp_teacher(self, teacher) -> None:
        """TRAINING (the trainer, beside ``r8_before_forward``): the goal-point teacher of the NEXT forward (``refcv10_tgp
        .before_forward``). ONE SHOT: the forward consumes it. REFUSED in eval and on a build without the goal point."""
        if getattr(self, _r10tgp.HEAD_ATTR, None) is None:
            raise ValueError("[r10-tgp] set_r10_tgp_teacher on a build without the tactical goal point")
        _r10tgp.set_teacher(self, teacher)

    def set_r10_man_tf_coin(self, coin: Tensor) -> None:
        """TRAINING: the L8-B maneuver teacher-forcing coin [B] bool of the NEXT forward, drawn by the trainer from ``r8_gen``
        (``refcv10_hier.draw_man_tf_coin``, in BOTH feed modes). ONE SHOT. REFUSED in eval and without ``--r10-man-tf``."""
        if getattr(self, _r10h.TF_ATTR, None) is None:
            raise ValueError("[r10-hier] set_r10_man_tf_coin on a build without --r10-man-tf: the coin would reach nothing")
        if not self.training:
            raise ValueError("[r10-hier] maneuver teacher forcing is a TRAINING transform; the coin setter is refused in eval")
        if not torch.is_tensor(coin) or coin.dtype != torch.bool or coin.dim() != 1:
            raise ValueError("[r10-hier] the man-TF coin must be a bool [B] tensor")
        self._r10_man_tf_coin = coin

    def _r10_fan_slot(self) -> int:
        """The index of the goal's horizon t_g in THIS plan's ``anchor_horizons`` (derived, never typed)."""
        head = getattr(self, _r10tgp.HEAD_ATTR)
        tick = int(round(float(head.t_g) * 10.0))
        hz = [int(h) for h in self.core.decoder.anchor_horizons]
        if tick not in hz or abs(float(self.core.decoder.anchor_dt) - 0.1) > 1e-9:
            raise ValueError(f"[r10-tgp] t_g {head.t_g} s is not a knot of this plan's horizons {hz} (dt {self.core.decoder.anchor_dt})")
        return hz.index(tick)

    def _r10_const_guard(self) -> None:
        """R10-F is fair only if F1-F7 are EVERY road from the hierarchy into the plan. Refuse a build with another one."""
        bad = []
        if not bool(getattr(self.cfg.core, "no_strategic", False)):
            bad.append("the strategic layer is ON: ctx_dec, the route prior and E15 feed the operative decoder directly "
                       "(R10-F's list covers the tactical feeds; the S3 arms carry --no-strategic)")
        if getattr(self, "r9_prog", None) is not None:
            bad.append("refcv9 R9-PF re-times the emitted plan from z_tac and the tactical lon logits")
        if getattr(self, "tac_vocab_version", "v7.0") == "kin3":
            bad.append("kin3: the tactical man5 posterior feeds the H19 anchor prior")
        if getattr(self.core.decoder, "anchor_withheld_bank", "fixed") == "pred":
            bad.append("anchor_withheld_bank='pred': the tactical 2 s speed rolls the withheld bank")
        if bad:
            raise ValueError("[r10-hier] --r10-hier-feed const would leave hierarchy roads into the plan that it does not "
                             "replace:\n  - " + "\n  - ".join(bad))

    def _r10_scene_feeds(self, cache: dict, feeds: dict, r8_feed: dict | None, tch: dict | None, nav_1h: Tensor,
                         r10_ego: Tensor | None, agent_tokens, agent_pad, bev_tokens, bev_pad):
        """The L8 transforms of the scene hook's planner feeds, in ONE order (SPEC_REFCV10_S3 sec. 1.4 / 2.1 / 2.2 / 2.4):
          F3 + F3t  the r8 feed: const -> the table's posterior / constraints, every teacher key removed;
          F1, F2    the tac8 prior and the behaviour gate's INPUT: const -> the table;
          F7 L8-B   man-TF on the r8 posterior and the tac8 prior, AFTER the constants (in const it returns them unchanged, so
                    F7 is load-bearing on its own: its mutation is visible);
          F6 L8-A   the goal point: predicted from DETACHED scene tokens + [nav, measured ego, g_str]; the planner gets the
                    teacher's mix in training, the prediction in eval, and the no-goal row in const (`const_teacher`, MM Q-C).
        -> (lat_prior, lon_prior, valid_behaviour, r8_feed). Every switch OFF: the input objects themselves."""
        mode = getattr(self, _r10h.FEED_ATTR, None)
        table = getattr(self, _r10h.TABLE_ATTR, None)
        lat_p, lon_p, v_beh = feeds["lat_logprob"], feeds["lon_logprob"], feeds["valid_behaviour"]
        r8_feed = _r10h.feed_r8(r8_feed, mode, table)                                   # F3 + F3t
        lat_p, lon_p = _r10h.feed_tac8(lat_p, lon_p, mode, table)                       # F1
        v_beh = _r10h.feed_behaviour(v_beh, mode, table)                                # F2
        # ---- L8-B / F7: maneuver-posterior teacher forcing (training only) ------------------------------------------- #
        coin, self._r10_man_tf_coin = getattr(self, "_r10_man_tf_coin", None), None    # ONE SHOT
        if getattr(self, _r10h.TF_ATTR, None) is not None and self.training:
            if coin is None:
                raise ValueError("[r10-hier] a training forward with --r10-man-tf and no coin set: the posterior would silently "
                                 "be the prediction on every row. Draw it (refcv10_hier.draw_man_tf_coin) + set_r10_man_tf_coin")
            if r8_feed is None or tch is None:
                raise ValueError("[r10-hier] man-TF needs the refcv8 feed AND this window's GT hypothesis (set_r8_teacher)")
            hyp = tch["hyp"].to(coin.device)
            r8_feed, (lat_p, lon_p) = _r10h.man_tf_posterior(r8_feed, hyp, coin, training=True, mode=mode, tac8=(lat_p, lon_p))
            cache["r10_man_tf_frac"] = (coin & (hyp >= 0)).float().mean().detach()
        elif coin is not None:
            raise ValueError("[r10-hier] a man-TF coin reached a forward that cannot use it (eval, or no --r10-man-tf)")
        # ---- L8-A / F6: the tactical goal point --------------------------------------------------------------------- #
        head = getattr(self, _r10tgp.HEAD_ATTR, None)
        if head is not None:
            if r8_feed is None:
                raise ValueError("[r10-tgp] the goal point rides the refcv8 planner feed; no refcv8 feed was built")
            if agent_tokens is None or bev_tokens is None:
                raise ValueError("[r10-tgp] the goal point cross-attends agent AND BEV tokens; one of them is missing")
            if r10_ego is None:
                raise ValueError("[r10-tgp] no measured ego condition reached the scene hook")
            # ⛔ the condition's ONLY inputs (sec. 2.5): nav one-hot, measured ego motion, g_str (detached, L8-C only). No tensor
            # of the tactical behaviour decoder -- its self-attention mixes the situation queries into every other query.
            g_s = cache.get("g_str") if bool(getattr(self, _r10str.FLAG_ATTR, False)) else None
            cond = _r10tgp.build_condition(nav_1h.to(torch.float32), r10_ego.to(torch.float32), g_s)
            mu, b_sc = _r10tgp.predict(head, agent_tokens, agent_pad, bev_tokens, bev_pad, cond)
            cache.update(r10_tgp_mu=mu, r10_tgp_b=b_sc)                                 # ATTACHED: the NLL reads them
            teacher = getattr(self, _r10tgp.TEACHER_ATTR, None)
            try:
                if mode == _r10h.CONST:
                    if self.training and teacher is None:
                        raise RuntimeError("[r10-tgp] a training forward with no teacher set (R10-F draws the coins too: "
                                           "common random numbers). Call before_forward + set_r10_tgp_teacher")
                    if not self.training and teacher is not None:
                        raise RuntimeError("[r10-tgp] a teacher is set on an eval() model")
                    feed = _r10tgp.apply_teacher(mu, b_sc, _r10tgp.const_teacher(mu.shape[0], mu.device))   # F6
                else:
                    feed = _r10tgp.resolve(self, mu, b_sc)
            finally:
                setattr(self, _r10tgp.TEACHER_ATTR, None)                               # ONE SHOT (the `_r8_teacher` pattern)
            r8_feed = dict(r8_feed)
            r8_feed["tgp"] = {"feed": feed, "slot": self._r10_fan_slot()}
            cache.update(r10_tgp_goal_fed=feed.goal, r10_tgp_valid_frac=feed.valid.mean().detach())
            if teacher is not None and self.training:
                cache["r10_tgp_tf_frac"] = (teacher.use_gt & ~teacher.drop).float().mean().detach()
        return lat_p, lon_p, v_beh, r8_feed

    def set_tac_situation_mask(self, on: bool, scope: str = "all") -> dict | None:
        """⛔ PI question Q8 is OPEN (SPEC_REFCV10_S3 sec. 5 / 8): DEFAULT OFF, never enabled by this file. With ``on`` every
        self-attention of the behaviour decoder masks the five situation queries' KEYS out of the rows in ``scope`` --
        ``"all"`` = every non-situation query (the information-disjoint cut: no situation state reaches the action queries
        by ANY number of hops), ``"action"`` = the lat/lon action rows only (one hop; a >= 2-layer decoder still mixes them in
        through the other goal queries -- MEASURED by test_r10_leaks.py). Parameter-free: forward PRE-hooks on the existing
        ``self_attn`` modules add ``attn_mask``, so no state_dict key changes. ⚠ It changes the forward of a trained model
        (A1's warm-restart identity breaks): only the PI's ruling may switch it on. -> the record, or None when turned off."""
        dec = getattr(self, "tac_decoder_v6", None)
        if dec is None:
            raise ValueError("[r10-q8] no behaviour decoder on this build")
        for h in getattr(self, "_r10_sit_mask_handles", None) or ():
            h.remove()
        self._r10_sit_mask_handles = None
        self._r10_sit_mask = None
        if not on:
            return None
        mask = tac_situation_attn_mask(dec, scope)

        def pre(_mod, args, kwargs):
            if kwargs.get("attn_mask") is not None:
                raise ValueError("[r10-q8] the self-attention already carries a mask")
            kwargs = dict(kwargs)
            kwargs["attn_mask"] = mask.to(args[0].device)
            return args, kwargs

        self._r10_sit_mask_handles = [ly.self_attn.register_forward_pre_hook(pre, with_kwargs=True) for ly in dec.layers]
        self._r10_sit_mask = {"scope": scope, "situation_queries": list(tac_situation_query_index(dec)),
                              "masked_rows": int(mask.any(dim=1).sum()), "n_layers": len(dec.layers)}
        return dict(self._r10_sit_mask)

    def r10_provenance(self) -> dict | None:
        """The L8 half of ``provenance_roles`` (None when no L8 mechanism is attached: an OFF build's record is the tip's)."""
        head = getattr(self, _r10tgp.HEAD_ATTR, None)
        mode, man = getattr(self, _r10h.FEED_ATTR, None), getattr(self, _r10h.TF_ATTR, None)
        stac, mask = bool(getattr(self, _r10str.FLAG_ATTR, False)), getattr(self, "_r10_sit_mask", None)
        if head is None and mode is None and man is None and not stac and mask is None:
            return None
        dec = self.tac_decoder_v6
        return {"tgp": None if head is None else {
                    "goal_node": "r10_tgp_mu", "t_g_s": head.t_g,
                    "inputs": ["agent tokens (DETACHED)", "BEV tokens (DETACHED)", "nav one-hot",
                               "measured ego motion at t0 from the OBSERVED pose window (v0, a0, omega0, kappa0)",
                               "g_str (DETACHED; zeros unless --r10-strategic-tac)"],
                    "refused_inputs": "every tensor of the tactical behaviour decoder (its self-attention mixes the "
                                      "situation queries into every query, refcv6_tactical.py:404)"},
                "hier_feed": mode, "man_tf": None if man is None else list(man), "strategic_tac": stac,
                "situation_nodes": {"logits": "tacv6_goal_logits[:, idx]", "query_states": "tac_decoder_v6 query rows idx",
                                    "idx": list(tac_situation_query_index(dec)),
                                    "tokens": [dec.tokens[i] for i in tac_situation_query_index(dec)]},
                "q8_shared_edge": {"edge": "behaviour-decoder self-attention: situation queries -> lat/lon action queries -> "
                                           "refcv8 posterior / constraints -> allocation, phi, selection, tac8 prior",
                                   "status": "OPEN (PI question Q8); measured by measure_tac_situation_mixing",
                                   "mask": mask}}

    # ------------------------------------------------------------------
    # refcv6 §4 — the BEV hook (PI RULING 2026-09-17 R2/R3)
    # ------------------------------------------------------------------
    def _bev_hook(self, cache: dict, grid: Tensor | None = None,
                  valid: Tensor | None = None):
        """Run the perception branch INSIDE the core forward, not after it.

        ⛔ **THIS IS THE LIFTED BLOCKER.** `PREREG_REFCV6_V2.ERRATUM-1.md` §E8
        recorded §4's map half as *structurally* unreachable: this forward never
        passed ``bev_tokens=`` to ``self.core(...)``, and the BEV encoder lived
        on the TRAINER's wrapper (``model._perception``), running AFTER the core
        forward on ``out["fmap_s16"]`` — so no BEV token existed at the instant
        ``refc.py``'s scene hook fired. The PI lifted it by instruction on
        2026-09-17 (*"yes use also the map for tactical behavior decoding and
        you can backpropagate to the trunk"*). The branch is still an ATTRIBUTE
        the trainer attaches, not a config field, for the reason
        ``refcv6_perception_branch``'s docstring gives: a model that does not
        build it is bit-identical to one that never could.

        ⛔ **NO DETACH.** The tokens carry the trunk's graph, so the tactical
        loss shapes the trunk — R3, explicitly. The alternative is expressible
        (``--tac-decoder-bev-detach``) and is stamped when used; it is not
        chosen here on an implementer's judgement.

        Returns ``None`` — and ``refc.py`` then skips the whole block — when no
        branch is attached, which is every arm the tip could run.
        """
        br = getattr(self, "_perception", None)
        # ⭐ refcv7 A6 (SPEC_REFCV7 §11.1): the 10 cm branch (`model._map_hires`, built
        # behind --map-hires on) owns the ONE lift -- stride 8 at 0.25 m -- and its
        # encoder, and runs HERE, in the forward: its 0.25 m features are the planner's
        # BEV (pooled by the perception branch, `bev_source = "map_hires_pool"`) and its
        # 10 cm logits ride out on `out["perception"]`. The perception geometry the
        # forward receives is then the 0.25 m bank's. ⛔ With no 10 cm branch this is
        # the refcv6 hook, byte for byte.
        mh = getattr(self, "_map_hires", None)
        if br is None and mh is None:
            return None
        pool = (br is not None
                and str(getattr(getattr(br, "cfg", None), "bev_source", "s16_lift"))
                == "map_hires_pool")
        if mh is not None and br is not None and not pool:
            raise ValueError(
                "[refcv7] ⛔ a 10 cm branch AND a stride-16 perception branch: A6 builds "
                "ONE lift (SPEC_REFCV7 §11.1) -- the perception branch must be built "
                "with bev_source 'map_hires_pool'.")
        if pool and mh is None:
            raise ValueError(
                "[refcv7] ⛔ bev_source 'map_hires_pool' but no 10 cm branch is "
                "attached: the planner's BEV would have no source.")

        def bev_hook(fmap_s16: Tensor, fmap_s8: Tensor | None = None, fmap_s32: Tensor | None = None) -> dict:
            if mh is not None:
                if grid is None or valid is None:
                    raise ValueError(
                        "[refcv7] ⛔ the 10 cm branch is built but no 0.25 m lift "
                        "geometry reached the forward. Pass `perception_grid=` / "
                        "`perception_valid=` from the 0.25 m bank "
                        "(HiresLiftGeometryBank.for_episodes).")
                hi = mh(fmap_s8, grid, valid,       # refuses a missing fmap_s8
                        **({"fmap_s16": fmap_s16, "fmap_s32": fmap_s32} if getattr(mh, "fpn", None) is not None else {}))     # refcv9 F1 (--r9-map-fpn) only
                pout = {} if br is None else br(fmap_s16, bev_hires=hi["map_hires_bev"],
                                                **({"map_banded": hi.get("map_banded")}      # refcv9 C8 W-MAP-2 only
                                                   if getattr(getattr(br, "bev_pool", None), "map_chan_proj", None) is not None else {}),
                                                **({"fmap_s8": fmap_s8} if getattr(br, "wants_s8", False) else {}))     # refcv9 C5 lever 3 only
                pout = dict(pout)
                pout["map_hires_logits"] = hi["map_hires_logits"]
                pout["map_hires_lift_valid"] = hi["map_hires_lift_valid"]
                if "map_hires_hist_valid" in hi:     # refcv9 T1h (--r9-bev-warp-supervise-hist): the warp-valid union the map loss ORs in; absent otherwise
                    pout["map_hires_hist_valid"] = hi["map_hires_hist_valid"]
                if "map_banded" in hi:       # refcv9 C1 (--r9-map-banded): the banded channels + unobs; absent otherwise
                    pout["map_banded"] = hi["map_banded"]
                if "map_pv_aux" in hi:       # refcv9 F1 (--r9-map-pv-aux): the image-plane logits + the lift's ground geometry; absent otherwise
                    pout["map_pv_aux"] = hi["map_pv_aux"]
                # no perception branch = no BEV consumer: the gate then marks the
                # tokens unfed, or REFUSES a decoder that declared a BEV source
                return _feed_gate(pout)
            if br.lift is not None and (grid is None or valid is None):
                raise ValueError(
                    "[refcv6] ⛔ the BEV lift is built but no per-clip lift "
                    "geometry reached the forward. Pass `perception_grid=` / "
                    "`perception_valid=` (LiftGeometryBank.for_episodes). A "
                    "default camera would back-project through the wrong road "
                    "plane on a corpus whose MEASURED mount height spans "
                    "1.2131-1.6672 m over 554 distinct values in 2,400 clips, "
                    "and every count would still look healthy.")
            pout = br(fmap_s16, grid, valid)
            return _feed_gate(pout)

        def _feed_gate(pout: dict) -> dict:
            # ⛔⛔ THE FEED GATE, AND IT IS NOT A CONVENIENCE. A perception arm
            # can be built with NO behaviour decoder at all, or with one built
            # `d_bev = 0` (agent-only). The branch still produces BEV tokens —
            # they are the map head's own features — and handing them to a
            # `d_bev = 0` decoder is REFUSED by `refcv6_tactical.forward`
            # (`SceneInputRefused`), correctly: a decoder with no `bev_in`
            # would silently drop them. MEASURED: without this gate the
            # agent-only arm raises on every forward.
            # ⚠️ The tensor is not discarded — `bev_feats` still carries it for
            # the map loss and for any diagnostic. Only the DECODER FEED is
            # withheld, and the dict says which happened, so a later reader
            # never has to infer it.
            _dec = getattr(self, "tac_decoder_v6", None)
            _dbev = int(getattr(getattr(_dec, "cfg", None), "d_bev", 0) or 0)
            _feed = _dec is not None and _dbev > 0
            if _feed and "bev_tokens" not in pout:
                # the mirror refusal: a decoder that DECLARED a bev source and
                # a branch that produces none. The pin refuses this at launch;
                # this refuses it at the seam, so the invariant does not depend
                # on one call site remembering it.
                raise ValueError(
                    "[refcv6] ⛔ the behaviour decoder was built with d_bev "
                    f"{_dbev} but this perception branch produces NO BEV "
                    "tokens (its map branch is not built — `w_map` is 0). The "
                    "decoder would declare a 'bev' key/value source it never "
                    "receives and the arm would read as 'the map adds nothing "
                    "to behaviours' while never having had a map.")
            if not _feed:
                pout = dict(pout)
                pout.pop("bev_tokens", None)
                pout["bev_tokens_fed"] = False
                return pout
            pout = dict(pout)
            pout["bev_tokens_fed"] = True
            if bool(getattr(self.cfg, "tac_decoder_bev_detach", False)) \
                    and "bev_tokens" in pout:
                # ⚠️ NOT the default and NOT a judgement call: the PI ruled the
                # path may train the trunk. This branch exists so the ablation
                # is RUNNABLE and, when run, is visible in config.json.
                pout = dict(pout)
                pout["bev_tokens"] = pout["bev_tokens"].detach()
                cache["tacv6_bev_detached"] = True
            # ⛔ ONE OWNER OF THE KEY. `refc.py` puts this dict on `out
            # ["perception"]`; writing it into `cache` as well would give the
            # same object two spellings and `out.update(cache)` would then
            # decide which wins — a coin-flip nobody would think to check.
            return pout

        bev_hook.wants_s32 = bool(mh is not None and getattr(mh, "fpn", None) is not None)      # refcv9 F1: the core hands the stride-32 map in ONLY then (OFF: the tip's call)
        return bev_hook

    def _forward_perc_rig(self, frames: Tensor, grid, valid) -> dict:
        bh = self._bev_hook({}, grid, valid)
        if bh is None:
            raise ValueError("refcv9 C7: the perception rig has NO perception / 10 cm branch attached -- it would "
                             "train nothing (add --w-box3d / --map-hires on before the build).")
        return self.core.forward_perc_rig(frames, bev_hook=bh)

    def forward(self, frames: Tensor, nav_cmd: Tensor | None = None,
                v0: Tensor | None = None, steps: int = 0,
                lan: Tensor | None = None,
                nav_known: Tensor | None = None,
                ego_state: Tensor | None = None,
                withheld_speed: Tensor | None = None,
                gp_point: Tensor | None = None,
                gp_valid: Tensor | None = None,
                agent_gt: dict | None = None,
                nav_args: Tensor | None = None,
                v_max_ms: Tensor | None = None,
                v_max_valid: Tensor | None = None,
                ego_poses: Tensor | None = None,
                ego_n_past: int | None = None,
                perception_grid: Tensor | None = None,
                perception_valid: Tensor | None = None,
                ego_actions: Tensor | None = None,
                r8_nav: Tensor | None = None,
                r8_rc: Tensor | None = None) -> dict:
        """``ego_state`` is the v4 block ``[B, 5]`` from :func:`ego_state_at_t0`
        — (v0, a_long, yaw_rate, curvature, keep) at the LAST OBSERVED frame.

        ⭐ ``gp_point`` [B, 2] / ``gp_valid`` [B] (E15, S7): an EXTERNALLY
        SUPPLIED metric goal point, in the SAME normalised units the head
        emits, overriding the model's own prediction on the ranked-score seam.
        This exists for exactly one purpose — PREREG §2's five eval-time
        interventions (mirror ``y -> -y``, range ``x0.5``, straight, shuffled,
        withheld) — so the whole panel rolls in ONE process on ONE surface
        instead of five monkeypatched copies of the harness.
        ⛔ It is a DIAGNOSTIC PORT, never a training input: the deployable arm
        predicts its own goal from vision, and a run that fed this from a label
        would be supplying a route, which is optimistic by construction on
        PhysicalAI.

        ⛔ Fails loud when supplied to a build that would silently drop it: a
        measured ego block quietly discarded is exactly the class of bug the
        E13 nav seam and the X15 flag exist to remove, and it would look like
        "the ego channels do not help" in a result table.
        """
        if self._perc_rig:          # refcv9 C7: the perception-only forward (every planner kwarg is refused)
            _dropped = [k for k, v in (("nav_cmd", nav_cmd), ("v0", v0), ("lan", lan), ("ego_state", ego_state),
                                       ("agent_gt", agent_gt), ("ego_poses", ego_poses)) if v is not None]
            if _dropped:
                raise ValueError("refcv9 C7: the perception rig has no planner; %s would be SILENTLY DROPPED." % _dropped)
            return self._forward_perc_rig(frames, perception_grid, perception_valid)
        # ⛔ refcv5 WP-6, the SAME rule as the `ego_state` guard below: a
        # privileged tensor that is SILENTLY DROPPED reads as "agent tokens do
        # not help" in a result table, which is a refutation manufactured by a
        # wiring gap. Both directions refuse.
        _ag = getattr(self.cfg.core, "agents", None)
        if agent_gt is not None and (_ag is None or not _ag.enable):
            raise ValueError(
                "agent_gt was supplied but this build has no agent seam "
                "(`core.agents` is off) -- it would be SILENTLY DROPPED and "
                "the arm would report as +agents while running without them. "
                "Pass --agents oracle/head, or stop passing agent_gt.")
        if agent_gt is None and _ag is not None and _ag.enable and _ag.oracle:
            raise ValueError(
                "this build is `--agents oracle` but no agent_gt reached the "
                "forward. The oracle's tokens ARE the ground-truth boxes; "
                "with none the seam emits nothing and the arm would read as "
                "'agent tokens do not help' while never having had any.")
        # ⛔⛔ THE THIRD CASE — `D-AGENTGT-HEAD-SILENT-DROP`, closed 2026-09-10.
        # The comment above claimed "Both directions refuse". It was FALSE, and
        # the falsehood was load-bearing twice over:
        #   * `refc.py:3366-3368` builds head slots from `fmap` and never reads
        #     `agent_gt`, so on a `head` build a supplied GT block was dropped
        #     with no warning, no log and no raise;
        #   * `tanitad/rl/refc_adapter.py`'s `ChannelRequirement("agent_gt")`
        #     WAIVED its own launch-time check citing exactly that claim —
        #     "the model refuses BOTH directions loudly and unconditionally, so
        #     there is no SILENT divergence for this guard to catch". Two guards,
        #     each deferring to the other, and the channel unguarded at both.
        # ⚠️ LATENT, NOT LIVE, at the time of closing: `refc_v3_train.py` gates
        # `agent_gt` on `enable AND oracle`, so today's trainer supplies None on
        # a head build. But `refc_adapter.FORWARD_KEYS` DOES forward `agent_gt`,
        # so an RL-driven head build would have hit it — and the symptom would
        # have been "agent tokens do not help", a refutation manufactured by a
        # wiring gap. That is the exact failure the other two guards exist to
        # prevent, so it gets the same treatment rather than a warning.
        # ⭐ It also makes the `head` row of `test_agents_off_and_head_are_
        # BITWISE_UNCHANGED` DISCRIMINATING: that test's own docstring records
        # that the head row "cannot distinguish a correct gate from no gate at
        # all" precisely because of this drop. It now can.
        if (agent_gt is not None and _ag is not None
                and _ag.enable and not _ag.oracle):
            raise ValueError(
                "agent_gt was supplied to an `--agents head` build, which would "
                "SILENTLY DROP it: the learned detector reads the feature map "
                "and nothing else (`refc.py:3366-3368`), and its supervision "
                "comes from `batch['agent_box']` in the trainer, never from "
                "this channel. An arm that passed it would report as "
                "+agent-GT while running vision-only. Use --agents oracle if "
                "the GT boxes are meant to be the tokens, or stop passing "
                "agent_gt.")
        if ego_state is not None and not self.cfg.ego_state_inject:
            raise ValueError(
                "ego_state was supplied but cfg.ego_state_inject is False — it "
                "would be SILENTLY DROPPED and the arm would report as a v4 "
                "while running v3. Turn the lever on or stop passing it.")
        if ego_state is not None and ego_state.shape[-1] != EGO_DIMS:
            raise ValueError(f"ego_state must be [B, {EGO_DIMS}] = (v0, "
                             f"a_long, yaw_rate, curvature, keep), got "
                             f"{tuple(ego_state.shape)}")
        # ⭐⭐ refcv6 §2b — THE PERMANENT FIX FOR EGO HISTORY THROUGH THE
        # WRAPPER (handover item, 2026-09-17). ``RefCModel.forward`` grew
        # ``ego_poses`` / ``ego_n_past`` in 8c7d215, and this wrapper did not
        # forward unknown kwargs — so the core's own comment names the
        # workaround it had to ship instead: ``RefCModel.set_ego_window``, a
        # ONE-SHOT channel that is POPPED by the next forward and raises if a
        # second forward finds it empty. Safe, but a workaround: it makes the
        # ego window a property of CALL ORDER rather than of the call.
        # ⛔ SAME SILENT-DROP REFUSAL AS `ego_state` ABOVE, AND FOR THE SAME
        # REASON. A build with no history encoder that was handed a history
        # would report as +ego-history while running without it.
        if ego_poses is not None and getattr(self.core, "ego_hist", None) is None:
            raise ValueError(
                "ego_poses was supplied but this core has no ego-history "
                "encoder (`RefCModel.ego_hist` is None) — it would be "
                "SILENTLY DROPPED and the arm would report as +ego-history "
                "while running without it. Build the encoder, or stop passing "
                "ego_poses.")
        if ego_poses is not None and ego_poses.dim() != 3:
            raise ValueError(
                f"ego_poses must be [B, W, C] (the pose window), got "
                f"{tuple(ego_poses.shape)}. ⛔ `ego_n_past` slices it: "
                f"everything at or after that index is FUTURE and the encoder "
                f"must never read it.")
        # ⭐ ONE WITHHOLDING DRAW, ONE OWNER (E11'/X15). In training v4 draws
        # `keep` HERE and hands the SAME vector to both consumers: the goal
        # path (through `ego_state[:, 4]`) and the core's measurement encoder
        # (through the `ego_keep` seam). `refc.py` warns that a second,
        # unsynchronised dropout is the wrong fix, and it is right — so there
        # is exactly one, at the level where both consumers are visible.
        ego_keep = None
        if ego_state is not None:
            ego_state = ego_state.clone()
            if self.training and self.cfg.core.ego_dropout > 0:
                k = (torch.rand(ego_state.shape[0], device=ego_state.device)
                     >= self.cfg.core.ego_dropout).to(ego_state.dtype)
                ego_state[:, 4] = ego_state[:, 4] * k
            ego_keep = ego_state[:, 4]
        # ⛔ SAME REFUSAL AS `ego_state` ABOVE, AND FOR THE SAME REASON: a
        # supplied goal point that this build has no seam for would be SILENTLY
        # DROPPED, and the intervention arm (`gp_geo_mirror`, `_rng05`, …)
        # would read as "corrupting the goal costs nothing" — i.e. it would
        # manufacture a FAILED value-sensitivity gate out of a wiring gap,
        # which is the one outcome that must never be produced by accident.
        if gp_point is not None and not self.cfg.core.graft_gp_point:
            raise ValueError(
                "gp_point was supplied but this build has no S7 seam "
                "(`core.graft_gp_point` is False) — it would be SILENTLY "
                "DROPPED and the intervention would read as 'the goal value "
                "does not matter', which is exactly the PREREG §4 gate "
                "failing for the wrong reason. Build with "
                "--goal-point-geo-prior, or stop passing gp_point.")
        # ⛔ SAME REFUSAL AS `ego_state` AND `gp_point` ABOVE, AND FOR
        # THE SAME REASON. A build without the E13b seam would SILENTLY DROP
        # the range and the arm would read as "the nav args do not help"
        # while never having had them -- the exact shape of the finding this
        # seam exists to overturn (refav1 binds them to `_args` and never
        # uses them again; refcv3 never read them at all).
        if nav_args is not None and not self.cfg.nav_args_inject:
            raise ValueError(
                "nav_args was supplied but this build has no E13b seam "
                "(`cfg.nav_args_inject` is False) - it would be SILENTLY "
                "DROPPED and the arm would report as +nav-args while running "
                "on the bare 3-way token. Build with --nav-args, or stop "
                "passing nav_args.")
        if nav_args is None and self.cfg.nav_args_inject \
                and nav_cmd is not None:
            raise ValueError(
                "this build is --nav-args but no nav_args reached the "
                "forward while a nav token did. Refusing rather than "
                "defaulting: a silent zero would say 'the turn is here, now' "
                "on every window and the channel would be measured as noise.")
        # ⛔ SAME REFUSAL AS `ego_state`, `gp_point` AND `nav_args` ABOVE, AND
        # FOR THE SAME REASON. A build without the E16 seam would SILENTLY DROP
        # the ceiling and the arm would read as "+max-speed does not help" while
        # never having had it — a refutation manufactured by a wiring gap.
        # ⭐ refcv6 ADDS A SECOND CONSUMER OF THE SAME TENSOR. `v_max_ms` now
        # feeds EITHER E16's continuous conditioner OR refcv6's 4-way one-hot,
        # so the guard asks "does ANY ceiling seam exist?" rather than naming
        # one. ⛔ Widened, NOT weakened: with neither seam the tensor is still
        # refused, which is the whole point; and `__init__` already refuses
        # both seams at once, so "either" can never mean "both".
        _has_ceiling = (bool(getattr(self.cfg, "max_speed_input", False))
                        or bool(getattr(self.cfg, "max_speed_onehot_v6",
                                        False)))
        if v_max_ms is not None and not _has_ceiling:
            raise ValueError(
                "v_max_ms was supplied but this build has NO max-speed seam "
                "(neither `cfg.max_speed_input` (E16, continuous 8-step) nor "
                "`cfg.max_speed_onehot_v6` (refcv6, 4-way one-hot)) - it would "
                "be SILENTLY DROPPED and the arm would report as "
                "+max-speed-input while running without a ceiling. Build with "
                "one of them, or stop passing v_max_ms.")
        if v_max_ms is None and _has_ceiling and nav_cmd is not None:
            raise ValueError(
                "this build is --max-speed-input but no v_max_ms reached the "
                "forward while a nav token did. Refusing rather than "
                "defaulting: a silent 0.0 in the value channel reads as 'the "
                "limit here is 0 m/s - stop', which is a LIE, not a missing "
                "value. Pass v_max_valid=0 for 'no limit known'.")
        if not self.cfg.hier:
            # ⛔ REFUSE, DO NOT SKIP. A perception branch attached to a FLAT arm
            # would be silently stepped over by this early return: its
            # parameters would sit in the optimiser, `config.json` would stamp
            # `refcv6_perception`, the map/box losses would find no `out
            # ["perception"]`, and the arm would read as a jointly-trained
            # perception run that never ran one. Same class as the `--w-agent`
            # defect this trainer already refuses five times.
            if getattr(self, "_perception", None) is not None:
                raise ValueError(
                    "[refcv6] ⛔ a perception branch is attached but this "
                    "model is the FLAT arm (`cfg.hier=False`), whose forward "
                    "returns before the BEV hook is built. The branch would "
                    "be optimised by nothing while config.json stamped it. "
                    "Run --arm hier, or do not attach the branch.")
            return self.core(frames, nav_cmd, v0, steps=steps, lan=lan,
                             nav_known=nav_known, ego_keep=ego_keep,
                             withheld_speed=withheld_speed,
                             gp_point=gp_point, gp_valid=gp_valid,
                             agent_gt=agent_gt,
                             ego_poses=ego_poses, ego_n_past=ego_n_past,
                             ego_actions=ego_actions)
        cache: dict = {}
        # ⛔ refcv8: the same silent-drop refusal as every input above.
        if (r8_nav is not None or r8_rc is not None) and not getattr(self, "r8_enabled", False):
            raise ValueError("[refcv8] r8_nav / r8_rc supplied but this build has no refcv8 seams -- they would be "
                             "SILENTLY DROPPED. Build with refcv8.enable or stop passing them.")
        # ⭐ refcv6 §4/§5. `_scene_hook` returns None when the behaviour decoder
        # is not built, and `refc.py` skips every seam on a None — so an arm
        # without `--tac-decoder-v6` calls the core with exactly the pre-refcv6
        # argument set. ⛔ The keyword is passed UNCONDITIONALLY so that a core
        # which does not yet carry the patch fails LOUDLY with a TypeError,
        # instead of silently running refcv5 while the config says refcv6.
        _core_kw = {}
        # ⭐ refcv10 S3 L8-D: R10-F replaces the hierarchy feeds it LISTS (F1-F7); a build with another tactical road into
        # the plan is refused rather than run as a leaky OFF arm. OFF / live: no check, nothing changes.
        if getattr(self, _r10h.FEED_ATTR, None) == _r10h.CONST:
            self._r10_const_guard()
        # ⭐ refcv10 S3 L8-A (MM Q-W2-4): the TGP's measured ego motion is read off the OBSERVED pose window HERE, before the
        # core pops it -- the refcv9 pattern below (`_r9_win`). It reads `poses[:, :n_past]` only. OFF: nothing is read.
        _r10_ego = None
        if getattr(self, _r10tgp.HEAD_ATTR, None) is not None:
            _w10 = ((ego_poses, ego_n_past) if ego_poses is not None
                    else getattr(self.core, "_ego_window", None))
            if _w10 is None:
                raise ValueError("[r10-tgp] the goal point is built but no observed pose window reached the forward "
                                 "(pass ego_poses= or core.set_ego_window): its ego condition would be fabricated")
            if getattr(self.core, "ego_hist", None) is None:
                raise ValueError("[r10-tgp] the goal point reads the observed pose window at the ego-history dt; this build "
                                 "has no ego-history encoder (--ego-history)")
            _r10_ego = _r10tgp.ego_condition(
                _w10[0], int(self.core.cfg.window if _w10[1] is None else _w10[1]), float(self.core.ego_hist.cfg.dt))
        _sh = self._scene_hook(cache, nav_cmd, ego_state, v_max_ms,
                               v_max_valid, r8_nav, r8_rc, r10_ego=_r10_ego)
        if _sh is not None:
            _core_kw["scene_hook"] = _sh
        # ⭐⭐ refcv6 §4 / PI RULING 2026-09-17 R2. The BEV encoder now runs
        # INSIDE the core forward, so a BEV token EXISTS when the scene hook
        # fires — the whole content of the E8 unblock. ⛔ Conditional, unlike
        # `scene_hook`: a core that predates the patch would raise a TypeError
        # on every run of every arm, including the ones that build no
        # perception branch, and this seam must be invisible to those.
        _bh = self._bev_hook(cache, perception_grid, perception_valid)
        # ⛔⛔ THE SILENT-AGENT-ONLY HOLE, CLOSED HERE BECAUSE ONLY THIS OBJECT
        # KNOWS THE INVARIANT. MEASURED while writing the wiring: a decoder
        # built with `d_bev > 0` that receives `bev_tokens=None` while agent
        # tokens ARE present does NOT raise in
        # `refcv6_tactical.forward` — its `kv_parts` is non-empty, so it runs
        # AGENT-ONLY and returns a perfectly healthy dict, while `config.json`
        # stamps `sources: ["agent", "bev"]` and
        # `bev_tokens_reach_decoder: true`. That is the exact defect this
        # programme keeps paying for, and the ruling that lifted E8 is what
        # makes it reachable for the first time.
        # ⚠️ IT CANNOT BE CLOSED IN THE DECODER. The symmetric guard there
        # ("bev_in built but no tokens") would break the legitimate unit tests
        # that exercise ONE source on a two-source build
        # (`test_bev_token_COUNT_is_runtime_and_WIDTH_is_declared` feeds bev
        # only to a `d_agent=32` decoder). The decoder cannot know whether a
        # missing source is an experiment or an accident; this forward can.
        _dec6 = getattr(self, "tac_decoder_v6", None)
        _dbev_cfg = int(getattr(getattr(_dec6, "cfg", None), "d_bev", 0) or 0)
        if _dbev_cfg > 0 and _bh is None:
            raise ValueError(
                f"[refcv6] ⛔ the behaviour decoder was built with d_bev "
                f"{_dbev_cfg} — it declares a 'bev' key/value source — but NO "
                f"perception branch is attached to this model, so no BEV token "
                f"can be produced. The decoder would run AGENT-ONLY without "
                f"raising (its agent keys are non-empty) while the run record "
                f"said 'agent and map'. Attach `model._perception` (the "
                f"trainer does this behind --w-map > 0), or build the decoder "
                f"with d_bev 0 and report the arm as agent-only.")
        if _bh is not None:
            _core_kw["bev_hook"] = _bh
        # refcv9 R9-PF: the observed pose window, read BEFORE the core pops it (OFF: nothing is read)
        _r9_win = None
        if self.r9_prog is not None:
            _r9_win = ((ego_poses, ego_n_past) if ego_poses is not None
                       else getattr(self.core, "_ego_window", None))
            if _r9_win is None:
                raise ValueError("[refcv9] the progress head is built but no observed pose window reached the forward")
        out = self.core(frames, nav_cmd, v0, steps=steps, lan=lan,
                        nav_known=nav_known, ego_keep=ego_keep,
                        hierarchy_hook=self._hook(cache, nav_cmd, ego_state,
                                                  nav_args, v_max_ms,
                                                  v_max_valid),
                        withheld_speed=withheld_speed,
                        gp_point=gp_point, gp_valid=gp_valid,
                        agent_gt=agent_gt,
                        ego_poses=ego_poses, ego_n_past=ego_n_past,
                        ego_actions=ego_actions,
                        **_core_kw)
        # the per-row withholding draw, for diagnostics that split kept from
        # withheld rows (the trainer's `withheld_speed_mae`); `ego_keep_frac`
        # below is its mean.
        if ego_keep is not None:
            out["ego_keep"] = ego_keep.detach()
        # ---- E9: goal selection over the emitted fan (post-decoder) --------
        fan = out["anchor_traj"]                                  # [B, N, S, 2]
        b = fan.shape[0]
        # 2 s slot: the slot the admission curve was measured at. The goal is
        # DETACHED into selection (the winner's-curse firewall: selection can
        # never train the goal toward the fan).
        g2 = cache["g_tac"][:, self._tau_slot_2s(), :2].detach()  # [B, 2]
        # ⭐ refcv10 L8-D F5 (R10-F): E9 reads the sealed marginal 2 s goal; `goal_point_tac` below keeps the tactical layer's
        # OWN prediction (a goal node, read by the provenance / echo audits). live / OFF: `g2` is returned itself.
        _g2_live = g2
        g2 = _r10h.feed_goal2s(g2, getattr(self, _r10h.FEED_ATTR, None), getattr(self, _r10h.TABLE_ATTR, None))
        _nb8 = out.get("r8_n_base")
        if _nb8 is not None and fan.shape[1] != int(_nb8):
            # ⭐ refcv8: the extended fan -- the SAME rule, each candidate carrying its SOURCE anchor's bias.
            sc = dict(self.scorer(fan[:, :int(_nb8), SEAM_SLOT:SEAM_SLOT + 1],
                                  cache["z_tac"].detach(), goal_point=g2))
            _d = (fan[:, :, SEAM_SLOT] - g2[:, None]).norm(dim=-1)
            _tau = self.scorer.log_tau.exp().clamp_min(1e-3).to(_d.dtype)
            sc["score"] = -_d / _tau + self.scorer.cand_bias.to(_d.dtype)[out["r8_cand_src"]]
            sc["goal_dist"] = _d
        else:
            sc = self.scorer(fan[:, :, SEAM_SLOT:SEAM_SLOT + 1],
                             cache["z_tac"].detach(), goal_point=g2)
        # ⭐ CAVEAT-B INSTRUMENTATION (PI 2026-09-02). The gate is zero-init and
        # must LEARN to open; if it never does, E9 contributed exactly nothing
        # and the run cannot claim goal-selection. It is NOT structurally
        # stuck — d(graft)/d(gate) = score != 0, so gradient reaches it — and a
        # 0.0000 reading early is expected under the 2000-step LR warmup (lr
        # was 5e-8 at step 1, MEASURED). ⇒ the honest instrument is to EMIT the
        # gate and the score scale every step, so "did it open" is read off the
        # log at 30k instead of inferred from a 14-step glance (which is the
        # mistake that produced this caveat in the first place).
        graft = self.goal_gate * sc["score"]                      # [B, N]
        out["goal_gate_value"] = self.goal_gate.detach()
        out["goal_score_absmean"] = sc["score"].detach().abs().mean()
        # ⭐ THE ANTI-ECHO READOUT. `g_tac_delta_absmean / echo_base_absmean` is
        # "how much goal does VISION contribute beyond the ego echo". It is
        # emitted every step for exactly the Caveat-B reason: a 0.0000 read at
        # 30k must be a LOGGED fact, not a conclusion inferred three days later
        # from an eval — that inference is what produced Caveat-B in the first
        # place.
        if "echo_base_absmean" in cache:
            eb = cache["echo_base_absmean"].clamp_min(1e-9)
            out["echo_ratio"] = cache["g_tac_delta_absmean"] / eb
        # ⭐ THE REALISED WITHHOLDING RATE, per step. `ego_dropout` is a
        # CONFIGURED probability; this is what the batch actually got. They
        # differ whenever the draw is not where you think it is — and the
        # X15 measurement (a withheld zero being indistinguishable from a
        # genuine standstill) is the reason we may not infer one from the
        # other. In eval() no draw happens and this reads exactly 1.0, which
        # is itself the train/eval asymmetry made visible in the log.
        if ego_keep is not None:
            out["ego_keep_frac"] = ego_keep.detach().float().mean()
        if _nb8 is not None and fan.shape[1] != int(_nb8):
            # ⭐ refcv8: the clamp's per-row NORMS are taken over the BASE candidates only, and the same scale is
            # applied to the extra ones -- so appending candidates cannot move a base candidate's blended score.
            _nb = int(_nb8)
            _bb, tele = sl.apply_seam_clamp(
                out["sel_score"][:, :_nb], graft[:, :_nb], clamp=self.cfg.seam_clamp,
                fail=self.cfg.seam_fail, fail_frac=self.cfg.seam_fail_frac,
                patience=self.cfg.seam_fail_patience, state=self._seam,
                surface="goal_sel")
            if float(self.cfg.seam_clamp) > 0.0:
                _r = (graft[:, :_nb].norm(dim=-1)
                      / out["sel_score"][:, :_nb].norm(dim=-1).clamp_min(1e-9))
                _sc = float(self.cfg.seam_clamp) / _r.clamp_min(float(self.cfg.seam_clamp))
            else:
                _sc = torch.ones_like(graft[:, 0])
            blended = torch.cat([_bb, out["sel_score"][:, _nb:] + graft[:, _nb:] * _sc[:, None]], 1)
        else:
            blended, tele = sl.apply_seam_clamp(
                out["sel_score"], graft, clamp=self.cfg.seam_clamp,
                fail=self.cfg.seam_fail, fail_frac=self.cfg.seam_fail_frac,
                patience=self.cfg.seam_fail_patience, state=self._seam,
                surface="goal_sel")
        if getattr(self, "r8_drv", None) is not None:
            # refcv8 drivable critic: the feature from the model's OWN 10 cm map head, DETACHED (vision only); the
            # term w * logsigmoid(logit) with w zero-init -- step 0 is unchanged
            _pl = (out.get("perception") or {}).get("map_hires_logits")
            if self.r8_drv.n_feats != r8c.DRV_FEATS:        # refcv9 C8 W-MAP-1: the BANDED read (P(drv), drv_sdf; `unobs` = no evidence)
                _mbd = (out.get("perception") or {}).get("map_banded")
                if _mbd is None:
                    raise ValueError("[refcv9] the banded drivable critic is built but no `map_banded` reached E9 (--r9-map-banded)")
                from tanitad.models import plan_wires_r9 as _pw
                _dfeat = _pw.critic_feature_banded(fan, _mbd)
            elif _pl is None:
                raise ValueError("[refcv8] the drivable critic is built but no 10 cm map logits reached E9 "
                                 "(--map-hires on is required)")
            else:
                _dfeat = r8c.drivable_feature(fan, _pl)
            _dlog, _dterm = self.r8_drv(_dfeat, fan)
            blended = blended + _dterm
            out["r8_drv_logit"], out["r8_drv_feat"] = _dlog, _dfeat
        # ⭐ refcv10 R10-SCR: the per-term PDM heads' aggregate is the rank key at INFERENCE only (training: `blended` is returned
        # UNCHANGED, the same object). No heads built (A1X-C): `out` has no `r10_term_logits` and this is the identity.
        blended = _r10s.selection_override(out, blended, self.training)
        rank, e9_tele = e9_rank(blended, out)
        out.update(e9_tele)
        idx = rank.argmax(dim=1)
        traj = fan[torch.arange(b, device=fan.device), idx]
        if self.r9_prog is not None:
            # ⭐ refcv9 R9-PF: the PATH is the selection's; the SPEED is the clean-split head's decision profile.
            # Before the clamp, so the fed ceiling stays the last word.
            traj = self._r9_forward(out, cache, traj, v_max_ms, v_max_valid, _r9_win)
        if bool(getattr(self.cfg, "plan_vmax_clamp", False)) and not self.training:
            # ⛔ v7F R1 EQUIVALENT. The argmax filter above CHOOSES; this CLAMPS. A row with no compliant
            # candidate keeps its whole fan (counted in `e9_ceil_dead_frac`), so without this the emitted plan
            # can exceed the fed ceiling there. Non-binding rows are returned bit-identical.
            _pl = cache.get("plan_v_lim_ms")
            if _pl is None:
                raise ValueError("[refcv8] plan_vmax_clamp is on but the scene hook exported no limit "
                                 "(`plan_v_lim_ms`): the clamp would silently not run.")
            _dec = self.core.decoder
            out["traj_precap"] = traj
            traj, _cd = v6sel.cap_plan_to_limit(
                traj, _pl, horizons=_dec.anchor_horizons, tick_s=_dec.anchor_dt, v0=v0,
                brake_ms2=float(_dec.sel.accel_max))
            out.update(_cd)
        out.update(cache)
        out.update(tele)
        out["traj_base"], out["sel_idx_base"] = out["traj"], out["sel_idx"]
        out["traj"], out["sel_idx"] = traj, idx
        out["wp_seq"] = traj
        out["sel_score_v3"] = blended
        out["goal_point_tac"] = _g2_live
        if g2 is not _g2_live:
            out["r10_goal2s_fed"] = g2                            # refcv10 F5: what E9 actually read (R10-F)
        out["goal_dist"] = sc["goal_dist"]
        if "goal_point_free" in sc:        # E-AG2-style free-decode control
            out["goal_point_free"] = sc["goal_point_free"]
        if self.refcv7_wta is not None:
            self._refcv7_forward(out, v0, nav_cmd)
        return out

    # ------------------------------------------------------------------
    # refcv7 — WTA proposals, the disentangled scorer, scorer selection
    # ------------------------------------------------------------------
    def _refcv7_forward(self, out: dict, v0: Tensor | None,
                        nav_cmd: Tensor | None) -> None:
        """Adds ``r7_*`` keys and, under ``refcv7_select``, REPLACES the deployed
        pick ``out["traj"]`` (the refcv6 pick survives as ``out["traj_v3"]``).

        Candidates = the anchor fan (``anchor_traj``) plus the 64 WTA proposals,
        DETACHED: the scorer can neither see the generators' latents nor train
        them (DrivoR's disentanglement). The oracle is NOT called here — it is
        label-side and lives only in the trainer's loss.
        """
        cfg = self.cfg
        if "r7_cond" not in out:
            raise ValueError(
                "[refcv7] ⛔ the scene hook did not fire this forward, so there "
                "is no scene and no condition for the refcv7 heads. The core "
                "must be called with the refcv6 scene hook (agent slots or BEV "
                "tokens present).")
        cond = out["r7_cond"]
        srcs: dict[str, Tensor] = {}
        pads: dict[str, Tensor | None] = {}
        if "agents" in self.refcv7_sources:
            if out.get("r7_agent_tokens") is None:
                raise ValueError("[refcv7] ⛔ built with an agent source but no "
                                 "agent tokens reached this forward")
            srcs["agents"] = out["r7_agent_tokens"]
            pads["agents"] = out.get("r7_agent_pad")
        if "bev" in self.refcv7_sources:
            if out.get("r7_bev_tokens") is None:
                raise ValueError("[refcv7] ⛔ built with a BEV source but no BEV "
                                 "tokens reached this forward (attach the "
                                 "perception branch)")
            srcs["bev"] = out["r7_bev_tokens"]
            pads["bev"] = out.get("r7_bev_pad")
        f16 = out.get("fmap_s16")
        if f16 is None:
            raise ValueError("[refcv7] ⛔ no stride-16 map (`fmap_s16`) — the "
                             "image tokens need the timm trunk")
        pool = int(cfg.refcv7_img_pool)
        if pool > 1:
            f16 = F.avg_pool2d(f16, pool, ceil_mode=True)
        srcs["img"] = f16.flatten(2).transpose(1, 2)            # [B, P, C]
        wta = self.refcv7_wta(srcs, cond, pads)                 # [B, Q, S, 2]
        fan = out["anchor_traj"]                                # [B, N, S, 2]
        b, n = fan.shape[0], fan.shape[1]
        cands = torch.cat([fan.detach(), wta.detach().to(fan.dtype)], dim=1)
        if v0 is None:
            v0v = torch.zeros(b, device=fan.device, dtype=fan.dtype)
        else:
            v0v = v0.reshape(-1).to(fan.dtype)
        mem = self.refcv7_scorer.encode_scene(srcs, pads)
        logits = self.refcv7_scorer.score(mem, cands, v0v, cond)
        out.update(r7_wta=wta, r7_candidates=cands, r7_logits=logits,
                   r7_mem=mem, r7_srcs=srcs, r7_pads=pads, r7_n_fan=n,
                   r7_v0=v0v)
        # ---- selection ---------------------------------------------------
        probs = {k: torch.sigmoid(v.float()) for k, v in logits.items()}
        if nav_cmd is not None:
            nav = nav_cmd.reshape(-1).long()
            informative = ((nav == refc.NAV_COMMANDS.index("left"))
                           | (nav == refc.NAV_COMMANDS.index("right")))
        else:
            informative = torch.zeros(b, dtype=torch.bool, device=fan.device)
        agg = r7o.aggregate(probs, {"ttc": cfg.refcv7_w_ttc,
                                    "ep": cfg.refcv7_w_ep,
                                    "comf": cfg.refcv7_w_comf},
                            nav_informative=informative)
        keep = torch.ones_like(agg, dtype=torch.bool)
        if "reach_keep" in out:
            keep[:, :n] = out["reach_keep"]
        # the fed set speed is a HARD ceiling on the pick (the PI's obedience
        # test); an unknown ceiling is +inf and the mask is inert there
        v_lim = out.get("r7_v_lim")
        if v_lim is not None:
            slot_t = torch.tensor([h * 0.1 for h in V3_HORIZONS],
                                  device=fan.device, dtype=torch.float32)
            kin = r7o.path_kinematics(
                cands.float(), slot_t,
                v0v.float()[:, None].expand(b, cands.shape[1]))
            vmax = kin["v"].amax(dim=-1)
            lim = v_lim.to(vmax)[:, None] + float(cfg.refcv7_speed_margin_ms)
            keep = keep & (vmax <= lim)
        rank = agg.masked_fill(~keep, float("-inf"))
        # a row where every candidate is masked keeps the unmasked argmax (and
        # is COUNTED in `r7_dead_rows`) rather than returning an arbitrary index
        dead = ~keep.any(dim=1)
        rank = torch.where(dead[:, None], agg, rank)
        idx = rank.argmax(dim=1)
        pick = cands[torch.arange(b, device=fan.device), idx]
        out["r7_score"] = agg
        out["r7_sel_idx"] = idx
        out["r7_pick_is_wta"] = idx >= n
        out["r7_dead_rows"] = dead.float().mean()
        out["r7_pick_wta_frac"] = (idx >= n).float().mean()
        out["traj_r7"] = pick
        # ---- TOAD test-time search (eval only) ---------------------------
        if bool(cfg.refcv7_toad) and not self.training:
            def _reward(xy: Tensor) -> Tensor:
                lg = self.refcv7_scorer.score(mem, xy, v0v, cond)
                pr = {k: torch.sigmoid(v.float()) for k, v in lg.items()}
                return r7o.aggregate(pr, {"ttc": cfg.refcv7_w_ttc,
                                          "ep": cfg.refcv7_w_ep,
                                          "comf": cfg.refcv7_w_comf},
                                     nav_informative=informative)

            u_base, fit_rms = r7t.fit_slot_controls(
                pick.float(), v0v.float(), tuple(V3_HORIZONS),
                steps=int(cfg.refcv7_toad_fit_steps))
            # the other candidates' controls set the search spread; a finite
            # difference is enough for a STD and costs no optimisation
            _kin = r7o.path_kinematics(
                cands.float(), torch.tensor([h * 0.1 for h in V3_HORIZONS],
                                            device=fan.device, dtype=torch.float32),
                v0v.float()[:, None].expand(b, cands.shape[1]))
            _u_prop = torch.stack(
                [_kin["a_lon"], _kin["yaw_rate"] / _kin["v"].clamp_min(0.5)], dim=-1)
            _t = r7t.toad_search(
                _reward, u_base, v0v.float(), tuple(V3_HORIZONS),
                u_proposals=_u_prop,
                cfg=r7t.ToadConfig(iters=int(cfg.refcv7_toad_iters),
                                   samples=int(cfg.refcv7_toad_samples)),
                seed=int(cfg.refcv7_toad_seed))
            # ⛔⛔ THE GUARANTEE IS AGAINST THE **ACTUAL** PICK, NOT THE ROLLED ONE.
            # `toad_search` compares its result with `roll(u_base)`, and that is the
            # pick only when the inversion is exact. MEASURED while wiring this: on an
            # UNTRAINED model the fit residual is ~1.97 m, because a free-form
            # proposal need not be rollable by the unicycle at all. So the last word
            # is a reward comparison against the trajectory actually selected, and
            # the residual is emitted every step rather than assumed small.
            _cmp = torch.stack([_t["xy"].to(pick.dtype), pick], dim=1)   # [B, 2, S, 2]
            _cmp_r = _reward(_cmp)
            _take = _cmp_r[:, 0] >= _cmp_r[:, 1]
            out["traj_toad"] = torch.where(_take[:, None, None], _cmp[:, 0], _cmp[:, 1])
            out["r7_toad_reward"] = torch.maximum(_cmp_r[:, 0], _cmp_r[:, 1])
            out["r7_toad_base_reward"] = _cmp_r[:, 1]
            out["r7_toad_took_search"] = _take
            out["r7_toad_took_frac"] = _take.float().mean()
            out["r7_toad_fit_rms_m"] = fit_rms.mean()
            pick = out["traj_toad"]
            out["traj_r7"] = pick
        if bool(cfg.refcv7_select):
            out["traj_v3"], out["sel_idx_v3"] = out["traj"], out["sel_idx"]
            out["traj"] = pick
            out["wp_seq"] = pick

    def _tau_slot_2s(self) -> int:
        """Index of the 2 s tau in goal_tau_steps (fails loudly if absent —
        the seam slot is load-bearing for the measured admission)."""
        try:
            return self.cfg.goal_tau_steps.index(20)
        except ValueError as e:
            raise ValueError("goal_tau_steps must contain 20 (= 2.0 s): the "
                             "selection admission curve is measured at the "
                             "2 s endpoint") from e


# ============================================================================
# The pinning instruments (C122: derive the delta; C115: prove sensitivity)
# ============================================================================

def _leaf_diffs(a, b, prefix: str = "") -> dict:
    out = {}
    for f in fields(a):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        name = f"{prefix}{f.name}"
        if is_dataclass(va) and is_dataclass(vb) and type(va) is type(vb):
            out.update(_leaf_diffs(va, vb, prefix=name + "."))
        elif va != vb:
            out[name] = (va, vb)
    return out


def config_delta(a: RefCV3Config, b: RefCV3Config) -> dict:
    """EVERY differing leaf field between two v3 configs, derived by walking
    the dataclasses — never asserted in prose. The dominance experiment's
    'everything else identical' is ``test_dominance_delta_is_pinned`` asserting
    this returns EXACTLY the registered lever set (C122's rule)."""
    if type(a) is not type(b):
        raise TypeError(f"config_delta compares like with like, got "
                        f"{type(a).__name__} vs {type(b).__name__}")
    return _leaf_diffs(a, b)


def param_breakdown_v3(model: RefCV3Model) -> dict[str, int]:
    """MEASURED per-module parameter costs (the capacity ledger the prereg
    pins). ``core`` is the unmodified RefCModel total; hierarchy lines are the
    cascade's own modules; sums to ``total`` exactly."""
    cnt = lambda m: sum(p.numel() for p in m.parameters())      # noqa: E731
    out = {"core": cnt(model.core)}
    if model.cfg.hier:
        out.update({
            "phi_tac": cnt(model.phi_tac),
            "str_goal_head": cnt(model.str_goal_head),
            "gstr_cond": cnt(model.gstr_embed) + cnt(model.gstr_film),
            "tac_heads": cnt(model.lat_head_tac) + cnt(model.lon_head_tac)
            + cnt(model.tac_goal_head),
            "tac_latent_proj": cnt(model.tac_latent_proj),
            "scorer": cnt(model.scorer) + model.goal_gate.numel(),
        })
        # ⭐ E11' ego injection — accounted EXPLICITLY, for the same reason E13
        # is: `test_param_breakdown_smoke_sums` asserts the lines sum to the
        # total, so an unaccounted module is a TEST FAILURE rather than a
        # silent capacity confound inside the exact claim v4 exists to test.
        if getattr(model, "ego_inj", None) is not None:
            out["ego_inject"] = (cnt(model.ego_inj) + cnt(model.ego_to_tac)
                                 + cnt(model.ego_to_str))
        # ⭐ E13 nav injection — accounted EXPLICITLY. Caught by
        # `test_param_breakdown_smoke_sums`, whose sum-equals-total assertion
        # fired the moment these parameters existed but had no ledger line: a
        # capacity ledger that silently under-reports is worse than none,
        # because the prereg quotes it as the arm's cost.
        if model.nav_inj is not None:
            out["nav_inject"] = (cnt(model.nav_inj) + cnt(model.nav_to_tac)
                                 + cnt(model.nav_to_str))
            # E13b rides the same ledger line's rule: parameters that exist
            # and are not accounted break `test_param_breakdown_smoke_sums`.
            if getattr(model, "nav_arg_proj", None) is not None:
                out["nav_inject"] += cnt(model.nav_arg_proj)
        # ⭐ D-TACGOAL-1 — the 22-token goal-SET head, accounted EXPLICITLY and
        # SEPARATELY from `tac_heads`. ⚠️ It is deliberately its own line: the
        # prereg quotes this ledger as the arm's capacity cost, and the arm's
        # whole question is what the goal-SET head buys, so folding it into the
        # ACTION heads' line would hide exactly the number being tested.
        # ⛔ `test_param_breakdown_smoke_sums` fired the moment these parameters
        # existed without a line — as it did for E11' and E13 before them — and
        # that is the check working, not a nuisance.
        if getattr(model, "tac_goal_tok_head", None) is not None:
            out["tac_goal_tok_head"] = cnt(model.tac_goal_tok_head)
        # ⭐ E16 — the max-speed conditioner, on its own ledger line and read
        # off the BUILT OBJECT (never by re-deriving `cfg.max_speed_input`).
        # ⛔ THIS LINE IS THE ROLLABILITY CONTRACT. D-ROLL-1: parameters that
        # exist and are not accounted make every banked checkpoint unrollable,
        # because `refcv3_arm.cross_check_config` compares the recorded ledger
        # against a rebuild key-for-key and correctly refuses a mismatch.
        # `test_param_breakdown_smoke_sums` fires the moment they are missing.
        if getattr(model, "max_speed_cond", None) is not None:
            out["max_speed_inject"] = cnt(model.max_speed_cond)
        # ⭐ refcv6 §4 — the behaviour decoder and its selection gate, on TWO
        # separate ledger lines and read off the BUILT OBJECTS. Separate,
        # because the arm's question splits the same way: what the DECODER
        # learns is one thing, what feeding it into SELECTION buys is another,
        # and a single line would hide whichever of the two is being tested.
        # ⛔ Same rollability contract as the line above: parameters that exist
        # and are not accounted make every banked checkpoint unrollable through
        # `refcv3_arm.cross_check_config`.
        if getattr(model, "tac_decoder_v6", None) is not None:
            out["tac_decoder_v6"] = cnt(model.tac_decoder_v6)
            out["tac_behaviour_gate_v6"] = cnt(model.tac_behaviour_gate_v6)
        # ⭐ refcv7 — two lines, for the same reason refcv6 splits its two: the
        # PROPOSAL head and the SCORER answer different questions. ⛔ Same
        # rollability contract: `refcv3_arm.cross_check_config` compares this
        # ledger key-for-key against a rebuild.
        if getattr(model, "refcv7_wta", None) is not None:
            out["refcv7_wta"] = cnt(model.refcv7_wta)
            out["refcv7_scorer"] = cnt(model.refcv7_scorer)
        # ⭐ refcv10 L8-A: the goal-point head, on its own line (built only by `r10_attach`; the per-layer modulation and the
        # selection scalar live in `core.decoder` and are inside the `core` line). OFF: no key, the tip's ledger.
        if getattr(model, "r10_tgp", None) is not None:
            out["r10_tgp"] = cnt(model.r10_tgp)
        # ⚠️ `max_speed_1h_v6` is deliberately ABSENT from this ledger and that
        # is not an omission: `MaxSpeedOneHotEncoder` has ZERO parameters (the
        # one-hot is embedded by whichever consumer reads it, so one encoding
        # reaches every consumer). A zero line would suggest a module whose cost
        # might change; there is none to change.
    out["total"] = cnt(model)
    return out


#: ⛔ THE REASON, quoted once so the stamp and the guard cannot drift apart.
#: `refc_tactical.derive_man5_logprobs` is DEFINED on [B, 3] x [B, 3] and indexes
#: the LAT_/LON_ constants POSITIONALLY, so an 8-wide v7 head fed to it does not
#: raise — it silently reads the WRONG classes (D-REFCV4-DEFECTA1). The guard in
#: `_hook` therefore calls it ONLY under `kin3`.
H19_DROP_REASON = ("tac_vocab_version={v!r}: derive_man5_logprobs is a "
                   "[B,3]x[B,3] POSITIONAL contract and cannot read a "
                   "{w}-wide head (D-REFCV4-DEFECTA1)")


def h19_prior_stamp(model: RefCV3Model) -> dict[str, object]:
    """⭐⭐ WHAT FED THE H19 ANCHOR PRIOR ON THIS BUILD — the record a run must
    carry so a v7.0 arm is distinguishable from a kin3 one on this axis.

    ⛔ THE DEFECT THIS EXISTS FOR. ``_hook`` sets ``man5 = None`` under any
    non-``kin3`` tactical vocabulary. It is GUARDED, so it never errors, and
    nothing downstream complains — ``refc.py``'s ``reweight = maneuver_logits if
    maneuver_logits is not None else man_logits`` quietly substitutes the CORE's
    own aux head. The prior stays live; the TACTICAL BRAIN stops reaching it;
    and until this function existed no artifact said so.

    ⭐ WHAT IS AND IS NOT LOST — MEASURED 2026-09-06, CPU smoke rung, zero GPU
    (``Research/2026-09-06-h19-prior/raw/h19_blast_radius.py``). Perturbing ONLY
    ``lat_head_tac``/``lon_head_tac`` and reading the tensors the DECODER
    receives:

    ==========================  ==================  ==================
    moved by the z_tac heads?   ``kin3``            ``v7.0``
    ==========================  ==================  ==================
    decoder maneuver_logits     MOVED  24.4632      **UNCHANGED 0.0**
    decoder lat_prior (D-TAC1)  MOVED  21.8972      **UNCHANGED 0.0**
    anchor_logits               MOVED  18.0365      **UNCHANGED 0.0**
    ==========================  ==================  ==================

    ⇒ ⛔ **"H19 is dropped" is the WRONG headline and this function must not
    imply it.** The decoder receives a valid ``maneuver_logits [B, 5]`` under
    BOTH vocabularies. What is dropped is the TACTICAL feed, and the loss is an
    EXACT ZERO rather than a degradation: under ``v7.0`` the 8-wide v7 action
    heads are trained by CE and have **no inference-time influence on the
    trajectory decoder at all** — they reach it only through E7
    (``target_latent``) and E9 (goal selection), never through the anchor prior.

    ⚠️ AND IT IS THREE PRIORS, NOT ONE. Under ``kin3`` the hook's 5-way is also
    inverted back into ``lat_prior``/``lon_prior`` (``refc.py``'s
    ``invert_man5`` branch), so the tactical brain drives the D-TAC1 grafts too.
    A stamp naming only "the H19 lateral prior" would under-report the seam.

    ⭐ ONE PREDICATE, ONE CONSUMER — the rule ``RefCV3Config`` states for
    ``tac_goal_tok_head`` and ``param_breakdown_v3`` implements: every field
    below is read off the BUILT OBJECT (``model.tac_vocab_version``, the
    decoder's actual graft modules), never re-derived from a config condition
    that is free to drift from the constructor.

    Keys — ``h19_prior`` is the ``applied | dropped(reason) | n/a(reason)``
    field, ``h19_prior_source`` names what DOES feed the prior (so the record
    can never be misread as "the prior is off"), and ``h19_graft`` names the
    module that carries it.
    """
    core = model.core
    dec = getattr(core, "decoder", None)
    # The graft that carries H19, read off the built decoder. D-TAC1 splits the
    # one rank-5 graft into two rank-3 grafts, and `lat_to_anchor` is the one
    # that "inherits the LIVE H19 role" (refc.py) — so a factored build has
    # `maneuver_to_anchor is None` and H19 is emphatically still live.
    if dec is None:
        graft = "unknown(no decoder)"
    elif getattr(dec, "lat_to_anchor", None) is not None:
        graft = "lat_to_anchor+lon_to_anchor(factored)"
    elif getattr(dec, "maneuver_to_anchor", None) is not None:
        graft = "maneuver_to_anchor(5way)"
    else:
        graft = "none(graft_maneuver=False)"

    # ⚠️ `self.tac_vocab_version` is assigned inside the HIER construction block
    # (beside the z_tac head sizing), so it does NOT exist on a flat build —
    # found by this function's own flat-arm test, and a miniature of the family
    # this whole stamp is about: an attribute that exists on one arm only. Read
    # the built object where it has one, the config where it does not.
    vv = getattr(model, "tac_vocab_version", None)
    if vv is None:
        vv = getattr(model.cfg, "tac_vocab_version", "kin3")

    if not model.cfg.hier:
        # ⭐ NOT a drop: a flat arm has no tactical brain, so there is no
        # tactical feed to lose. Stamped distinctly so "n/a" can never be read
        # as "dropped" — the two have different remedies.
        return {"h19_prior": "n/a(flat arm: no tactical cascade)",
                "h19_prior_source": "core_aux",
                "h19_graft": graft,
                "h19_tac_vocab_version": vv}

    if vv == "kin3":
        return {"h19_prior": "applied",
                "h19_prior_source": "tactical_z_tac_via_man5",
                "h19_graft": graft,
                "h19_tac_vocab_version": vv}
    width = getattr(getattr(model, "lat_head_tac", None), "out_features", "?")
    return {"h19_prior": "dropped(" + H19_DROP_REASON.format(v=vv, w=width) + ")",
            "h19_prior_source": "core_aux_kin3",
            "h19_graft": graft,
            "h19_tac_vocab_version": vv}


# ============================================================================
# Loss helpers (masked — the parity-preserving 6 s design needs exact-zero
# gradient at invalid slots; pinned by tests)
# ============================================================================

def masked_goal_loss(g_pred: Tensor, g_tgt: Tensor, valid: Tensor) -> Tensor:
    """Smooth-L1 over (x, y, speed) + wrapped-angle L1 over heading, masked.

    ``g_pred``/``g_tgt`` [B, K, 4] in the E4.1 layout; ``valid`` [B, K] bool.
    Invalid rows contribute EXACTLY zero (mask multiplies the summand, so the
    gradient at a masked row is structurally zero, not merely small)."""
    if g_pred.shape != g_tgt.shape or g_pred.shape[:2] != valid.shape:
        raise ValueError(f"shape mismatch: {tuple(g_pred.shape)} vs "
                         f"{tuple(g_tgt.shape)} vs {tuple(valid.shape)}")
    m = valid.to(g_pred.dtype)
    xy_sp = F.smooth_l1_loss(g_pred[..., [0, 1, 3]], g_tgt[..., [0, 1, 3]],
                             reduction="none").sum(-1)
    hd = tac.wrap_to_pi(g_pred[..., 2] - g_tgt[..., 2]).abs()
    return ((xy_sp + hd) * m).sum() / m.sum().clamp_min(1.0)


def strategic_goal_loss(g_str: Tensor, bearing_tgt: Tensor, dist_tgt: Tensor,
                        valid: Tensor) -> Tensor:
    """Cosine bearing loss + L1 dist_pref, masked by route validity.

    ``g_str`` [B, 3] (unit bearing + tanh dist_pref, the model's own output
    layout); targets from ``refc.RefCModel.goal_targets`` (the leak-guarded LAN
    label — TRAIN ONLY, E12). The dist_pref half carries the DECLARED speed
    confound (REFC_V3_DESIGN §4.4) — separate terms, so it can be ablated."""
    m = valid.to(g_str.dtype)
    cos = (g_str[:, :2] * bearing_tgt).sum(-1)                   # [-1, 1]
    l_bear = ((1.0 - cos) * m).sum() / m.sum().clamp_min(1.0)
    l_dist = ((g_str[:, 2] - dist_tgt).abs() * m).sum() / m.sum().clamp_min(1.0)
    return l_bear + l_dist


def selection_ce(blended: Tensor, fan_err: Tensor,
                 reach_keep: Tensor | None = None) -> Tensor:
    """CE for the blended selection score, normalised over EXACTLY the survivor
    set the argmax ranks over, target = best candidate IN that set (the S1c
    lesson: a full-fan softmax on a ~27 % problem is dominated by candidates no
    selector ever picks). ``fan_err`` [B, N] per-candidate error (masked slots
    already excluded upstream)."""
    if reach_keep is not None:
        blended = blended.masked_fill(~reach_keep, float("-inf"))
        fan_err = fan_err.masked_fill(~reach_keep, float("inf"))
    tgt = fan_err.argmin(dim=1)
    return F.cross_entropy(blended, tgt)


# ============================================================================
# The C115 gate — hierarchy is PROVEN, never asserted
# ============================================================================

@torch.no_grad()
def _freeze_history(frames: Tensor) -> Tensor:
    """[B, W, ...] -> the same window with every non-last frame replaced by the
    last (C115's probe: a window with ZERO temporal information)."""
    fz = frames.clone()
    fz[:, :-1] = frames[:, -1:].expand_as(frames[:, :-1])
    return fz


def freeze_history_report(model: RefCV3Model, frames: Tensor,
                          v0: Tensor | None = None) -> dict:
    """The pre-registered sensitivity gate (PREREG §6.4). Two mechanisms:

    1. INTERVENTION: freeze-history vs true window — z_tac / g_tac / g_str must
       MOVE (relative L2). ``pooled`` is the built-in NEGATIVE control: it is a
       last-frame function BY CONSTRUCTION, so it must be BIT-IDENTICAL — a
       probe that reports pooled moving is broken, not a finding.
    2. GRADIENT: d(random-projection of z_tac)/d(frame_t) per history slot —
       through a RANDOM PROJECTION, never ``.sum()`` (C116: LayerNorm makes the
       sum's gradient identically zero and the probe confirms C115 harder than
       the truth).

    Returns the numbers + verdicts; the caller (test / preflight) asserts.
    A FAIL here voids the dominance experiment (OUTCOME V), it does not score
    an arm.
    """
    if not model.cfg.hier:
        raise ValueError("freeze_history_report probes the H arm's cascade")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            o_true = model(frames, v0=v0)
            o_frozen = model(_freeze_history(frames), v0=v0)

        def rel(a: Tensor, b: Tensor) -> float:
            return float((a - b).norm() / a.norm().clamp_min(1e-9))

        report = {
            "z_tac_rel_move": rel(o_true["z_tac"], o_frozen["z_tac"]),
            "g_tac_rel_move": rel(o_true["g_tac"], o_frozen["g_tac"]),
            "g_str_rel_move": rel(o_true["g_str"], o_frozen["g_str"]),
            "pooled_rel_move": rel(o_true["pooled"], o_frozen["pooled"]),
        }
        # gradient mechanism (random projection — C116 instrument hazard)
        f = frames.clone().requires_grad_(True)
        cache: dict = {}
        _ = model.core(f, v0=v0, hierarchy_hook=model._hook(cache))
        z = cache["z_tac"]
        g = torch.Generator(device="cpu").manual_seed(0)
        proj = torch.randn(z.shape[-1], generator=g).to(z.device, z.dtype)
        (z @ proj).sum().backward()
        with torch.no_grad():
            per_frame = f.grad.reshape(f.shape[0], f.shape[1], -1).norm(dim=-1)
            gm = per_frame.mean(dim=0)                        # [W]
        report["grad_per_frame"] = [round(float(x), 8) for x in gm]
        report["history_grad_nonzero"] = bool((gm[:-1] > 0).all())
        report["pass"] = (report["z_tac_rel_move"] > 1e-6
                          and report["pooled_rel_move"] == 0.0
                          and report["history_grad_nonzero"])
        return report
    finally:
        if was_training:
            model.train()
