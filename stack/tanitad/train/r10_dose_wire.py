"""refcv10 P4 part 2 -- the trainer wiring of the GENERAL share-dose controller (``tanitad/refs/refcv10_dose.py``, ``ShareDoseController``).

PLAN P4 ("give the backbone back to planning"): the agent / box3d / auxiliary terms pay for most of the trunk update and the plan term for ~0.03 %. This
module attaches ONE controller to N named loss terms and holds each term's PROJECTION SHARE of the ``core.encoder.`` trunk gradient inside a band by
re-solving that term's weight (the K2DC / R10-BEV closed form) every ``--r10-dose-every`` steps.

OFF (``--r10-dose-terms`` unset, the default) builds nothing, adds no checkpoint key, no row, no probe, no model attribute: the step is the one without this
module, bit for bit. ``map_dose_ctl.py`` / ``bev_dose_ctl.py`` / ``refcv10_dose.py`` are untouched; the two earlier controllers keep working when this one is
unset, and a term is NEVER given two controllers (``map_hires`` with ``--map-hires-share-target`` and ``r10_bev_sem`` with ``--r10-bev-share-target`` are REFUSED
at parse time).

Flags (all default OFF)
    --r10-dose-terms      comma list of the terms to dose: traj, agent, box3d, map_hires, tac_v6, r10_bev_sem, r10_wps (unset = OFF)
    --r10-dose-band       LO,HI  the share band, 0 < LO <= HI < 1 (default 0.05,0.15; a term inside it is HELD, outside it is re-solved to the midpoint)
    --r10-dose-every      the controller fires on rows that are multiples of this (>= 1, a multiple of --log-every, <= --steps)
    --r10-dose-w-hi       the per-term MAX weight: a bare number (all terms) or ``name=value,...`` (unnamed terms: 100). ``traj`` MUST be named: the plan share is
                          ~0.03 % at weight 1 and the controller would otherwise raise it to the generic cap -- the cap is a decision, not a default.
    --r10-dose-damping    (0, 1] log-weight step shrink for the Jacobi interaction of several terms (default 1.0 = take the solved weight)

Term -> weight attribute (the model attribute the LOSS multiplies by, read every step): agent ``_w_agent``, box3d ``_w_box3d``, map_hires ``_w_map_hires``,
tac_v6 ``_w_tac_v6``, r10_bev_sem ``_w_r10_bev_sem``, r10_wps ``_w_r10_wps`` -- and traj ``_w_traj`` (new: ``compute_losses_v3`` multiplies the trajectory loss by
``getattr(model, "_w_traj", TRAJ_WEIGHT)``, so a run that does not dose traj reads the constant, bit for bit).

Hops (the same three the K2DC / R10-BEV trainer step calls; pinned in tests/test_r10_dose_wire.py)
  1 ``probe_before_forward`` (before the training forward; bf16 trunk only: an fp32 REPLAY of the step, prefix ``dosep_``)
  2 ``read_after_losses`` (after the losses, BEFORE the backward: the reading and the decision -> ``dose_<term>_{share,w_before,w,target,clamped,held}``)
  3 ``apply_weight`` (AFTER the backward: every dosed term's weight attribute := the controller's weight, so it acts from the NEXT step)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from tanitad.refs import refcv10_dose as _d

__all__ = ["TERMS", "WEIGHT_ATTR", "FLAGS", "DEFAULTS", "FLAG_NAMES", "PROBE_PREFIX", "ROW_PREFIX", "STATE_KEY", "MODEL_ATTR", "W_LO", "W_HI_DEFAULT", "GROUP",
           "is_on", "parse_terms", "parse_band", "parse_w_hi", "initial_weights", "pin_args", "controller_for", "ckpt_extra", "resume_guard", "groups_for",
           "sync_weights", "probe_before_forward", "read_after_losses", "apply_weight", "dvb_check", "register_dvb_levers", "add_arguments", "reading_rows"]

TERMS = ("traj", "agent", "box3d", "map_hires", "tac_v6", "r10_bev_sem", "r10_wps")
WEIGHT_ATTR = {"traj": "_w_traj", "agent": "_w_agent", "box3d": "_w_box3d", "map_hires": "_w_map_hires", "tac_v6": "_w_tac_v6",
               "r10_bev_sem": "_w_r10_bev_sem", "r10_wps": "_w_r10_wps"}
ARGV_WEIGHT = {"agent": "w_agent", "box3d": "w_box3d", "map_hires": "w_map_hires", "tac_v6": "w_tac_v6", "r10_bev_sem": "w_r10_bev_sem", "r10_wps": "w_r10_wps"}
ENABLE_FLAG = {"r10_bev_sem": "r10_bev_sem", "r10_wps": "r10_wps"}            # the switch that BUILDS the term (the others are built by their weight being > 0)
PROBE_PREFIX = "dosep_"
ROW_PREFIX = "dose_"
STATE_KEY = _d.STATE_KEY
MODEL_ATTR = "_r10_dose_ctl"
GROUP = "trunk"
W_LO = 0.01
W_HI_DEFAULT = 100.0
FLAGS = ("r10_dose_terms", "r10_dose_band", "r10_dose_every", "r10_dose_w_hi", "r10_dose_damping")
FLAG_NAMES = tuple("--" + f.replace("_", "-") for f in FLAGS)
DEFAULTS = {"r10_dose_terms": None, "r10_dose_band": "0.05,0.15", "r10_dose_every": 250, "r10_dose_w_hi": None, "r10_dose_damping": 1.0}


def add_arguments(g) -> None:
    """The five flags, added to an argparse GROUP (the trainer passes its gradient-share group ``g8``). Default terms None = OFF."""
    g.add_argument("--r10-dose-terms", type=str, default=None,
                   help="refcv10 P4 dose: comma list of the loss terms whose share of the trunk gradient is held in --r10-dose-band by re-solving each term's "
                        "weight every --r10-dose-every steps (tanitad/train/r10_dose_wire.py): traj, agent, box3d, map_hires, tac_v6, r10_bev_sem, r10_wps. "
                        "Default None = OFF (the fixed weights, nothing built). Each term's own --w-* is then its INITIAL weight.")
    g.add_argument("--r10-dose-band", type=str, default="0.05,0.15",
                   help="refcv10 P4 dose: LO,HI the share band (0 < LO <= HI < 1). A term inside it is held; outside it is re-solved to the midpoint.")
    g.add_argument("--r10-dose-every", type=int, default=250,
                   help="refcv10 P4 dose: the controller fires on rows that are multiples of this many steps (>= 1, a multiple of --log-every, <= --steps).")
    g.add_argument("--r10-dose-w-hi", type=str, default=None,
                   help="refcv10 P4 dose: the per-term MAX weight: a bare number (every dosed term) or name=value,... (unnamed terms: 100). `traj` MUST be named "
                        "(the plan share needs a deliberate cap). The MIN weight is 0.01; every initial weight must lie inside.")
    g.add_argument("--r10-dose-damping", type=float, default=1.0,
                   help="refcv10 P4 dose: (0, 1] -- shrinks every re-solve step in log-weight space (the terms are updated together, each assuming the others fixed); "
                        "1.0 = take the solved weight exactly.")


def is_on(args) -> bool:
    return getattr(args, "r10_dose_terms", None) not in (None, "")


def parse_terms(spec) -> Tuple[str, ...]:
    items = [x.strip() for x in str(spec).split(",")]
    items = [x for x in items if x]
    if not items:
        raise ValueError("--r10-dose-terms names no term")
    bad = [x for x in items if x not in TERMS]
    if bad:
        raise ValueError(f"--r10-dose-terms {bad} are not in {TERMS}")
    if len(set(items)) != len(items):
        raise ValueError(f"--r10-dose-terms {items} repeats a term")
    return tuple(t for t in TERMS if t in items)


def parse_band(spec) -> Tuple[float, float]:
    try:
        lo, hi = (float(x) for x in str(spec).split(","))
    except ValueError:
        raise ValueError(f"--r10-dose-band {spec!r} is not LO,HI") from None
    if not (0.0 < lo <= hi < 1.0):
        raise ValueError(f"--r10-dose-band [{lo}, {hi}] needs 0 < LO <= HI < 1")
    return lo, hi


def parse_w_hi(spec, terms) -> Tuple[Dict[str, float], frozenset]:
    """-> ({term: max weight}, the set of terms the spec NAMED). A bare number names every term."""
    hi = {t: W_HI_DEFAULT for t in terms}
    if spec in (None, ""):
        return hi, frozenset()
    s = str(spec).strip()
    named = set()
    try:
        if "=" not in s:
            v = float(s)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{v}")
            return {t: v for t in terms}, frozenset(terms)
        for part in s.split(","):
            k, v = part.split("=")
            k, v = k.strip(), float(v)
            if k not in terms:
                raise ValueError(f"{k!r} is not one of the dosed terms {tuple(terms)}")
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{k}={v}")
            hi[k] = v
            named.add(k)
    except ValueError as e:
        raise ValueError(f"--r10-dose-w-hi {spec!r}: {e}") from None
    return hi, frozenset(named)


def initial_weights(args, terms, traj_weight: float) -> Dict[str, float]:
    return {t: (float(traj_weight) if t == "traj" else float(getattr(args, ARGV_WEIGHT[t], 0.0) or 0.0)) for t in terms}


def pin_args(args, traj_weight: float = 1.0) -> None:
    """``SystemExit`` unless the declaration is coherent. OFF with any other flag away from its default is refused too: a declared controller that is not
    built is the defect class the launch gate exists for."""
    if not is_on(args):
        stray = [f for f in FLAGS[1:] if getattr(args, f, DEFAULTS[f]) != DEFAULTS[f]]
        if getattr(args, "r10_dose_terms", None) == "":
            stray.insert(0, "r10_dose_terms")
        if stray:
            raise SystemExit("[r10-dose] ⛔ --%s set but --r10-dose-terms is unset: the controller would be declared in argv and never built."
                             % "/--".join(s.replace("_", "-") for s in stray))
        return
    try:
        terms = parse_terms(args.r10_dose_terms)
        lo, hi = parse_band(args.r10_dose_band)
        w_hi, named = parse_w_hi(args.r10_dose_w_hi, terms)
    except ValueError as e:
        raise SystemExit(f"[r10-dose] ⛔ {e}")
    every = int(args.r10_dose_every)
    if every < 1:
        raise SystemExit(f"[r10-dose] ⛔ --r10-dose-every {every} must be >= 1.")
    log_every = max(1, int(getattr(args, "log_every", 50) or 50))
    if every % log_every != 0:
        raise SystemExit(f"[r10-dose] ⛔ --r10-dose-every {every} must be a multiple of --log-every {log_every}: the firing's dose_* row would be written on a step the loop does not log.")
    steps = int(getattr(args, "steps", 0) or 0)
    if steps and every > steps:
        raise SystemExit(f"[r10-dose] ⛔ --r10-dose-every {every} > --steps {steps}: the controller would never fire.")
    if "traj" in terms:
        if "traj" not in named:
            raise SystemExit("[r10-dose] ⛔ `traj` is dosed but --r10-dose-w-hi does not NAME it: the plan share is ~0.03 % at weight 1 and the generic cap "
                             f"({W_HI_DEFAULT:g}) would let the controller take the plan weight there. Pass --r10-dose-w-hi traj=<cap> (a deliberate cap).")
        if bool(getattr(args, "r9_perc_rig", False)):
            raise SystemExit("[r10-dose] ⛔ `traj` is dosed on the perception-only rig (--r9-perc-rig): that rig has no planner term, so the dose would be unreachable.")
    from tanitad.train import bev_dose_ctl as _bdc
    from tanitad.train import map_dose_ctl as _mdc
    if "map_hires" in terms and _mdc.is_on(args):
        raise SystemExit("[r10-dose] ⛔ `map_hires` is in --r10-dose-terms AND --map-hires-share-target is set: one term would get two controllers.")
    if "r10_bev_sem" in terms and _bdc.is_on(args):
        raise SystemExit("[r10-dose] ⛔ `r10_bev_sem` is in --r10-dose-terms AND --r10-bev-share-target is set: one term would get two controllers.")
    for t in terms:
        sw = ENABLE_FLAG.get(t)
        if sw is not None and not bool(getattr(args, sw, False)):
            raise SystemExit(f"[r10-dose] ⛔ `{t}` is dosed but --{sw.replace('_', '-')} is off: there is no such term to dose.")
    w0 = initial_weights(args, terms, traj_weight)
    for t in terms:
        if not (w0[t] > 0.0):
            raise SystemExit(f"[r10-dose] ⛔ `{t}` is dosed but its initial weight (--{ARGV_WEIGHT.get(t, 'w-traj').replace('_', '-')}) is {w0[t]:g}: a term at weight 0 is not in the loss, so the dose is unreachable.")
        if not (W_LO <= w0[t] <= w_hi[t]):
            raise SystemExit(f"[r10-dose] ⛔ `{t}`: the initial weight {w0[t]:g} is outside [{W_LO:g}, {w_hi[t]:g}] (--r10-dose-w-hi).")
    try:
        controller_for(args, traj_weight)
    except ValueError as e:
        raise SystemExit(f"[r10-dose] ⛔ {e}")


def controller_for(args, traj_weight: float = 1.0) -> Optional[_d.ShareDoseController]:
    """The controller the argv declares, or ``None`` (OFF). ``pin_args`` has already refused an incoherent argv."""
    if not is_on(args):
        return None
    terms = parse_terms(args.r10_dose_terms)
    lo, hi = parse_band(args.r10_dose_band)
    w_hi, _ = parse_w_hi(args.r10_dose_w_hi, terms)
    w0 = initial_weights(args, terms, traj_weight)
    specs = [_d.TermSpec(t, w0[t], lo=lo, hi=hi, w_lo=W_LO, w_hi=w_hi[t]) for t in terms]
    return _d.ShareDoseController(specs, int(args.r10_dose_every), damping=float(args.r10_dose_damping), prefix=ROW_PREFIX)


def config_stamp(*, k2dc=None, r10_bev=None, r10=None) -> dict:
    """The ``config.json`` block for the dose controllers the trainer BUILT, at build time (each controller's own ``config()``: initial weight,
    band/target, cadence, clamp). ``{}`` when none is built, so a default config.json is unchanged key for key. MM 2026-12-10: R10-WPS's
    config.json carried no record of its controller although the gate proved it built (record gap; the live rows were the only evidence)."""
    got = {k: c for k, c in (("k2dc_map", k2dc), ("r10_bev", r10_bev), ("r10_generic", r10)) if c is not None}
    if not got:
        return {}
    return {"dose_controllers": {k: dict(c.config(), built=True, controller=type(c).__name__) for k, c in got.items()}}


def ckpt_extra(model) -> dict:
    """The key every ``ckpt.pt`` writer adds ({} when OFF: the tip's checkpoint, key for key)."""
    return _d.ckpt_extra(getattr(model, MODEL_ATTR, None))


def resume_guard(state: dict, ctl, *, warm_restart: bool = False) -> None:
    """A resume continues the SAME experiment: ON + a checkpoint without the state REFUSES, except ``warm_restart`` (a head set's own warm restart is in
    force: the checkpoint predates the whole lever, the weights start at the argv's); OFF + a checkpoint carrying it REFUSES; ON + ON restores."""
    if ctl is not None and state.get(STATE_KEY) is None and warm_restart:
        return
    _d.resume_guard(state, ctl)


def groups_for(model, ctl) -> dict:
    """``{"trunk": [params]}``; REFUSES at build time when the trunk is empty on this model (the share cannot be read)."""
    from tanitad.train import grad_share as _gs
    g = _gs.param_groups(model, {GROUP: _gs.GROUP_PREFIXES[GROUP]})
    if not g.get(GROUP):
        raise SystemExit(f"[r10-dose] ⛔ no trainable parameter of the built model lies in the trunk group {_gs.GROUP_PREFIXES[GROUP]}: the share cannot be read.")
    return g


def sync_weights(model, ctl) -> None:
    """Every dosed term's weight attribute := the controller's weight (the build hop, a resume's restored weights, and hop 3)."""
    if ctl is not None:
        for t, w in ctl.weights.items():
            setattr(model, WEIGHT_ATTR[t], float(w))


def probe_before_forward(ctl, model, row_step: int, groups: dict, run_losses, traj_weight: float):
    """HOP 1. Under a bf16 trunk the reading is taken on an fp32 REPLAY of this very step (``prefix=dosep_``, only the dosed terms separated); otherwise ``None``
    and :func:`read_after_losses` measures the step's own graph."""
    if ctl is None or not ctl.due(row_step):
        return None
    from tanitad.train import grad_share as _gs
    if _gs.bf16_levers(model):
        return _gs.fp32_replay(model, run_losses, groups, _gs.weights_of(model, traj_weight), prefix=PROBE_PREFIX, keep=tuple(ctl.specs))
    return None


def _desync(ctl, model) -> list:
    return [(t, WEIGHT_ATTR[t], getattr(model, WEIGHT_ATTR[t], None), w) for t, w in ctl.weights.items()
            if abs(float(getattr(model, WEIGHT_ATTR[t], float("nan"))) - w) > 1e-12]


def read_after_losses(ctl, model, losses: dict, row_step: int, groups: dict, traj_weight: float, replay=None) -> dict:
    """HOP 2 (after the losses, BEFORE the backward): the reading, the decision (updates ``ctl.weights``), the metrics-row keys; ``{}`` when not due. A declared term
    the loss does not carry (or carries detached), or one whose measured share is exactly 0, RAISES :class:`refcv10_dose.UnreachableTermError`."""
    if ctl is None or not ctl.due(row_step):
        return {}
    bad = _desync(ctl, model)
    if bad:
        raise SystemExit(f"[r10-dose] ⛔ model weight attributes {bad} != the controller's weights: the probe would be read at one weight and solved for another.")
    import torch
    if replay is not None:
        p = PROBE_PREFIX + GROUP
        if f"{p}_norm_total" not in replay:
            raise _d.UnreachableTermError(f"the fp32 replay carries no reading ({sorted(replay)[:6]}): the total loss carries no graph")
        rd = _d.Reading(norm={t: replay[f"{p}_norm_{t}"] for t in ctl.specs if f"{p}_norm_{t}" in replay},
                        proj={t: replay[f"{p}_proj_{t}"] for t in ctl.specs if f"{p}_proj_{t}" in replay}, norm_total=float(replay[f"{p}_norm_total"]))
        row = ctl.update(rd)
        row[ctl.prefix + "norm_total"] = rd.norm_total
        return {**replay, **row}
    import time
    t0 = time.perf_counter()
    terms = {t: ctl.weights[t] * losses[t] for t in ctl.specs if t in losses and torch.is_tensor(losses[t])}
    row = ctl.read_and_update(terms, losses["loss"], groups[GROUP], row_step)
    row[PROBE_PREFIX + "measure_s"] = time.perf_counter() - t0                              # the reading's cost (G-LIVE amortises it over the run)
    row[PROBE_PREFIX + "n_passes"] = float(len(terms) + 1)
    return row


def apply_weight(ctl, model, row: dict) -> None:
    """HOP 3 (AFTER the step's backward): the solved weights become the ones the loss multiplies by from the NEXT step. ``row`` empty (no firing) = no-op."""
    if ctl is not None and row:
        sync_weights(model, ctl)


def reading_rows(every: int, steps: int) -> list:
    return list(range(int(every), int(steps) + 1, int(every))) if int(every) > 0 else []


def dvb_check(model, args) -> list:
    """Built controller == argv, for all five flags. OFF: no controller on the model."""
    from tanitad.train.declared_vs_built import Mismatch
    c = getattr(model, MODEL_ATTR, None)
    out = []
    if not is_on(args):
        if c is not None:
            out.append(Mismatch("--r10-dose-terms", None, tuple(c.specs), "model." + MODEL_ATTR, "a controller is built but argv declares none"))
        return out
    terms = parse_terms(args.r10_dose_terms)
    if c is None:
        return [Mismatch("--r10-dose-terms", terms, None, "model." + MODEL_ATTR, "the controller declared in argv was never built (the 11,286-parameter defect class)")]
    lo, hi = parse_band(args.r10_dose_band)
    w_hi, _ = parse_w_hi(args.r10_dose_w_hi, terms)
    got_band = {(s.lo, s.hi) for s in c.specs.values()}
    for flag, want, got in (("--r10-dose-terms", terms, tuple(t for t in TERMS if t in c.specs)),
                            ("--r10-dose-band", {(lo, hi)}, got_band),
                            ("--r10-dose-every", int(args.r10_dose_every), c.every),
                            ("--r10-dose-w-hi", w_hi, {t: s.w_hi for t, s in c.specs.items()}),
                            ("--r10-dose-damping", float(args.r10_dose_damping), c.damping)):
        if want != got:
            out.append(Mismatch(flag, want, got, "model." + MODEL_ATTR))
    return out


def _check_for(dest):
    flag = "--" + dest.replace("_", "-")

    def chk(model, args) -> list:
        return [m for m in dvb_check(model, args) if m.lever == flag]
    return chk


def register_dvb_levers(register) -> None:
    """The five flags enter the G-DVB registry as ``built`` levers (the controller object on the model); each reports only its own flag's mismatch."""
    for dest in FLAGS:
        register(dest, "built", _check_for(dest))
