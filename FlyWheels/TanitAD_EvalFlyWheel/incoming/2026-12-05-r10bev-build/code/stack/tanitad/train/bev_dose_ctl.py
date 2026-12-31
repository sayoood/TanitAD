"""R10-BEV dose controller: the K2DC share controller (``map_dose_ctl.py``), attached a SECOND time -- to the ``r10_bev_sem`` term.

REFCV10_PLAN L3: "put the loss under the existing map-share dose controller". K2DC is hard-wired to the ``map_hires`` term
(``--map-hires-share-*``, ``model._w_map_hires``, ``dcp_`` / ``dc_`` rows, ``--grad-share-terms map_hires``). Rather than touch that file (every
K2DC test, launch-gate check and banked argv reads it), this module is a SECOND INSTANCE of the same design: it imports the maths
(``recover`` / ``share_at`` / ``solve`` / ``parse_bounds``) and the class (``MapDoseController``: ``due``, ``config``, ``state_dict``,
``load_state_dict``) from ``map_dose_ctl`` unchanged, and re-states only what names the term:

    term            ``r10_bev_sem``                      (K2DC: ``map_hires``)
    weight          ``model._w_r10_bev_sem``             (K2DC: ``model._w_map_hires``)
    flags           ``--r10-bev-share-target/-every/-group`` and ``--r10-bev-w-bounds``  (K2DC: ``--map-hires-share-*``, ``--map-hires-w-bounds``)
    probe row       ``dcbp_<group>_{norm,proj}_r10_bev_sem``, ``dcbp_<group>_norm_total``  (K2DC: ``dcp_``)
    decision row    ``dcb_{w_before,w_eff,share_read,share_pred,clamped,target}``           (K2DC: ``dc_``)
    checkpoint key  ``r10_bev_dose_ctl``                 (K2DC: ``map_dose_ctl``)
    model attribute ``model._r10_bev_dose_ctl``          (K2DC: ``model._map_dose_ctl``)

OFF (``--r10-bev-share-target`` unset, the default) builds nothing, adds no checkpoint key, no row, no probe: the step is the one without this module,
bit for bit. The ``map_hires`` controller is not touched at all (``map_dose_ctl.py`` is byte-identical to the tip).

The reading is ``grad_share.measure`` on the ``trunk`` group (``core.encoder.``) of the WEIGHTED ``r10_bev_sem`` term against the whole loss, on the
controller's own schedule and its own ``dcbp_`` prefix (so the ``gs_*`` and the map controller's ``dcp_*`` rows are untouched); under a bf16 trunk
it is taken on an fp32 REPLAY of the very step (``grad_share.fp32_replay``), exactly as K2DC does. ``grad_share.TERMS`` carries ``r10_bev_sem`` (at
the end of the tuple; weight 0 while the lever is off, which is "not a term") so ``term_tensors`` / ``fp32_replay`` can separate it.

Hops (each pinned in tests/test_r10_bev_dose_ctl.py, the same three the K2DC trainer step calls):
  1  ``probe_before_forward`` (before the training forward; bf16 trunk only)   2  ``read_after_losses`` (after the losses, BEFORE backward)
  3  ``apply_weight`` (AFTER backward: ``model._w_r10_bev_sem = ctl.w_eff``; ``refcv10_bevsem.loss_term`` multiplies the CE by it from the NEXT step).

Warm restart: A1's ``ckpt.pt`` predates this controller. ``resume_guard(..., warm_restart=True)`` is the ONE exemption (a checkpoint with no
``r10_bev_dose_ctl`` while the head's own warm restart is in force): ``w_eff`` starts at the argv's initial weight. Every other resume keeps K2DC's rule.
"""
from __future__ import annotations

import math
from typing import Optional

from tanitad.train import map_dose_ctl as _m

__all__ = ["TERM", "FLAGS", "DEFAULTS", "FLAG_NAMES", "GROUPS", "PROBE_PREFIX", "ROW_PREFIX", "STATE_KEY", "MODEL_ATTR", "WEIGHT_ATTR", "is_on",
           "pin_args", "TermDoseController", "controller_for", "ckpt_extra", "resume_guard", "groups_for", "probe_before_forward",
           "read_after_losses", "apply_weight", "dvb_check", "register_dvb_levers", "add_arguments", "dc_reading_rows"]

TERM = "r10_bev_sem"
WEIGHT_ATTR = "_w_r10_bev_sem"
MODEL_ATTR = "_r10_bev_dose_ctl"
STATE_KEY = "r10_bev_dose_ctl"
PROBE_PREFIX = "dcbp_"
ROW_PREFIX = "dcb_"
FLAGS = ("r10_bev_share_target", "r10_bev_share_every", "r10_bev_share_group", "r10_bev_w_bounds")
FLAG_NAMES = tuple("--" + f.replace("_", "-") for f in FLAGS)
DEFAULTS = {"r10_bev_share_target": None, "r10_bev_share_every": 250, "r10_bev_share_group": "trunk", "r10_bev_w_bounds": "0.1,10"}
GROUPS = _m.GROUPS


def add_arguments(g) -> None:
    """The four flags, added to an argparse GROUP (the trainer passes its gradient-share group ``g8``). Default target None = OFF."""
    g.add_argument("--r10-bev-share-target", type=float, default=None,
                   help="R10-BEV dose: hold the BEV-semantic term's share of the trunk gradient at this value (0 < t < 1) by re-solving --w-r10-bev-sem "
                        "every --r10-bev-share-every steps (the K2DC design, tanitad/train/bev_dose_ctl.py). Default None = OFF (the fixed "
                        "--w-r10-bev-sem, nothing built). --w-r10-bev-sem is then the INITIAL weight; needs --r10-bev-sem.")
    g.add_argument("--r10-bev-share-every", type=int, default=250,
                   help="R10-BEV dose: the controller fires on rows that are multiples of this many steps (>= 1, a multiple of --log-every, <= --steps).")
    g.add_argument("--r10-bev-share-group", type=str, default="trunk", choices=GROUPS,
                   help="R10-BEV dose: the parameter group the share is read on (grad_share.GROUP_PREFIXES): trunk | layer2.")
    g.add_argument("--r10-bev-w-bounds", type=str, default="0.1,10",
                   help="R10-BEV dose: LO,HI -- the solved weight is clamped to [LO, HI]; 0 < LO <= HI; the initial --w-r10-bev-sem must lie inside.")


def is_on(args) -> bool:
    return getattr(args, "r10_bev_share_target", None) is not None


def pin_args(args) -> None:
    """``SystemExit`` unless the declaration is coherent (K2DC's refusals, for this term). OFF with any other flag set away from its default is
    refused too: a declared controller that is not built is the defect class the launch gate exists for."""
    if not is_on(args):
        stray = [f for f in FLAGS[1:] if getattr(args, f, DEFAULTS[f]) != DEFAULTS[f]]
        if stray:
            raise SystemExit("[r10-bev-dose] ⛔ --%s set but --r10-bev-share-target is unset: the controller would be declared in argv and never built."
                             % "/--".join(s.replace("_", "-") for s in stray))
        return
    t = float(args.r10_bev_share_target)
    if not (math.isfinite(t) and 0.0 < t < 1.0):
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-target {t!r} must satisfy 0 < target < 1.")
    if not bool(getattr(args, "r10_bev_sem", False)):
        raise SystemExit("[r10-bev-dose] ⛔ --r10-bev-share-target needs --r10-bev-sem (there is no BEV-semantic term to dose).")
    w = float(getattr(args, "w_r10_bev_sem", 0.0) or 0.0)
    if not (w > 0.0):
        raise SystemExit("[r10-bev-dose] ⛔ --r10-bev-share-target needs --w-r10-bev-sem > 0 (the INITIAL weight).")
    every = int(args.r10_bev_share_every)
    if every < 1:
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-every {every} must be >= 1.")
    log_every = max(1, int(getattr(args, "log_every", 50) or 50))
    if every % log_every != 0:
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-every {every} must be a multiple of --log-every {log_every}: the firing's dcb_* row would be "
                         f"written on a step the loop does not log.")
    steps = int(getattr(args, "steps", 0) or 0)
    if steps and every > steps:
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-every {every} > --steps {steps}: the controller would never fire.")
    if str(args.r10_bev_share_group) not in GROUPS:
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-group {args.r10_bev_share_group!r} not in {GROUPS}.")
    try:
        lo, hi = _m.parse_bounds(args.r10_bev_w_bounds)
    except ValueError as e:
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-w-bounds: {e}")
    if not (lo <= w <= hi):
        raise SystemExit(f"[r10-bev-dose] ⛔ --w-r10-bev-sem {w:g} (the initial weight) is outside --r10-bev-w-bounds [{lo:g}, {hi:g}].")


class TermDoseController(_m.MapDoseController):
    """K2DC's controller for ``r10_bev_sem``. ``due`` / ``config`` / ``state_dict`` / ``load_state_dict`` are inherited unchanged; ``fire`` reads the
    ``dcbp_`` probe of THIS term and returns ``dcb_*``. The TRAINER applies ``w_eff`` to ``model._w_r10_bev_sem`` after the backward."""

    def fire(self, probe: dict, row_step: int) -> dict:
        p = PROBE_PREFIX + self.group
        try:
            na, nt, pr = float(probe[f"{p}_norm_{TERM}"]), float(probe[f"{p}_norm_total"]), float(probe[f"{p}_proj_{TERM}"])
        except KeyError as e:
            raise SystemExit(f"[r10-bev-dose] ⛔ the controller's probe row carries no {e.args[0]!r} (keys: {sorted(probe)[:8]}...): the group "
                             f"{self.group!r} or the {TERM} term was not read -- refusing to hold a dose on nothing.")
        w0 = self.w_eff
        rec = _m.recover(na, nt, pr, w0)
        k, clamped, pred = float("nan"), True, float("nan")
        if all(math.isfinite(v) for v in (na, nt, pr)) and rec["a1sq"] > 0.0 and rec["B2"] >= 0.0:
            k, clamped = _m.solve(self.target, rec["a1sq"], rec["a1b"], rec["B2"], self.lo, self.hi)
            if math.isfinite(k):
                pred = _m.share_at(k, rec["a1sq"], rec["a1b"], rec["B2"])
        if math.isfinite(k):
            self.w_eff = float(k)
        self.n_fired += 1
        return {ROW_PREFIX + "w_before": float(w0), ROW_PREFIX + "w_eff": float(self.w_eff), ROW_PREFIX + "share_read": float(pr),
                ROW_PREFIX + "share_pred": float(pred), ROW_PREFIX + "clamped": float(1.0 if clamped else 0.0), ROW_PREFIX + "target": self.target}


def controller_for(args) -> Optional[TermDoseController]:
    """The controller the argv declares, or ``None`` (OFF). ``pin_args`` has already refused an incoherent argv."""
    if not is_on(args):
        return None
    lo, hi = _m.parse_bounds(args.r10_bev_w_bounds)
    return TermDoseController(args.r10_bev_share_target, args.r10_bev_share_every, args.r10_bev_share_group, lo, hi, float(args.w_r10_bev_sem))


def ckpt_extra(model) -> dict:
    """The key every ``ckpt.pt`` writer adds ({} when OFF: the tip's checkpoint, key for key)."""
    c = getattr(model, MODEL_ATTR, None)
    return {} if c is None else {STATE_KEY: c.state_dict()}


def resume_guard(state: dict, ctl: Optional[TermDoseController], *, warm_restart: bool = False) -> None:
    """A resume continues the SAME experiment. ON + a checkpoint without the state REFUSES, except ``warm_restart`` (A1's checkpoint predates the
    lever: the head's own warm restart is in force, ``w_eff`` starts at the argv's initial weight); OFF + a checkpoint carrying it REFUSES; ON + ON
    restores ``w_eff`` (refusing a changed target / bounds / group / every)."""
    have = state.get(STATE_KEY)
    if ctl is None:
        if have is not None:
            raise SystemExit("[r10-bev-dose] ⛔ resume REFUSED: ckpt.pt carries an r10-bev dose-controller state but this launch has no "
                             "--r10-bev-share-target -- the resumed run would be a different experiment.")
        return
    if have is None:
        if warm_restart:
            return
        raise SystemExit(f"[r10-bev-dose] ⛔ resume REFUSED: --r10-bev-share-target is set but ckpt.pt carries no {STATE_KEY!r} (its keys: "
                         f"{sorted(state)[:12]}) and this is not the head's warm restart: the weight the run had reached is unknown.")
    ctl.load_state_dict(have)


def groups_for(model, ctl: TermDoseController) -> dict:
    """``{group: [params]}`` for the controller's group; REFUSES at build time when the group is empty on this model."""
    from tanitad.train import grad_share as _gs
    g = _gs.param_groups(model, {ctl.group: _gs.GROUP_PREFIXES[ctl.group]})
    if not g.get(ctl.group):
        raise SystemExit(f"[r10-bev-dose] ⛔ --r10-bev-share-group {ctl.group}: no trainable parameter of the built model lies in it "
                         f"({_gs.GROUP_PREFIXES[ctl.group]}); the share cannot be read.")
    return g


def probe_before_forward(ctl, model, row_step: int, groups: dict, run_losses, traj_weight: float):
    """HOP 1. Under a bf16 trunk the reading is taken on an fp32 REPLAY of this very step (``prefix=dcbp_``, only the ``r10_bev_sem`` term separated);
    otherwise ``None`` and :func:`read_after_losses` measures the step's own graph."""
    if ctl is None or not ctl.due(row_step):
        return None
    from tanitad.train import grad_share as _gs
    if _gs.bf16_levers(model):
        return _gs.fp32_replay(model, run_losses, groups, _gs.weights_of(model, traj_weight), prefix=PROBE_PREFIX, keep=(TERM,))
    return None


def read_after_losses(ctl, model, losses: dict, row_step: int, groups: dict, traj_weight: float, replay=None) -> dict:
    """HOP 2 (after the losses, BEFORE the backward): the reading, the decision (updates ``ctl.w_eff``), the metrics-row keys (``dcbp_*`` + ``dcb_*``);
    ``{}`` when not due."""
    if ctl is None or not ctl.due(row_step):
        return {}
    if abs(float(getattr(model, WEIGHT_ATTR, float("nan"))) - ctl.w_eff) > 1e-12:
        raise SystemExit(f"[r10-bev-dose] ⛔ model.{WEIGHT_ATTR} {getattr(model, WEIGHT_ATTR, None)!r} != the controller's w_eff {ctl.w_eff!r}: the "
                         f"probe would be read at one weight and solved for another.")
    from tanitad.train import grad_share as _gs
    probe = replay
    if probe is None:
        probe = _gs.measure(_gs.term_tensors(losses, _gs.weights_of(model, traj_weight), (TERM,)), losses["loss"], groups, prefix=PROBE_PREFIX)
    return {**probe, **ctl.fire(probe, row_step)}


def apply_weight(ctl, model, row: dict) -> None:
    """HOP 3 (AFTER the step's backward): the solved weight becomes the one ``refcv10_bevsem.loss_term`` multiplies by from the NEXT step. ``row``
    empty (no firing) = no-op."""
    if ctl is not None and row:
        setattr(model, WEIGHT_ATTR, float(ctl.w_eff))


def dc_reading_rows(argv_every: int, steps: int) -> list:
    return _m.dc_reading_rows(argv_every, steps)


def dvb_check(model, args) -> list:
    """Built controller state == argv, for all four flags. OFF: no controller on the model."""
    from tanitad.train.declared_vs_built import Mismatch
    c = getattr(model, MODEL_ATTR, None)
    out = []
    if not is_on(args):
        if c is not None:
            out.append(Mismatch("--r10-bev-share-target", None, c.target, "model." + MODEL_ATTR, "a controller is built but argv declares none"))
        return out
    if c is None:
        return [Mismatch("--r10-bev-share-target", float(args.r10_bev_share_target), None, "model." + MODEL_ATTR,
                         "the controller declared in argv was never built (the 11,286-parameter defect class)")]
    lo, hi = _m.parse_bounds(args.r10_bev_w_bounds)
    for flag, want, got in (("--r10-bev-share-target", float(args.r10_bev_share_target), c.target),
                            ("--r10-bev-share-every", int(args.r10_bev_share_every), c.every),
                            ("--r10-bev-share-group", str(args.r10_bev_share_group), c.group),
                            ("--r10-bev-w-bounds", (lo, hi), (c.lo, c.hi))):
        if want != got:
            out.append(Mismatch(flag, want, got, "model." + MODEL_ATTR))
    return out


def _check_for(dest):
    flag = "--" + dest.replace("_", "-")

    def chk(model, args) -> list:
        return [m for m in dvb_check(model, args) if m.lever == flag]
    return chk


def register_dvb_levers(register) -> None:
    """The four flags enter the G-DVB registry as ``built`` levers (the controller object on the model); each reports only its own flag's mismatch."""
    for dest in FLAGS:
        register(dest, "built", _check_for(dest))
