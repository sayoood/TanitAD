"""refcv10 P4 part 1 -- a GENERAL gradient-share dose controller over N named loss terms (PLAN P4, "give the backbone back to planning").

NOT WIRED INTO ANY TRAINER. Nothing imports this module yet; the hops a trainer needs are listed in ``P4_DESIGN.md``. Importing it builds nothing and
changes no existing code path (``map_dose_ctl.py`` / ``bev_dose_ctl.py`` are untouched and are imported only for their maths).

What it does
------------
Every ``every`` steps it measures, for each declared term ``i``, the PROJECTION SHARE of the term's gradient on a declared SHARED tensor list
(typically the trunk parameters, or any activation tensor both terms flow through)::

    s_i = <g_i, g_tot> / |g_tot|^2        (g_i = d(w_i * L_i)/d shared ;  g_tot = d(total)/d shared ;  the shares of all terms + "rest" sum to 1)

-- exactly ``grad_share.measure``'s ``proj`` (pinned equal in the tests), so a number read here is the number the K2DC / R10-BEV controllers and the
launch gate's SHARE-ALARM read. ⚠️ It is NOT the norm ratio ``cd_ratio`` that ``grad_conflict`` logs (see ``P4_AUDIT.md`` (d)).

It then moves each term's weight multiplicatively to hold the share in ``[lo, hi]``: a term whose share is outside its band is re-solved to its
``target`` (default the band's midpoint) with the SAME closed form K2DC / R10-BEV use (``map_dose_ctl.recover`` / ``share_at`` / ``solve``: the share of
term i at weight k, others held at their current weights, is ``(k^2 a1sq + k a1b) / (k^2 a1sq + 2 k a1b + B2)``), clamped to ``[w_lo, w_hi]``.
A term already inside its band is HELD (``lo < hi``). ``lo == hi == target`` is the K2DC / R10-BEV behaviour (re-solve at every firing): a one-term
instance with ``damping=1`` reproduces ``bev_dose_ctl.TermDoseController`` bit for bit (``tests/test_refcv10_dose.py``).

Several terms are updated TOGETHER from one reading, each assuming the others stay put, so they interact. ``damping`` in (0, 1] shrinks every step in
log-weight space (``w <- w * (k / w) ** damping``; 1.0 = take the solved weight exactly) and is the only lever for that; it is part of the state's config.

The controller is a PURE FUNCTION of (the measured shares, the current weights): no RNG, no clock, no hidden state beyond ``state_dict()``, a plain dict
of floats / ints / strings that round-trips through ``torch.save`` bit for bit.

⛔ "Wired but unreachable" is a RAISE, never a pass: a term whose weight is > 0 and whose measured share (or gradient norm) on the shared tensors is
EXACTLY 0 raises :class:`UnreachableTermError` -- the ``tac_goal_tok_head`` / ``scorer.goal_point`` defect class. A term that is not attached to the
graph (``requires_grad`` False) or is missing from the reading raises the same way. A NON-FINITE reading holds the weight (as K2DC does) and says so
in the row (``<prefix><name>_held``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch import Tensor

from tanitad.train import map_dose_ctl as _m

__all__ = ["UnreachableTermError", "TermSpec", "Reading", "measure", "ShareDoseController", "STATE_KEY", "ckpt_extra", "resume_guard"]

STATE_KEY = "refcv10_dose"


class UnreachableTermError(RuntimeError):
    """A term with weight > 0 whose gradient on the shared tensors is exactly zero (or absent): the term is wired in argv and not reachable."""


@dataclass(frozen=True)
class TermSpec:
    """One term's declaration. ``lo``/``hi``: the share band; ``target``: where an out-of-band term is re-solved to (None = the band midpoint);
    ``w_init`` / ``w_lo`` / ``w_hi``: the initial weight and its hard bounds (``0 < w_lo <= w_init <= w_hi``)."""
    name: str
    w_init: float
    lo: float = 0.05
    hi: float = 0.15
    target: Optional[float] = None
    w_lo: float = 0.01
    w_hi: float = 100.0

    def resolved_target(self) -> float:
        return 0.5 * (self.lo + self.hi) if self.target is None else float(self.target)

    def check(self) -> None:
        if not (0.0 < self.lo <= self.hi < 1.0):
            raise ValueError(f"{self.name}: band needs 0 < lo <= hi < 1, got [{self.lo}, {self.hi}]")
        t = self.resolved_target()
        if not (self.lo <= t <= self.hi):
            raise ValueError(f"{self.name}: target {t} is outside the band [{self.lo}, {self.hi}]")
        if not (math.isfinite(self.w_lo) and math.isfinite(self.w_hi) and 0.0 < self.w_lo <= self.w_hi):
            raise ValueError(f"{self.name}: weight bounds need 0 < w_lo <= w_hi, got [{self.w_lo}, {self.w_hi}]")
        if not (self.w_lo <= self.w_init <= self.w_hi):
            raise ValueError(f"{self.name}: initial weight {self.w_init} is outside [{self.w_lo}, {self.w_hi}]")


@dataclass(frozen=True)
class Reading:
    """One measurement on the shared tensors: per-term ``|g_i|`` and projection share, and ``|g_tot|`` (all float, exact, never rounded)."""
    norm: Dict[str, float]
    proj: Dict[str, float]
    norm_total: float


def _grads(t: Tensor, shared: Sequence[Tensor]) -> list:
    gr = torch.autograd.grad(t, list(shared), retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if x is None else x for x, p in zip(gr, shared)]


def measure(terms: Mapping[str, Tensor], total: Tensor, shared: Sequence[Tensor]) -> Reading:
    """The reading. ``terms`` = ``{name: WEIGHTED attached loss tensor}`` (weight already multiplied in, as ``grad_share.term_tensors`` builds them),
    ``total`` = the whole training loss, ``shared`` = the tensors the share is read on (``torch.autograd.grad`` on THEM, ``retain_graph=True``;
    ``.grad`` is never touched, no RNG consumed). A term that cannot carry a gradient raises :class:`UnreachableTermError`."""
    shared = list(shared)
    if not shared:
        raise ValueError("measure: no shared tensors")
    if not total.requires_grad:
        raise UnreachableTermError("measure: the total loss carries no graph")
    g_tot = _grads(total, shared)
    tot2 = sum(float(torch.sum(x.double() * x.double())) for x in g_tot)
    norm: Dict[str, float] = {}
    proj: Dict[str, float] = {}
    for name, v in terms.items():
        if not (torch.is_tensor(v) and v.requires_grad):
            raise UnreachableTermError(f"term {name!r}: its loss tensor is detached / not a tensor -- it cannot reach the shared tensors")
        gt = _grads(v, shared)                                                                # MUT:shared
        dot = sum(float(torch.sum(a.double() * b.double())) for a, b in zip(gt, g_tot))
        nrm = sum(float(torch.sum(a.double() * a.double())) for a in gt)
        norm[name] = math.sqrt(nrm)
        proj[name] = (dot / tot2) if tot2 > 0.0 else float("nan")
    return Reading(norm=norm, proj=proj, norm_total=math.sqrt(tot2))


class ShareDoseController:
    """Holds ``weights`` (``{name: current weight}``). ``update(reading)`` is the pure step; ``read_and_update`` measures first. The TRAINER applies
    the new weights to its loss terms after the step's backward (so they act from the next step), exactly as K2DC's ``apply_weight`` does."""

    def __init__(self, specs: Sequence[TermSpec], every: int, *, damping: float = 1.0, prefix: str = "dose_"):
        specs = list(specs)
        if not specs:
            raise ValueError("no terms")
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate term names {names}")
        for s in specs:
            s.check()
        if sum(s.resolved_target() for s in specs) >= 1.0:
            raise ValueError("the targets sum to >= 1: the shares of all terms plus the rest sum to 1, so the band set is infeasible")
        if not (0.0 < float(damping) <= 1.0):
            raise ValueError(f"damping {damping} must be in (0, 1]")
        if int(every) < 1:
            raise ValueError("every must be >= 1")
        self.specs: Dict[str, TermSpec] = {s.name: s for s in specs}
        self.every, self.damping, self.prefix = int(every), float(damping), str(prefix)
        self.weights: Dict[str, float] = {s.name: float(s.w_init) for s in specs}
        self.n_fired = 0

    # ------------------------------------------------------------------------------------------------------------------------------ schedule
    def due(self, row_step: int) -> bool:
        return int(row_step) % self.every == 0

    # ------------------------------------------------------------------------------------------------------------------------------ the step
    def update(self, reading: Reading) -> dict:
        """Pure in (``reading``, ``self.weights``). Returns the log row: per term ``<prefix><name>_{share,w_before,w,target,clamped,held}``."""
        new: Dict[str, float] = {}
        row: dict = {}
        for name, sp in self.specs.items():
            w0 = self.weights[name]
            if name not in reading.proj or name not in reading.norm:
                raise UnreachableTermError(f"term {name!r} is declared but the reading carries no measurement of it")
            na, pr, nt = float(reading.norm[name]), float(reading.proj[name]), float(reading.norm_total)
            if w0 > 0.0 and (pr == 0.0 or na == 0.0):
                raise UnreachableTermError(
                    f"term {name!r}: weight {w0:g} > 0 but its measured share on the shared tensors is exactly {pr!r} (|g_i| = {na!r}): "
                    f"the term is wired in argv and UNREACHABLE from the shared tensor -- refusing to hold a dose on nothing")
            tgt = sp.resolved_target()
            k, clamped, held = w0, False, True
            if all(math.isfinite(v) for v in (na, nt, pr)):
                inside = sp.lo < sp.hi and sp.lo <= pr <= sp.hi
                rec = _m.recover(na, nt, pr, w0)
                if (not inside) and rec["a1sq"] > 0.0 and rec["B2"] >= 0.0:
                    ks, clamped = _m.solve(tgt, rec["a1sq"], rec["a1b"], rec["B2"], sp.w_lo, sp.w_hi)                # MUT:clamp
                    if math.isfinite(ks):
                        held = False
                        k = float(ks) if self.damping == 1.0 else w0 * (ks / w0) ** self.damping                   # MUT:sign
                elif inside:
                    held = True
            new[name] = float(k)
            p = self.prefix + name
            row[p + "_share"] = pr
            row[p + "_w_before"] = float(w0)
            row[p + "_w"] = float(k)
            row[p + "_target"] = tgt
            row[p + "_clamped"] = 1.0 if clamped else 0.0
            row[p + "_held"] = 1.0 if held else 0.0
        self.weights = new                                                                                        # MUT:apply
        self.n_fired += 1
        return row

    def read_and_update(self, terms: Mapping[str, Tensor], total: Tensor, shared: Sequence[Tensor], row_step: int) -> dict:
        """``{}`` when not due; else measure on ``shared`` (only the declared terms are separated), update, return ``{reading rows + decision rows}``."""
        if not self.due(row_step):
            return {}
        missing = [n for n in self.specs if n not in terms]
        if missing:
            raise UnreachableTermError(f"declared terms {missing} were not handed to the controller")
        rd = measure({n: terms[n] for n in self.specs}, total, shared)
        row = self.update(rd)
        row[self.prefix + "norm_total"] = rd.norm_total
        return row

    # ------------------------------------------------------------------------------------------------------------------------------ checkpoint
    def config(self) -> dict:
        return {"every": self.every, "damping": self.damping, "prefix": self.prefix,
                "terms": {n: {"w_init": s.w_init, "lo": s.lo, "hi": s.hi, "target": s.resolved_target(), "w_lo": s.w_lo, "w_hi": s.w_hi}
                          for n, s in self.specs.items()}}

    def state_dict(self) -> dict:
        return {"config": self.config(), "w": dict(self.weights), "n_fired": int(self.n_fired)}                    # MUT:state

    def load_state_dict(self, st: dict) -> None:
        if st.get("config") != self.config():
            raise SystemExit(f"[refcv10-dose] ⛔ resume REFUSED: ckpt's controller config {st.get('config')!r} != this launch's {self.config()!r}")
        w = {k: float(v) for k, v in st["w"].items()}
        if set(w) != set(self.specs):
            raise SystemExit(f"[refcv10-dose] ⛔ resume REFUSED: ckpt's terms {sorted(w)} != {sorted(self.specs)}")
        for n, v in w.items():
            sp = self.specs[n]
            if not (math.isfinite(v) and sp.w_lo <= v <= sp.w_hi):
                raise SystemExit(f"[refcv10-dose] ⛔ resume REFUSED: ckpt's weight of {n!r} {v!r} is outside [{sp.w_lo:g}, {sp.w_hi:g}]")
        self.weights = w
        self.n_fired = int(st.get("n_fired", 0))


def ckpt_extra(ctl: Optional[ShareDoseController]) -> dict:
    """The key a ``ckpt.pt`` writer adds ({} when no controller is built)."""
    return {} if ctl is None else {STATE_KEY: ctl.state_dict()}


def resume_guard(state: dict, ctl: Optional[ShareDoseController]) -> None:
    """ON + a checkpoint without the state REFUSES; OFF + a checkpoint carrying it REFUSES; ON + ON restores."""
    have = state.get(STATE_KEY)
    if ctl is None:
        if have is not None:
            raise SystemExit("[refcv10-dose] ⛔ resume REFUSED: ckpt carries a dose-controller state but this launch builds none")
        return
    if have is None:
        raise SystemExit(f"[refcv10-dose] ⛔ resume REFUSED: a controller is built but ckpt carries no {STATE_KEY!r}: the weights it had reached are unknown")
    ctl.load_state_dict(have)
