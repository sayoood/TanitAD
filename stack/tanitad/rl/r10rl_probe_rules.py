"""R10-RL in-run halt rules K4, K5, K6 as PURE functions (no torch, no I/O, no trainer edit).  `PREREG_R10RL_DRAFT.md` sec. 4, `PILOT_READINESS.md`.

The in-run probe reads 1,000 RL-HOLD tokens at 20/40/60/80/100 % of the epoch, paired with A1X-C on the same noise; the caller computes the paired
log-cluster interval (`stack/scripts/r10rl_probe_read.py::paired_gain` over `taniteval/taniteval/ci.py`) and hands the numbers here.  All deltas are
RL minus base, in POINTS (x100), higher = better.

  K4 safety    NC, DAC or TTC separated worse (CI-hi < 0) at TWO CONSECUTIVE probes.  Reading: any of the three at each probe, not the same one.
  K5 harm      pick PDMS below base by MORE than 0.5 point (delta < -0.5) AND CI-hi < 0.
  K6 collapse  best-of-fan lower by MORE than 1.0 point (delta < -1.0), OR endpoint spread below 60 % of A1X-C's.
               Endpoint spread (`endpoint_spread`): mean over tokens of the RMS distance of the fan's end points from that fan's centroid; the card
               does not define it; sealed in PREREG_R10RL v2.1.
  PROBE-UNEVALUABLE  (MM 2026-12-15) a probe whose inputs are missing or non-finite FAILS CLOSED: it fires, and its outcome row is FAIL-BUILD
               (sec. 7: "fix, relaunch. Not a result").  Without it a broken probe reads as "no rule fired" and the run trains on unguarded.
K1-K3 and the pace cap (divergence, pace) are `halt_check_r10` in `stack/tanitad/rl/ddv2_refcv10.py` and are not here.  K4 maps to the outcome
ADVERSE, K5 and K6 to HALTED (sec. 7); `halt_record` writes the HALT.json that `stack/scripts/r10rl_read.py` reads.  Strict inequalities, as
written: a delta exactly at a bar does not fire.
"""
from __future__ import annotations

import math

K4_CONSECUTIVE = 2
K5_PDMS_DROP = 0.5
K6_BEST_DROP = 1.0
K6_SPREAD_RATIO = 0.60
SAFETY_TERMS = ("NC", "DAC", "TTC")
UNEVALUABLE = "PROBE-UNEVALUABLE"
_ROW_ORDER = {"FAIL-BUILD": 0, "HALTED": 1, "ADVERSE": 2}


def _num(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def safety_evaluable(probe: dict) -> bool:
    """True only if all three safety terms carry a finite CI-hi."""
    return all(_num((probe.get(t) or {}).get("hi")) for t in SAFETY_TERMS)


def safety_worse(probe: dict) -> bool:
    """probe = {"NC": {"hi": float}, "DAC": {...}, "TTC": {...}} (CI-hi of RL - base).  True if any of the three is separated worse."""
    return any(_num((probe.get(t) or {}).get("hi")) and probe[t]["hi"] < 0.0 for t in SAFETY_TERMS)


def k4(history: list) -> dict:
    """history: the probes so far, oldest first.  Fires when the last two probes are both separated worse on NC, DAC or TTC.
    `evaluable` is False when the LATEST probe lacks a finite CI-hi on any of the three terms."""
    flags = [safety_worse(p) for p in history]
    fired = len(flags) >= K4_CONSECUTIVE and all(flags[-K4_CONSECUTIVE:])
    ok = bool(history) and safety_evaluable(history[-1])
    return {"rule": "K4", "fired": bool(fired), "value": flags[-K4_CONSECUTIVE:], "evaluable": ok, "outcome_row": "ADVERSE"}


def k5(pick_pdms_delta, pick_pdms_hi) -> dict:
    ok = _num(pick_pdms_delta) and _num(pick_pdms_hi)
    fired = bool(ok and pick_pdms_delta < -K5_PDMS_DROP and pick_pdms_hi < 0.0)
    return {"rule": "K5", "fired": fired, "value": {"delta": pick_pdms_delta, "hi": pick_pdms_hi}, "evaluable": bool(ok), "outcome_row": "HALTED"}


def endpoint_spread(fan_end_xy) -> float:
    """fan_end_xy [n_tokens][K][2] -> mean over tokens of the RMS distance of the K end points from their centroid (metres)."""
    tot, n = 0.0, 0
    for fan in fan_end_xy:
        cx = sum(p[0] for p in fan) / len(fan)
        cy = sum(p[1] for p in fan) / len(fan)
        tot += math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in fan) / len(fan))
        n += 1
    return tot / n


def k6(best_of_fan_delta, spread_rl, spread_base) -> dict:
    ok = _num(best_of_fan_delta) and _num(spread_rl) and _num(spread_base) and spread_base > 0.0
    drop = bool(ok and best_of_fan_delta < -K6_BEST_DROP)
    narrow = bool(ok and spread_rl < K6_SPREAD_RATIO * spread_base)
    return {"rule": "K6", "fired": drop or narrow, "value": {"best_delta": best_of_fan_delta, "spread_ratio": (spread_rl / spread_base) if ok else None},
            "by": [n for n, f in (("best_of_fan", drop), ("endpoint_spread", narrow)) if f], "evaluable": bool(ok), "outcome_row": "HALTED"}


def evaluate_probe(history: list, pick_pdms_delta, pick_pdms_hi, best_of_fan_delta, spread_rl, spread_base) -> list:
    """Every rule that fires at this probe; `history` already ends with THIS probe's safety row.  Order K4, K5, K6, then
    PROBE-UNEVALUABLE if any of the three could not be evaluated (fail closed)."""
    rules = (k4(history), k5(pick_pdms_delta, pick_pdms_hi), k6(best_of_fan_delta, spread_rl, spread_base))
    fired = [r for r in rules if r["fired"]]
    bad = [r["rule"] for r in rules if not r["evaluable"]]
    if bad:
        fired.append({"rule": UNEVALUABLE, "fired": True, "value": {"unevaluable": bad}, "outcome_row": "FAIL-BUILD"})
    return fired


def halt_record(fired: list) -> dict:
    """The HALT.json for the reader, by the outcome precedence of sec. 7: FAIL-BUILD (PROBE-UNEVALUABLE) over HALTED (K5/K6) over ADVERSE (K4)."""
    if not fired:
        return {"halted": False, "rule": None, "value": None}
    pick = sorted(fired, key=lambda r: _ROW_ORDER.get(r["outcome_row"], 0))[0]
    return {"halted": True, "rule": pick["rule"], "value": pick["value"]}
