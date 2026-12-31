#!/usr/bin/env python3
"""r10_selfix_rules -- the outcome rows of the R10-SCR-SELFIX read (zero-training fix of the inference selector) as PURE FUNCTIONS (no data read here).

Source: PREREG_R10SCR_SELFIX.md sec. 3 (SEALED by the MM 2026-12-10, before any data). Committed in advance of any number of this read:

  quantity   D_X(s) = PDMS(X, seed s) - PDMS(attr, seed s), x100, paired on the 12,146 navtest tokens, per arm X in {G = veto (`sv`), P = ep_geom (`sp`)};
             `attr` = the SAME checkpoint ranked by `blended` (banked: 84.1148 / 84.0838). Paired episode-cluster bootstrap (log_name 136, nuplan_drive 44).
  PASS       mean over seeds of D_X >= +0.15 (about 2 x F_inf, F_inf = 0.0709) AND D_X separated above 0 at BOTH log and drive level at BOTH seeds
  ADVERSE    D_X separated below 0 at log level at both seeds
  NULL       otherwise
  read level SELFIX-PASS (>= 1 arm PASS; the winner is the PASS arm with the larger mean D) | SELFIX-NONE (no arm PASS)
Nothing here moves a bar. A change to any constant is an amendment of the sealed card, not an edit.
"""
from __future__ import annotations

import math

SEEDS = ("s0", "s1")
ARMS = ("sv", "sp")
ARM_MODE = {"sv": "veto", "sp": "ep_geom"}
ARM_NAME = {"sv": "G (safety veto)", "sp": "P (geometric EP)"}
D_THRESHOLD = 0.15                 # PDMS points x100: about 2 x F_inf (0.0709), as the MM set it
F_INF = 0.0709                     # A1X-C's two reads; an input check, not a bar
OUTCOMES = ("PASS", "ADVERSE", "NULL")
READ_OUTCOMES = ("SELFIX-PASS", "SELFIX-NONE")
NEXT_ARM = {
    "SELFIX-PASS": ("the selector fix is proven on fixed weights: (a) a PI decision on admitting the scorer heads + the winning rank mode into the S3 arms (an architecture change, "
                    "so the PI's); (b) any claim against A1X-C (a different run) waits on a training-seed replicate (H-ESTIM-SEED-1)"),
    "SELFIX-NONE": ("a fixed calibration does not rescue the heads' aggregate: the training-side fix, a listwise / pairwise ranking loss for the heads in place of the pointwise BCE "
                    "(a training arm: needs a PI go), or the heads stay out of S3"),
}


def sep_above(rec: dict) -> bool:
    """paired record separated ABOVE 0 at log_name AND nuplan_drive (a drive level that cannot rule counts as NOT separated)."""
    if rec.get("status") != "OK":
        return False
    dr = rec.get("drive") or {}
    return bool(rec["log"]["lo"] > 0 and dr.get("status") == "OK" and dr["lo"] > 0)


def sep_below_log(rec: dict) -> bool:
    """paired record separated BELOW 0 at log_name level (the ADVERSE row names the log level only)."""
    return bool(rec.get("status") == "OK" and rec["log"]["hi"] < 0)


def arm_outcome(deltas: dict, pairs: dict) -> dict:
    """deltas {seed: D_X x100}; pairs {seed: the paired record of that difference}. Returns the arm's row and the clause-by-clause reading."""
    for s in SEEDS:
        if not (isinstance(deltas.get(s), (int, float)) and math.isfinite(deltas[s])):
            raise ValueError(f"delta for {s} is not a finite number: {deltas.get(s)!r}")
    mean_d = sum(float(deltas[s]) for s in SEEDS) / len(SEEDS)
    above = {s: sep_above(pairs[s]) for s in SEEDS}
    below = {s: sep_below_log(pairs[s]) for s in SEEDS}
    clause_mean = bool(mean_d >= D_THRESHOLD)
    clause_sep = bool(all(above.values()))
    if clause_mean and clause_sep:
        out = "PASS"
    elif all(below.values()):
        out = "ADVERSE"
    else:
        out = "NULL"
    why = []
    if out != "PASS":
        if not clause_mean:
            why.append(f"mean D {mean_d:.4f} < {D_THRESHOLD}")
        if not clause_sep:
            why.append("not separated above 0 at log AND drive level at both seeds: " + ", ".join(f"{s}={above[s]}" for s in SEEDS))
    return {"outcome": out, "mean_D_x100": mean_d, "threshold": D_THRESHOLD, "clause_mean_ge_threshold": clause_mean,
            "clause_separated_above_0_both_seeds_log_and_drive": clause_sep, "separated_above_0": above, "separated_below_0_log": below,
            "deltas_x100": {s: float(deltas[s]) for s in SEEDS}, "why_not_pass": why or None}


def read_outcome(arm_rows: dict) -> dict:
    """arm_rows {arm: arm_outcome(...)} for both arms. SELFIX-PASS iff at least one arm PASSes; the winner is the PASS arm with the larger mean D (ties: `sv`, reported)."""
    for a in ARMS:
        if a not in arm_rows or arm_rows[a].get("outcome") not in OUTCOMES:
            raise ValueError(f"arm {a!r} has no outcome row")
    passing = [a for a in ARMS if arm_rows[a]["outcome"] == "PASS"]
    winner = max(passing, key=lambda a: (arm_rows[a]["mean_D_x100"], a == "sv")) if passing else None
    res = "SELFIX-PASS" if passing else "SELFIX-NONE"
    return {"outcome": res, "passing_arms": passing, "winner": winner, "winner_mode": ARM_MODE[winner] if winner else None,
            "other_arm_reported_beside": [a for a in ARMS if a != winner] if winner else list(ARMS),
            "arm_outcomes": {a: arm_rows[a]["outcome"] for a in ARMS}, "mean_D_x100": {a: arm_rows[a]["mean_D_x100"] for a in ARMS},
            "named_next_arm": NEXT_ARM[res]}
