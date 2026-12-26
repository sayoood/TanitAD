#!/usr/bin/env python3
"""r10_attr_rules -- the outcome rows of the R10-SCR ATTRIBUTION read (selector vs decoder) as PURE FUNCTIONS (no data read here).

Source: PREREG_R10SCR_ATTR.md (DRAFT; the MM seals it before any data). The two outcomes and the threshold were set by the MM (2026-12-10) and are
committed in advance of any attribution-read number:

  quantity   R = mean over the two inference seeds of (PDMS_attr - PDMS_heads), x100, paired on the 12,146 navtest tokens. `attr` = R10-SCR's checkpoint
             (step 21,837) read with A1X-C's rank key (`blended`) at eval; `heads` = the banked R10-SCR read (the scorer's own aggregate as the rank key).
             The heads read's paired delta vs A1X-C is -2.183 (mean of -2.204 / -2.162; `2026-12-10-r10scr-read`).
  SELECTOR-DOMINANT   R >= +1.09 (recovers at least half of the heads read's loss) AND separated above 0 at log_name AND nuplan_drive level at BOTH seeds.
  DECODER-DOMINANT    R < +1.09, or not separated above 0 (anywhere).
Nothing here moves a bar. A change to any constant is an amendment of the sealed card, not an edit.
"""
from __future__ import annotations

import math

SEEDS = ("s0", "s1")
R_THRESHOLD = 1.09                 # PDMS points x100; half of the heads read's loss (2.183 / 2 = 1.0915), as the MM set it
HEADS_DELTA_VS_A1XC = -2.183       # the banked heads read, mean of the two seeds (-2.204, -2.162); an input check, not a bar
OUTCOMES = ("SELECTOR-DOMINANT", "DECODER-DOMINANT")
NAMED_NEXT_ARM = {
    "SELECTOR-DOMINANT": ("fix the selector with ZERO training first: an EP calibration of the rank key (pre-registered before it is run); "
                          "then a selector-only training change"),
    "DECODER-DOMINANT": "R10-SCR with q DETACHED (the scorer as a pure critic: its BCE no longer reaches the decoder), a training arm",
}


def _sep_above(rec: dict) -> bool:
    """paired record separated ABOVE 0 at log_name AND nuplan_drive (a drive level that cannot rule counts as NOT separated)."""
    if rec.get("status") != "OK":
        return False
    dr = rec.get("drive") or {}
    return bool(rec["log"]["lo"] > 0 and dr.get("status") == "OK" and dr["lo"] > 0)


def attr_outcome(deltas: dict, pairs: dict) -> dict:
    """deltas {seed: PDMS x100 attr - heads}; pairs {seed: the paired record of that difference}. Returns the outcome and the clause-by-clause reading."""
    for s in SEEDS:
        if not (isinstance(deltas.get(s), (int, float)) and math.isfinite(deltas[s])):
            raise ValueError(f"delta for {s} is not a finite number: {deltas.get(s)!r}")
    R = sum(float(deltas[s]) for s in SEEDS) / len(SEEDS)
    seps = {s: _sep_above(pairs[s]) for s in SEEDS}
    clause_R = bool(R >= R_THRESHOLD)
    clause_sep = bool(all(seps.values()))
    outcome = "SELECTOR-DOMINANT" if (clause_R and clause_sep) else "DECODER-DOMINANT"
    why = []
    if not clause_R:
        why.append(f"R {R:.4f} < {R_THRESHOLD}")
    if not clause_sep:
        why.append("not separated above 0 at log AND drive level at both seeds: " + ", ".join(f"{s}={seps[s]}" for s in SEEDS))
    return {"outcome": outcome, "R_x100": R, "threshold": R_THRESHOLD, "clause_R_ge_threshold": clause_R, "clause_separated_above_0_both_seeds_log_and_drive": clause_sep,
            "separated_above_0": seps, "deltas_x100": {s: float(deltas[s]) for s in SEEDS}, "why_decoder_dominant": why or None,
            "named_next_arm": NAMED_NEXT_ARM[outcome],
            "recovered_fraction_of_heads_loss": R / abs(HEADS_DELTA_VS_A1XC)}
