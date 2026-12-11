#!/usr/bin/env python3
"""a1xc_rules -- PREREG_NT_DECIDE_AMENDMENT2.md (A1X-C) selection / plateau / outcome rules as PURE FUNCTIONS.

Nothing here reads data. Every constant and rule is quoted from the sealed Amendment 2 (blob 981a1692..., landed 8cc8f869) with its line:

  * snapshots EMA 15,598 / 18,717 / 21,837 / 24,956 (Amendment 2, line 32)          -> STEPS_X
  * choice: highest two-seed mean sample PDMS over the 4 new EMA + A1's EMA-12,478
    incumbent (two-seed mean 89.5667); exact tie -> EARLIER step; RAW never chosen    (lines 33-36)
  * incumbent wins -> NO navtest read; outcome NO-SAMPLE-GAIN                         (lines 35-36)
  * F_inf,X = mean over the 4 NEW EMA snapshots of |PDMS_s0 - PDMS_s1|                (line 37)
  * plateau: EMA(24,956) - EMA(18,717) <= max(2 * F_inf,X, 1.0)                       (line 38)
  * navtest: 4.1 re-applied UNCHANGED with P := P_X, plateau := extension plateau     (lines 43-48)
  * boundary band |P_X - 84.5| <= 1.0 or |P_X - 75.0| <= 1.0 -> BAND (no verdict)    (lines 52-55)

The verdict table itself is NOT re-implemented: it is ``nt_decide_rules.verdict`` of the A1 read (md5 pinned by a1xc_read.py).
"""
from __future__ import annotations

STEPS_X = (15598, 18717, 21837, 24956)
INCUMBENT_STEP = 12478
# A1's banked EMA-12,478 sample reads, B_POD, `results/selection_pod/SELECTION.json` (MEASURED); Amendment 2 line 34 quotes the mean as 89.5667.
INCUMBENT_PDMS = (89.6729, 89.4606)
INCUMBENT_MEAN_QUOTED = 89.5667
INCUMBENT_TOL = 5e-4          # the recomputed mean must equal the quoted 89.5667 to this (89.56675 vs 89.5667 differ by 5e-5)
L_D = 84.5
L_SENS = 75.0
BAND = 1.0
PLATEAU_FLOOR = 1.0


def select_a1xc(new_ema: dict, incumbent=INCUMBENT_PDMS) -> dict:
    """``new_ema``: {step: (pdms_s0, pdms_s1)} for EXACTLY the 4 registered steps (x100 sample means)."""
    new = {int(k): (float(v[0]), float(v[1])) for k, v in new_ema.items()}
    if tuple(sorted(new)) != STEPS_X:
        raise ValueError(f"the registered A1X-C EMA snapshots are {STEPS_X}, got {sorted(new)}")
    inc = (float(incumbent[0]), float(incumbent[1]))
    mean = {s: (a + b) / 2.0 for s, (a, b) in new.items()}
    mean[INCUMBENT_STEP] = (inc[0] + inc[1]) / 2.0
    # highest mean; an exact tie goes to the EARLIER step (key = (mean, -step)); the incumbent (12,478) is the earliest of all.
    best = max(mean, key=lambda s: (mean[s], -s))
    f_inf = sum(abs(a - b) for a, b in new.values()) / len(new)
    gap = mean[24956] - mean[18717]
    thr = max(2.0 * f_inf, PLATEAU_FLOOR)
    incumbent_wins = best == INCUMBENT_STEP
    return {"chosen_step": best, "chosen_mean": mean[best], "chosen_is_incumbent": incumbent_wins,
            "navtest_read": (not incumbent_wins), "outcome_if_incumbent": "NO-SAMPLE-GAIN" if incumbent_wins else None,
            "means": {str(k): v for k, v in sorted(mean.items())},
            "F_inf": f_inf, "F_inf_definition": "mean over the 4 new EMA snapshots of |s0 - s1| (Amendment 2 line 37)",
            "plateau_gap": gap, "plateau_threshold": thr, "plateau_holds": gap <= thr,
            "plateau_definition": "EMA(24956) - EMA(18717) <= max(2 F_inf,X, 1.0) (Amendment 2 line 38)",
            "incumbent": {"step": INCUMBENT_STEP, "pdms": list(inc), "mean": mean[INCUMBENT_STEP]}}


def s1a_reading(plateau_holds: bool) -> str:
    """REFCV10_PLAN S1a, committed wording (quoted, not interpreted): what the plateau means for length."""
    return ("plateau holds -> length is saturated at this recipe; S3 trains ~4-epoch scale and the gains must come from L2/L3"
            if plateau_holds else
            "plateau fails again -> length still pays; the S3 compute ask becomes binding (>= 8 epochs)")


def band_hit(p_x: float) -> bool:
    return abs(p_x - L_D) <= BAND or abs(p_x - L_SENS) <= BAND


def outcome(rules_verdict: dict, p_x: float, r2: str) -> dict:
    """Map ``nt_decide_rules.verdict(P_X, P_A0, sep_log, sep_drive, plateau_ext)`` onto the Amendment 2 outcome names.

    ``r2`` is the MM ruling on the one unspecified cell (P_X >= L_D but A1X - A0 not separated at both clusters):
      'apply' -> reported as DATA NOT SHOWN (AMENDMENT_ACK_X2X3 R2, as for A1); 'raw' -> the rules' UNSPECIFIED_... string.
    Amendment 2 does not say whether R2 carries over to A1X-C: that is an MM decision (A1XC_READ_PLAN.md, decision 2), so there is NO default.
    """
    if r2 not in ("apply", "raw"):
        raise ValueError("r2 must be 'apply' or 'raw': the MM decides before the read whether AMENDMENT_ACK_X2X3 R2 carries over")
    v = rules_verdict["verdict"]
    unspecified = v.startswith("UNSPECIFIED")
    if unspecified and r2 == "apply":
        v = "DATA NOT SHOWN"
    if band_hit(p_x):
        return {"outcome": "BAND", "verdict_41_if_no_band": v, "note": "no verdict is drawn (Amendment 2 lines 52-55); a training-seed "
                "replicate of A1X-C (~32 Thor-h, ESTIMATED) is a named PI compute item", "r2": r2}
    return {"outcome": v, "verdict_41_if_no_band": v, "note": "", "r2": r2}
