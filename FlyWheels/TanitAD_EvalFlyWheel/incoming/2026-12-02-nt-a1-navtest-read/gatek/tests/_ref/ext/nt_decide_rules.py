#!/usr/bin/env python3
"""nt_decide_rules -- PREREG_NT_DECIDE sec. 4-5 as PURE FUNCTIONS (numbers in, verdict out).  Fills a gap: no committed code existed for the
snapshot selection, F_inf, plateau rule or the verdict table (grep over the tip, 2026-12-02: `UNDERTRAINED` / `plateau` appear in no NT file).

It computes NOTHING from data: the per-snapshot sample PDMS come from the scorer CSVs (x100 means), and the two "separated" booleans from
``navsim_bars8.pair_record`` -> ``taniteval.ci.paired_log_cluster_bootstrap`` (log_name AND nuplan_drive, B 2000, seed 0).  Frozen constants:
L_D 84.5 (AMENDMENT_ACK_NT.txt), 75.0, band 1.0, REFe 88.99 and the 84.46 method-matched line (PREREG sec. 4.2).

    python nt_decide_rules.py select --json snaps.json      # {"ema": {"1560": [s0, s1], ...}, "raw": {...}}
    python nt_decide_rules.py verdict --json v.json         # {"P": .., "P_A0": .., "sep_log": bool, "sep_drive": bool, "plateau": bool}
"""
from __future__ import annotations

import json
import sys

L_D = 84.5
L_SENS = 75.0
BAND = 1.0
REFE_FULL = 88.99
REFE_METHOD = 84.46
STEPS = (1560, 3120, 6239, 9359, 12478)


def select_snapshot(ema: dict) -> dict:
    """``ema``: {step: (pdms_s0, pdms_s1)} for EXACTLY the 5 registered steps.  Choice = highest two-seed mean; an exact tie goes to the
    EARLIER step (PREREG sec. 5).  F_inf = mean over the 5 snapshots of |s0 - s1|.  Plateau: EMA(12478) - EMA(6239) <= max(2 F_inf, 1.0)."""
    ema = {int(k): (float(v[0]), float(v[1])) for k, v in ema.items()}
    if tuple(sorted(ema)) != STEPS:
        raise ValueError(f"the registered EMA snapshots are {STEPS}, got {sorted(ema)}")
    mean = {s: (a + b) / 2.0 for s, (a, b) in ema.items()}
    best = max(STEPS, key=lambda s: (mean[s], -s))      # highest mean; ties -> smaller step
    f_inf = sum(abs(a - b) for a, b in ema.values()) / len(ema)
    gap = mean[12478] - mean[6239]
    thr = max(2.0 * f_inf, 1.0)
    return {"chosen_step": best, "chosen_mean": mean[best], "means": mean, "F_inf": f_inf, "plateau_gap": gap, "plateau_threshold": thr,
            "plateau_holds": gap <= thr}


def verdict(P: float, P_A0: float, sep_log: bool, sep_drive: bool, plateau: bool, l_d: float = L_D) -> dict:
    """PREREG sec. 4.1 table + 4.2 shares + 4.3 band.  P = A1's primary (two-seed mean; two training seeds if A1r exists)."""
    sep = bool(sep_log and sep_drive)
    needs_a1r = abs(P - l_d) <= BAND or abs(P - L_SENS) <= BAND
    if P >= l_d:
        v = "DATA" if sep else "UNSPECIFIED_P_AT_OR_ABOVE_LINE_BUT_A1_MINUS_A0_NOT_SEPARATED"   # the prereg table has no row for this cell
    elif P <= L_SENS and plateau:
        v = "SENSORS/BACKBONE"
    elif not plateau:
        v = "UNDERTRAINED"
    else:
        v = "BOTH"
    d_share = (P - P_A0) / (REFE_FULL - P_A0)
    dm_share = (P - P_A0) / (REFE_METHOD - P_A0)
    reading = ("keep the refc trunk, port the PDM scorer first" if dm_share >= 0.8 else
               "adopt REFe's backbone and multi-camera input (architecture change; PI)" if dm_share < 0.5 else
               "both: A2 / E-FOV is the next experiment before any backbone switch")
    return {"verdict": v, "needs_A1r_replicate": needs_a1r, "D": d_share, "D_M": dm_share, "D_M_reading": reading,
            "residual": REFE_FULL - P, "L_D": l_d}


def x3_outcome(cost: float, separated: bool, floor: float) -> str:
    """PREREG_X3 sec. 4.  cost = PDMS(unknocked) - PDMS(knocked), two-seed mean; floor = the inference floor (mean |s0 - s1|)."""
    thr = max(2.0 * floor, 0.5)
    if separated and cost > 0:
        return "COST_SEPARATED_LOADBEARING"
    if separated and cost < 0:
        return "GAIN_SEPARATED_BRANCH_HURTS"
    if abs(cost) < thr:
        return "NOTHING_BELOW_FLOOR"
    return "INCONCLUSIVE_ABOVE_THRESHOLD_NOT_SEPARATED"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd, path = argv[0], argv[argv.index("--json") + 1]
    d = json.load(open(path, encoding="utf-8"))
    out = select_snapshot(d["ema"]) if cmd == "select" else verdict(**d)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
