#!/usr/bin/env python3
"""REGRET-L2's decomposition (the rule `regretl2/regret_l2.py::decompose`, = PLAN_REFE_9455 sec 1.2 / `raw/2026-11-26-refe-next/oracle_decomp.py`), in two forms:

  * pool form  : `pool_regret(lab, picks, log)`  -> regret_l2.summarize-style shares on the Level 2 judge pool (descriptive, feeds PREREG_SSPOOL section 9; never decides T)
  * NAVTEST form (PREREG_SSPOOL 5, clause T, R6): `t_clause(lab, pick_comp, pick_ss, log)`  ->
        b_i = best-of-64 table PDMS; r_i(k) = b_i - pdms_i(k); c_i(k) = the FIRST term in (nc, dac, ddc, ttc, ep, c) on which proposal k is worse than the best-of-64 proposal (tol 1e-9)
        D_t,i = r_i(comp)*[c_i(comp) = t] - r_i(SS)*[c_i(SS) = t]        for each of the six terms t
        D_resid,i = Delta0,i - sum_t D_t,i                                (regret below the 1e-9 charge tolerance; |.| <= 1e-9 per token, asserted)
        T fires iff mean(D_ttc) > 0 AND CI-lo(mean(Delta0,i - D_ttc,i)) <= 0, on the SAME bootstrap draws as Delta0 (one `Boot` object).
    The six D_t,i sum to Delta0,i exactly up to D_resid (reported, tested: sum_t D_t + D_resid == Delta0 to 1e-12, and a pick compared with itself gives all zeros).

`decompose` is a VERBATIM copy of regret_l2.decompose (tests/test_ssp_read.py compares it with the original when `E:/Projects/TanitAD-artifacts/regretl2/regret_l2.py` is readable).
"""
from __future__ import annotations

import numpy as np

import ssp_read_common as RC

ORDER = ("nc", "dac", "ddc", "ttc", "ep", "c")
SAFETY = ("nc", "dac", "ddc", "ttc")
TOL = 1e-9


def decompose(lab: dict, pick: np.ndarray) -> dict:
    """lab: pdms + ORDER keys, each [n,64]; pick: [n] int.  regret [n] and cause [n] (index into ORDER, -1 = no regret, len(ORDER) = regret with no worse sub-score)."""
    pd = np.asarray(lab["pdms"], np.float64)
    n = pd.shape[0]
    ar = np.arange(n)
    pick = np.asarray(pick, np.int64)
    j = pd.argmax(1)                                   # first index of the max, as pd.index(m)
    reg = pd[ar, j] - pd[ar, pick]
    cause = np.full(n, -1, np.int64)
    has = reg > TOL
    open_ = has.copy()
    for c, k in enumerate(ORDER):
        v = np.asarray(lab[k], np.float64)
        worse = open_ & (v[ar, pick] < v[ar, j] - TOL)
        cause[worse] = c
        open_ &= ~worse
    cause[open_] = len(ORDER)
    return {"regret": reg, "cause": cause, "oracle": j}


def pool_regret(lab: dict, pick: np.ndarray, log: np.ndarray) -> dict:
    """Shares of the regret by first-worse term (point values + the regret_l2 EP / safety grouping), descriptive."""
    d = decompose(lab, pick)
    reg, cause = d["regret"], d["cause"]
    n = len(reg)
    tot = float(reg.sum())
    names = list(ORDER) + ["none"]
    per = {k: {"tokens": int((cause == c).sum()), "regret_x100": float(100 * reg[cause == c].sum() / n), "share": float(reg[cause == c].sum() / tot) if tot > 0 else 0.0} for c, k in enumerate(names)}
    return {"n": n, "mean_regret_x100": float(100 * tot / n), "by_first_worse_term": per, "ep_share": per["ep"]["share"],
            "safety_share": float(sum(per[k]["share"] for k in SAFETY)), "pick_pdms_x100": float(100 * np.asarray(lab["pdms"], np.float64)[np.arange(n), np.asarray(pick)].mean())}


def t_clause(lab: dict, pick_comp: np.ndarray, pick_ss: np.ndarray, log, boot=None) -> dict:
    """Clause T on the navtest picks (see module doc).  `lab` = the banked tables' tracked terms, each [n,64] on the 0..1 scale.  Everything is returned x100 (PDMS units)."""
    n = len(pick_comp)
    ar = np.arange(n)
    pd = np.asarray(lab["pdms"], np.float64)
    dc, ds = decompose(lab, pick_comp), decompose(lab, pick_ss)
    delta = pd[ar, np.asarray(pick_ss)] - pd[ar, np.asarray(pick_comp)]
    Dt = {}
    for c, t in enumerate(ORDER):
        Dt[t] = dc["regret"] * (dc["cause"] == c) - ds["regret"] * (ds["cause"] == c)
    resid = delta - sum(Dt.values())
    max_resid = float(np.abs(resid).max()) if n else 0.0
    if max_resid > TOL * 1.0001:
        raise ValueError(f"T decomposition does not close: max |Delta0,i - sum_t D_t,i| = {max_resid:.3e} > {TOL}")
    bt = boot if boot is not None else RC.R.Boot(list(log))
    d0 = bt.ci(delta * 100.0)
    dttc = bt.ci(Dt["ttc"] * 100.0)
    rest = bt.ci((delta - Dt["ttc"]) * 100.0)
    fires = bool(dttc["point"] > 0 and rest["lo"] <= 0)
    return {"T_fires": fires, "rule": "mean(D_ttc) > 0 AND CI-lo(mean(Delta0 - D_ttc)) <= 0, same bootstrap draws as Delta0 (PREREG_SSPOOL 5, R6)",
            "Delta0": d0, "D_ttc": dttc, "Delta0_minus_D_ttc": rest,
            "D_by_term": {t: bt.ci(Dt[t] * 100.0) for t in ORDER}, "max_abs_residual": max_resid,
            "n_tokens_comp_charged_ttc": int(((dc["cause"] == ORDER.index("ttc"))).sum()), "n_tokens_ss_charged_ttc": int(((ds["cause"] == ORDER.index("ttc"))).sum()),
            "mean_regret_x100": {"comp": float(100 * dc["regret"].mean()), "ss": float(100 * ds["regret"].mean())}, "n": int(n)}
