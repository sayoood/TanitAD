#!/usr/bin/env python3
"""L3-SH navtest decision read (PREREG_L3SH_L2.md sec 4-5).  WIRING SKETCH: `read_core` is unit-tested on synthetic arrays; the CLI has NOT run on real data.
Needs NO new GPU pass: Level 2's navtest seam dump already holds, per token, the full-pool L2_s0 / L2_s1 logits [N,64,6] and picks (`logits_s0`, `k_s0`, `logits_s1`, `k_s1`, `k_ship` = C1's pick),
and the banked C1 proposals npz holds the executed 8-pose plans (`proposals` [N,64,8,3]; Level 2's CTRL-DET makes the dump's proposals bit-equal to it).

    l3sh_read.py --frozen FROZEN_PARAMS_L3SH.json --frozen-sha256 <hex> --dump <l2_dump.npz> --banked-props <stage2_p5c_c1.proposals.npz> \
                 --tables full_C1_s0of2.jsonl full_C1_s1of2.jsonl --out L3SH_READ.json --picks-out l3sh_picks.json [--expect-n 12146]

Refuses (rc 2): frozen sha mismatch / fit_outcome != PASS-CV / a frozen EP-GEOM or l3sh file differs from its recorded sha256 / incomplete or mis-joined navtest set.
M4 (the four families) and CTRL-T(c) need the confirmation seam: `l3sh_picks.json` -> `l2_nav_arms.build_arm_files(..., k=<picks>, name="l3sh", ...)` -> the chain's step 6 with NEW=l3sh (HANDOFF.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3sh_lib as LIB  # noqa: E402

EL = LIB.EL
C1_PDMS_X100 = 92.55477798611808         # MODEL_REGISTRY 14.6 (C1, 12,146 tokens, T1)
F_REFE = 0.1158                          # PREREG_LEVEL2 sec 5
GOAL = 94.55
SUBS6 = ("nc", "dac", "ttc", "ep", "c", "ddc")
JUDGED = ("nc", "dac", "ttc", "ep", "c")


def _lookup(rows, key, pick):
    ar = np.arange(len(rows))
    return np.array([r["tr"][key] for r in rows], np.float64)[ar, pick]


def _cis(B, rows, new, old):
    d = {"pdms": B.ci((_lookup(rows, "pdms", new) - _lookup(rows, "pdms", old)) * 100)}
    d["sub"] = {k: B.ci((_lookup(rows, k, new) - _lookup(rows, k, old)) * 100) for k in SUBS6}
    return d


def read_core(rows, props8, logits0, pick0, logits1, pick1, fz, *, n_boot=EL.NBOOT, c1_expect=C1_PDMS_X100) -> dict:
    """rows: the banked C1 table rows (token, log, pick, tr{pdms,nc,dac,ttc,ep,c,ddc -> [64]}), aligned with props8 [n,64,8,3], and the L2_s0 / L2_s1 full-pool logits and picks.
    Primary comparator = the ADOPTED L2_s0 pick; C1 reported beside it.  Returns the report dict (outcome ADOPT-PENDING-SEAM at best: M4 and CTRL-T(c) are the seam's)."""
    _, _, D = LIB.l2_modules()
    n = len(rows)
    ar = np.arange(n)
    c1 = np.array([r["pick"] for r in rows], np.int64)
    pick0, pick1 = np.asarray(pick0, np.int64), np.asarray(pick1, np.int64)
    s, t = fz["surrogate"], fz["tau"]
    new0 = EL.select(logits0, props8, pick0, s, t)
    new1 = EL.select(logits1, props8, pick1, s, t)
    B = EL.Boot([r["log"] for r in rows], n_boot=n_boot)
    pd = lambda k: _lookup(rows, "pdms", k)          # noqa: E731
    ctrl = {"CTRL-ID": bool(np.array_equal(EL.select(logits0, props8, pick0, s, 1.5), pick0) and np.array_equal(EL.select(logits0, props8, pick0, s, np.inf), pick0)),
            "CTRL-PICK_eq_agg32_argmax": bool(np.array_equal(D.select(np.asarray(logits0, np.float32)), pick0) and np.array_equal(D.select(np.asarray(logits1, np.float32)), pick1)),
            "CTRL-TAB": bool(abs(pd(c1).mean() * 100 - c1_expect) < 1e-6), "CTRL-TAB_value": float(pd(c1).mean() * 100),
            "CTRL-RED_rate": float((EL.select(logits0, props8, pick0, s, t, roll=1) != new0).mean())}
    ctrl["CTRL-RED"] = bool(ctrl["CTRL-RED_rate"] >= 0.01)
    ctrl["CTRL-CODE"] = LIB.ctrl_code()["pass"]
    valid = all(v for k, v in ctrl.items() if isinstance(v, bool))
    m_l2, m_c1 = _cis(B, rows, new0, pick0), _cis(B, rows, new0, c1)
    m_s1 = _cis(B, rows, new1, pick1)
    F = abs(pd(pick0).mean() - pd(pick1).mean()) * 100
    bar_p2 = 2 * max(F, F_REFE)
    d0 = (pd(new0) - pd(pick0)) * 100
    ul = np.array(sorted(set(r["log"] for r in rows)))
    half = np.isin(np.array([r["log"] for r in rows]), ul[::2])
    adverse = lambda m: [k for k in JUDGED if m["sub"][k]["hi"] < 0]      # noqa: E731
    p1, p2 = m_l2["pdms"]["lo"] > 0, m_l2["pdms"]["point"] >= bar_p2
    g_ok = not adverse(m_l2)
    r_halves = bool(d0[half].mean() > 0 and d0[~half].mean() > 0)
    r_s1 = bool(m_s1["pdms"]["point"] > 0 and m_s1["pdms"]["hi"] >= 0 and not adverse(m_s1))
    r_ok = r_halves and r_s1
    if not valid:
        outcome = "INVALID"
    elif m_l2["pdms"]["hi"] < 0 or not g_ok:
        outcome = "ADVERSE"
    elif p1 and p2 and g_ok and r_ok:
        outcome = "ADOPT-PENDING-SEAM"
    elif p1:
        outcome = "SEPARATED-SMALL"
    else:
        outcome = "NULL"
    return {"tier": "T1 (banked C1 64-proposal tracked table, lookup at the pick)", "estimator": f"paired log-cluster bootstrap, {n_boot} draws, seed {EL.SEED}, 95% percentile, full_set means; answers 'another draw of LOGS' only",
            "n": n, "frozen": {"surrogate": s, "tau": t}, "M1_vs_L2s0_x100": m_l2["pdms"], "M2_vs_L2s0_x100": m_l2["sub"], "vs_C1_reported_x100": {"pdms": m_c1["pdms"], "sub": m_c1["sub"]},
            "replicate_L2s1_x100": {"pdms": m_s1["pdms"], "sub": m_s1["sub"]},
            "bars": {"P1": bool(p1), "P2": bool(p2), "P2_bar": bar_p2, "F_L2_s0_vs_s1": F, "G": bool(g_ok), "G_adverse": adverse(m_l2), "R_halves": r_halves, "R_L2s1": r_s1},
            "M5": {"switch_rate_vs_L2s0": float((new0 != pick0).mean()), "L2s0_pdms_x100": float(pd(pick0).mean() * 100), "rule_pdms_x100": float(pd(new0).mean() * 100), "C1_pdms_x100": float(pd(c1).mean() * 100)},
            "controls": ctrl, "outcome": outcome, "goal_status": "BELOW GOAL (94.55)" if pd(new0).mean() * 100 < GOAL else "AT/ABOVE GOAL", "picks": new0.tolist()}


def load_rows(paths):
    rows = []
    for p in paths:
        for ln in open(p):
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--frozen-sha256", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--banked-props", required=True)
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks-out", required=True)
    ap.add_argument("--expect-n", type=int, default=12146)
    a = ap.parse_args(argv)
    if LIB.sha256_file(a.frozen) != a.frozen_sha256.lower():
        print("REFUSE: FROZEN_PARAMS_L3SH sha256 mismatch")
        return 2
    fz = json.load(open(a.frozen))
    if fz["fit_outcome"] != "PASS-CV":
        print(f"REFUSE: fit_outcome {fz['fit_outcome']} (no navtest decision read)")
        return 2
    bad = [n for n, h in fz["code_sha256"].items() if LIB.sha256_file(os.path.join(HERE, n)) != h] + ([] if LIB.ctrl_code()["pass"] else ["epgeom_frozen"])
    if bad:
        print("REFUSE: code differs from the frozen record", bad)
        return 2
    rows = load_rows(a.tables)
    dz, bp = np.load(a.dump, allow_pickle=False), np.load(a.banked_props, allow_pickle=False)
    di = {str(t): i for i, t in enumerate(dz["token"])}
    bi = {str(t): i for i, t in enumerate(bp["token"])}
    miss = [r["token"] for r in rows if r["token"] not in di or r["token"] not in bi]
    if miss or len(rows) != a.expect_n:
        print(f"REFUSE: incomplete or wrong n: rows={len(rows)} expect={a.expect_n} missing={len(miss)}")
        return 2
    I = np.array([di[r["token"]] for r in rows])
    J = np.array([bi[r["token"]] for r in rows])
    rep = read_core(rows, bp["proposals"][J], dz["logits_s0"][I], dz["k_s0"][I], dz["logits_s1"][I], dz["k_s1"][I], fz)
    rep["controls"]["CTRL-JOIN"] = bool(np.array_equal(dz["k_ship"][I], np.array([r["pick"] for r in rows])))     # the dump's C1 pick == the table's C1 pick
    if not rep["controls"]["CTRL-JOIN"]:
        rep["outcome"] = "INVALID"
    picks = rep.pop("picks")
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    json.dump({r["token"]: int(k) for r, k in zip(rows, picks)}, open(a.picks_out, "w"))
    print(json.dumps({k: rep[k] for k in ("M1_vs_L2s0_x100", "bars", "controls", "outcome")}, indent=1, default=float))
    return 0 if rep["outcome"] != "INVALID" else 3


if __name__ == "__main__":
    raise SystemExit(main())
