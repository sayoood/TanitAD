#!/usr/bin/env python3
"""test_controls.py -- the sec. 5 controls of AMENDMENT_D7_JOINT.md that need no real heads, on the REAL oracle data (navtest table + gate-F2 merged dump),
plus a red run for each (a deliberately broken compose must make the control FAIL).  Plain asserts, no pytest.  Exit non-zero on any FAIL.
usage: test_controls.py [--scratch DIR] [--out JSON]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_read as J  # noqa: E402
from oracle_inproc import inproc_from_f2  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)
    return bool(cond)


def compose_or(a, b):
    return np.asarray(a, bool) | np.asarray(b, bool)


def compose_va_only(a, b):
    return np.asarray(b, bool)


def compose_vt_only(a, b):
    return np.asarray(a, bool)


def compose_nand(a, b):
    return ~(np.asarray(a, bool) & np.asarray(b, bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="F:/vagt_run/tmp/joint_bj1/oracle_out")
    ap.add_argument("--out", default=str(HERE / "logs" / "CONTROLS_real.json"))
    a = ap.parse_args()
    Path(a.scratch).mkdir(parents=True, exist_ok=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c1 = J.load_navtest_c1()
    print(f"C1 loaded: {c1.N} tokens, {len(set(c1.logs))} logs, mean ship PDMS x100 {c1.pd_ship.mean() * 100:.4f} ({time.time() - t0:.0f}s)", flush=True)
    check("C1 table: 12,146 tokens / 136 logs / mean 92.5548", c1.N == 12146 and len(set(c1.logs)) == 136 and abs(c1.pd_ship.mean() * 100 - 92.5548) < 5e-5)
    orc = J.load_oracle_bits(J.F2_MERGED, c1)
    B = J.Boot(c1.logs)
    inproc = inproc_from_f2(c1, J.F2_MERGED, a.scratch, J.F2_SCRIPT, J.sha256_file)
    print(f"oracle in-process done ({time.time() - t0:.0f}s); its own controls: {inproc['_controls_pass_of_oracle']}", flush=True)
    check("oracle (ttc_analyse_f2.py in-process) own controls ALL PASS", inproc["_controls_pass_of_oracle"]["ALL"] is True)
    rep = {"c1_n": c1.N}

    # ---- CTRL-J-ORACLE (green)
    r = J.ctrl_j_oracle(c1, orc, B, inproc)
    rep["CTRL-J-ORACLE"] = r
    for cell, c in r["cells"].items():
        check(f"CTRL-J-ORACLE {cell}: dPDMS {c['pdms_point']:+.9f} vs in-process {c['inproc_pdms_point']:+.9f} (|d| {c['abs_diff_point']:.2e}), per-token max {c['max_abs_diff_per_token_gain']:.2e}, "
              f"switched {c['n_switched']} ({c['better']}/{c['worse']}) counts_equal={c['counts_equal']} sec0_literal_ok={c['sec0_literal_ok']}", c["pass"])
    check("CTRL-J-ORACLE (all four cells)", r["pass"] is True)

    # ---- CTRL-J-ORACLE (red): wrong compositions must FAIL
    red = {}
    for nm, fn in (("OR", compose_or), ("VA_only", compose_va_only), ("VT_only", compose_vt_only), ("NAND", compose_nand)):
        rr = J.ctrl_j_oracle(c1, orc, B, inproc, compose=fn)
        red[nm] = {"pass": rr["pass"], "cells": {k: {"pdms_point": c["pdms_point"], "n_switched": c["n_switched"], "abs_diff_point": c["abs_diff_point"]} for k, c in rr["cells"].items()}}
        check(f"RED CTRL-J-ORACLE with compose={nm} must FAIL (and does: pass={rr['pass']})", rr["pass"] is False,
              {k: round(c["pdms_point"], 3) for k, c in rr["cells"].items()})
    rep["CTRL-J-ORACLE_red"] = red

    # ---- CTRL-J-REG (green + red)
    g = J.ctrl_j_reg(c1, orc, B)
    rep["CTRL-J-REG"] = g
    for rn, x in g["by_ranking"].items():
        check(f"CTRL-J-REG {rn}: permuted-VT gain {x['gain_permuted_vt']:+.4f} < J-ORACLE {x['gain_oracle']:+.4f} (change {x['change']:+.4f}; DAC {x['dac_oracle']:+.3f} -> {x['dac_permuted']:+.3f})", x["lower"])
    check("CTRL-J-REG (both rankings) and the reader reports the change", g["pass"] is True and set(g["reported_change"]) == set(J.RANKINGS))
    gr = J.ctrl_j_reg(c1, orc, B, compose=compose_va_only)     # a reader that ignores VT's bits
    rep["CTRL-J-REG_red_VA_only"] = gr["by_ranking"]
    check(f"RED CTRL-J-REG with a reader that ignores VT's bits must FAIL (pass={gr['pass']}, changes {[round(v, 6) for v in gr['reported_change'].values()]})", gr["pass"] is False)
    g2 = J.ctrl_j_reg(c1, orc, B, seed=J.REG_SEED + 1)
    check("CTRL-J-REG under a second seed is also lower (not a lucky permutation)", g2["pass"] is True, {k: round(v, 4) for k, v in g2["reported_change"].items()})

    # ---- CTRL-J-C1 (green + red)
    c = J.ctrl_j_c1(c1)
    rep["CTRL-J-C1"] = c
    check(f"CTRL-J-C1 R_A (agg32): all-pass => C1's pick on {c['by_ranking']['agg32']['all_pass_equal_C1']} / {c1.N}", c["by_ranking"]["agg32"]["all_pass_equal_C1"] == c1.N)
    check(f"CTRL-J-C1-NONE both rankings: no survivor => C1's pick on {c['by_ranking']['agg32']['none_survive_equal_C1']} / {c1.N} (agg32), {c['by_ranking']['prog']['none_survive_equal_C1']} / {c1.N} (prog)",
          all(c["by_ranking"][rn]["none_survive_equal_C1"] == c1.N for rn in J.RANKINGS))
    check("CTRL-J-C1 verdict (R_A all-pass + zero-survivor limit)", c["pass"] is True)
    print(f"FLAG (not a pass or a fail): under R_G=prog the all-pass joint differs from C1's pick on {c['by_ranking']['prog']['all_pass_n_differ']} / {c1.N} tokens", flush=True)
    rng = np.random.default_rng(1)
    c_bad = J.ctrl_j_c1(c1, force=lambda shape: rng.random(shape) > 0.5)
    check(f"RED CTRL-J-C1 with a checker that does not pass everything must FAIL (pass={c_bad['pass']}, equal {c_bad['by_ranking']['agg32']['all_pass_equal_C1']} / {c1.N})", c_bad["pass"] is False)
    c_nand = J.ctrl_j_c1(c1, compose=compose_nand)
    check(f"RED CTRL-J-C1 with compose=NAND must FAIL (pass={c_nand['pass']})", c_nand["pass"] is False)

    # ---- CTRL-J-T: PENDING without a harness CSV (absent is never PASS)
    t = J.ctrl_j_t(None, c1, c1.kship)
    check("CTRL-J-T with no CSV reads PENDING (pass is None, never True)", t["pass"] is None)
    rep["CTRL-J-T"] = t

    # ---- reader end to end on the oracle arms (J-ORACLE as J, a row-permuted VT as the X arm) -- plumbing, NOT a result
    vt = J.tracked_dac_ok(c1)
    perm = np.random.default_rng(J.REG_SEED).permutation(c1.N)
    parts = {"J": (vt, orc["d0m"]), "J-r": (vt, orc["d0m"]), "J-SHUF": (vt[perm], orc["d0m"]), "J-ORACLE": (vt, orc["d0m"])}
    res = J.read_joint(c1, parts, R_star="agg32", B=B, oracle_bits=orc, controls={"CTRL-J-ORACLE": r, "CTRL-J-REG": g, "CTRL-J-C1": c})
    res.pop("_picks")
    sh = res["share"]["d0m"]["share_J_over_oracle"]["point"]
    check(f"read_joint plumbing (oracle bits as J): dPDMS {res['arms']['J']['pdms']['point']:+.3f}, share vs d0m {sh:.6f} (must be 1), goal {res['goal_status']['c1_plus_J']:.4f}", abs(sh - 1.0) < 1e-12)
    rep["read_joint_plumbing_oracle_as_J"] = {"outcome": res["outcome"], "J_pdms": res["arms"]["J"]["pdms"], "share": res["share"], "NOT_A_RESULT": "oracle bits fed as J: plumbing only"}
    rep["elapsed_s"] = time.time() - t0
    nf = sum(1 for _, ok in RESULTS if not ok)
    rep["n_checks"], rep["n_fail"] = len(RESULTS), nf
    Path(a.out).write_text(json.dumps(rep, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))), encoding="utf-8")
    print(f"\n{len(RESULTS) - nf} / {len(RESULTS)} PASS, {nf} FAIL, {rep['elapsed_s']:.0f}s -> {a.out}")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
