"""Numpy-only tests of vagt_check_run (tau rule, ranking guard, ladder, controls, refusals) with hand-computed toy answers, plus the analysis-path identity against gate F2.

  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q tests/test_analysis.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vagt_check_run as V  # noqa: E402

GRID = V.GRID


# ------------------------------------------------------------------ tau rule (hand-computed)
def test_tau_step1_largest_tau_meeting_target_inclusive_boundary():
    # n_vis = 20; target 0.25 -> miss <= 5.  miss = [0,0,1,2,3,4,5,6,8,12] over (0.05 ... 0.90): 5/20 = 0.25 exactly at tau 0.60 (inclusive), 6/20 at 0.70 fails.
    r = V.tau_rule(GRID, [0, 0, 1, 2, 3, 4, 5, 6, 8, 12], 20, [50] * 10, 100, 0)
    assert r["status"] == "TARGET" and r["tau"] == 0.60 and r["e_miss_vis"] == 0.25


def test_tau_step1_not_monotone_input_still_takes_largest():
    r = V.tau_rule(GRID, [9, 0, 9, 9, 9, 9, 9, 9, 3, 9], 20, [1] * 10, 100, 0)           # only 0.10 and 0.80 meet (<= 5): the LARGEST is 0.80
    assert r["tau"] == 0.80


def test_tau_step2_smallest_tau_within_fa_budget_exact_boundary():
    # no tau meets the miss target (all 6/20 = 0.30).  floor = 3/100.  cap = 0.20 + 0.03 = 0.23.  fa = [60,50,40,30,25,23,20,10,5,1] -> fa <= 23 from 0.50 (23/100 == 0.23, inclusive).
    r = V.tau_rule(GRID, [6] * 10, 20, [60, 50, 40, 30, 25, 23, 20, 10, 5, 1], 100, 3)
    assert r["status"] == "TARGET_MISSED" and r["tau"] == 0.50 and abs(r["e_fa"] - 0.23) < 1e-15
    r2 = V.tau_rule(GRID, [6] * 10, 20, [60, 50, 40, 30, 25, 24, 20, 10, 5, 1], 100, 3)     # 24/100 > 0.23 -> the next tau that fits is 0.60
    assert r2["tau"] == 0.60


def test_tau_step3_cal_null_and_loud_failure_on_empty_vis():
    r = V.tau_rule(GRID, [6] * 10, 20, [90] * 10, 100, 3)
    assert r["status"] == "CAL-NULL" and r["tau"] is None
    with pytest.raises(ValueError):
        V.tau_rule(GRID, [0] * 10, 0, [0] * 10, 100, 0)


# ------------------------------------------------------------------ toy C1 set for the guard
def toy_c1(n_logs=10, per=4):
    N = n_logs * per
    S = np.full((N, 64, 6), -10.0, np.float32)
    # columns (nc, dac, ep, ttc, c).  p0: agg32-best (ep 0.5, ttc/c saturated); p1: pdac*p_ep-best (ep 0.88, ttc 0.12); p2: filler
    S[:, 0, :5] = [10, 10, 0, 10, 10]
    S[:, 1, :5] = [10, 10, 2, -2, 10]
    S[:, 2, :5] = [10, 10, -1, -3, 10]
    kship = np.zeros(N, int)
    T = {m: np.ones((N, 64)) for m in V.METRICS}
    logs = [f"log{i // per}" for i in range(N)]
    c1 = V.C1Set("toy", [f"t{i}" for i in range(N)], logs, S, kship, T)
    assert (V.agg32(S).argmax(1) == 0).all()
    assert (V.ranking(S, "pdac*p_ep").argmax(1) == 1).all()
    return c1


def test_toy_rankings_hand_computed():
    c1 = toy_c1()
    a = V.agg32(c1.S)[0]
    assert abs(a[0] - (5 * 0.5 + 5 * 1 + 2 * 1) / 12) < 1e-3 and abs(a[1] - (5 * 0.8808 + 5 * 0.1192 + 2) / 12) < 1e-3


def test_guard_picks_rp_when_all_three_hold():
    c1 = toy_c1()
    c1.T["pdms"][:, 1] = 1.3                                                       # p1 +0.3 PDMS over the ship pick everywhere
    ok = np.ones((c1.N, 64), bool)
    g = V.ranking_guard(c1, ok, True, V.Boot(c1.logs, n_boot=500))
    assert g["R_star"] == "pdac*p_ep" and g["g1"] and g["g2"] and g["g3"]
    assert abs(g["gain_pdac_p_ep"] - 30.0) < 1e-9 and g["gain_agg32"] == 0.0


def test_guard_g1_false_forces_agg32():
    c1 = toy_c1()
    c1.T["pdms"][:, 1] = 1.3
    g = V.ranking_guard(c1, np.ones((c1.N, 64), bool), False, V.Boot(c1.logs, n_boot=500))
    assert g["R_star"] == "agg32"


def test_guard_g2_false_when_rp_gain_lower():
    c1 = toy_c1()
    c1.T["pdms"][:, 1] = 0.9                                                       # R_P loses 10 points, R_A (picks the ship) gains 0
    g = V.ranking_guard(c1, np.ones((c1.N, 64), bool), True, V.Boot(c1.logs, n_boot=500))
    assert g["g2"] is False and g["R_star"] == "agg32"


def test_guard_fabricated_rp_win_with_new_separated_worse_row_gives_agg32():
    c1 = toy_c1()
    c1.T["pdms"][:, 1] = 1.3                                                       # a clear R_P win ...
    c1.T["ttc"][:, 1] = 0.0                                                        # ... that breaks TTC in every token
    g = V.ranking_guard(c1, np.ones((c1.N, 64), bool), True, V.Boot(c1.logs, n_boot=500))
    assert g["g1"] and g["g2"] and g["g3"] is False and g["g3_new_separated_worse"] == ["ttc"]
    assert g["R_star"] == "agg32"


def test_guard_g3_tolerates_a_worse_row_that_agg32_has_too():
    c1 = toy_c1()
    c1.T["pdms"][:, 1] = 1.3
    c1.T["ttc"][:, 1] = 0.0
    ok = np.ones((c1.N, 64), bool)
    ok[:, 0] = False                                                               # the checker vetoes C1's pick: agg32 now also moves to p1 (the best survivor) and shares the TTC drop
    g = V.ranking_guard(c1, ok, True, V.Boot(c1.logs, n_boot=500))
    assert g["g3"] is True and g["R_star"] == "pdac*p_ep"


# ------------------------------------------------------------------ pick rule, CTRL-ID, monotonicity
def test_pick_from_all_vetoed_gives_c1_pick():
    c1 = toy_c1()
    k = V.pick_from(np.zeros((c1.N, 64), bool), V.agg32(c1.S), c1.kship)
    assert (k == c1.kship).all()


def test_ctrl_id_toy_passes_and_detects_a_broken_pick():
    c1 = toy_c1()
    assert V.ctrl_id(c1)["PASS"] is True
    c1.kship = np.ones(c1.N, int)                                                  # k_ship no longer the argmax of agg32 -> the empty-set identity must FAIL
    c1.pd_ship = c1.T["pdms"][c1.ar, c1.kship]
    assert V.ctrl_id(c1)["PASS"] is False


def test_ctrl_mono_tau_violation_detected():
    nc = {t: np.ones((3, 64), np.float32) for t in (0.1, 0.2, 0.3)}
    ttc = {t: np.ones((3, 64), np.float32) for t in (0.1, 0.2, 0.3)}
    nc[0.1][0, :5] = 0                                                             # veto set at 0.1 has 5; at 0.2 add a proposal vetoed ONLY at the higher tau
    nc[0.2][0, :5] = 0
    assert V.ctrl_mono_tau(nc, ttc)["PASS"] is True
    nc[0.3][1, 7] = 0                                                              # vetoed at tau 0.3 but not at 0.2 / 0.1: a monotonicity violation
    r = V.ctrl_mono_tau(nc, ttc)
    assert r["PASS"] is False and r["violations"] == 1


def test_ctrl_mono_map_superset():
    a, b = np.ones((2, 64), np.float32), np.ones((2, 64), np.float32)
    a[0, 3] = 0
    b[0, 3] = 0
    b[1, 9] = 0                                                                    # MF-T vetoes more: fine
    assert V.ctrl_mono_map(a, a, b, b)["PASS"] is True
    b[0, 3] = 1                                                                    # MF-T misses a map-logic veto: violation
    assert V.ctrl_mono_map(a, a, b, b)["PASS"] is False


def test_c_shuf_and_c_shift_rules():
    assert V.c_shuf(0.2, 0.5)["PASS"] and not V.c_shuf(0.25, 0.5)["PASS"]            # strictly < 0.5 x
    assert V.c_shift(0.4, 1.0)["PASS"] and not V.c_shift(0.5, 1.0)["PASS"]


def test_next_arm_rule():
    assert V.next_arm_label(0.1, 0.3, 1.0) == "PERCEPTION-LIMITED"
    assert V.next_arm_label(0.4, 0.3, 1.0) == "FORECAST-LIMITED"
    assert V.next_arm_label(0.6, 0.3, 1.0).startswith("TRANSFER-LIMITED")


# ------------------------------------------------------------------ ladder
def flags(P1=True, P2=True, M=True, g_bad=(), hi=1.0):
    return {"P1": P1, "P2": P2, "M": M, "G": {m: (m not in g_bad) for m in V.SUBSCORES}, "pdms_ci_hi": hi}


def lad(va, var=None, **kw):
    d = dict(controls_ok=True, f2_stands=True, calib_status="TARGET", va=va, va_r=var or flags(), x_meets_p1=False, ctrl_t_pass=True, families_ok=True)
    d.update(kw)
    return V.outcome_ladder(**d)["outcome"]


def test_ladder_every_branch():
    assert lad(flags(), x_meets_p1=True).startswith("1 INVALID")
    assert lad(flags(), controls_ok=False).startswith("1 INVALID")
    assert lad(flags(), f2_stands=False).startswith("2 F2-STOP")
    assert lad(flags(), calib_status="CAL-NULL (step 4)").startswith("3 CAL-NULL")
    assert lad(flags(hi=-0.1, P1=False)).startswith("4 ADVERSE")
    assert lad(flags(g_bad=("ttc",))).startswith("4 ADVERSE")
    assert lad(flags(g_bad=("dac", "nc"))).startswith("4 ADVERSE")                  # DAC plus another row is ADVERSE, not TRADE-DAC
    assert lad(flags(g_bad=("dac",))).startswith("5 TRADE-DAC")
    assert lad(flags(P1=False, M=False)).startswith("6 NULL")
    assert lad(flags(P1=False, P2=False)).startswith("7 MECHANISM-SMALL")
    assert lad(flags(), var=flags(P1=False)).startswith("8 SINGLE-SEED")
    assert lad(flags(), ctrl_t_pass=False).startswith("9 ADOPT-CANDIDATE")
    assert lad(flags(), families_ok=False).startswith("9 ADOPT-CANDIDATE")
    assert lad(flags()).startswith("10 ADOPT")
    assert lad(flags(P1=True, M=False)).startswith("UNNAMED")


def test_ladder_pending_controls_is_provisional_never_pass():
    r = V.outcome_ladder(controls_ok=None, f2_stands=True, calib_status="TARGET", va=flags(), va_r=flags(), x_meets_p1=False, ctrl_t_pass=False, families_ok=False)
    assert r["notes"] and r["outcome"].startswith("9")


def test_r_ignores_dac_for_the_replicate():
    var = flags(g_bad=("dac",))
    assert lad(flags(), var=var).startswith("10 ADOPT")                             # D6: R holds on every sub-score other than DAC


# ------------------------------------------------------------------ refusals
def test_require_calib_refusals(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        V.require_calib(tmp_path / "nope.json", "x")
    p = tmp_path / "CALIB.json"
    p.write_text(json.dumps({"card_sha256": V.CARD_SHA, "navtest_allowed": True, "full_hc40_list": True}))
    sha = V.sha256_file(p)
    with pytest.raises(SystemExit, match="mismatch"):
        V.require_calib(p, "0" * 64)
    with pytest.raises(SystemExit, match="mismatch"):
        V.require_calib(p, "")
    assert V.require_calib(p, sha)["navtest_allowed"]
    p.write_text(json.dumps({"card_sha256": V.CARD_SHA, "navtest_allowed": False, "full_hc40_list": True}))
    with pytest.raises(SystemExit, match="CAL-NULL"):
        V.require_calib(p, V.sha256_file(p))
    p.write_text(json.dumps({"card_sha256": V.CARD_SHA, "navtest_allowed": True, "full_hc40_list": False}))
    with pytest.raises(SystemExit, match="SUBSET"):
        V.require_calib(p, V.sha256_file(p))
    assert V.require_calib(p, V.sha256_file(p), allow_fixture=True)
    p.write_text(json.dumps({"card_sha256": "0" * 64, "navtest_allowed": True, "full_hc40_list": True}))
    with pytest.raises(SystemExit, match="different card"):
        V.require_calib(p, V.sha256_file(p))


def test_sidecar_mismatch_refused(tmp_path):
    p = tmp_path / "CALIB.json"
    p.write_text(json.dumps({"card_sha256": V.CARD_SHA, "navtest_allowed": True, "full_hc40_list": True}))
    sha = V.sha256_file(p)
    (tmp_path / "CALIB.sha256").write_text("0" * 64 + " *CALIB.json\n")
    with pytest.raises(SystemExit, match="sidecar"):
        V.require_calib(p, sha)


def test_navtest_bits_refused_without_calib(tmp_path):
    spec = {"set": "navtest", "arms": [{"name": "VA", "src": "head", "head": "x.npz", "tau": 0.5, "mode": "fut", "mapfree": True}]}
    with pytest.raises(SystemExit, match="REFUSED"):
        V.run_bits("navtest", spec, tmp_path / "o")
    spec["calib"], spec["calib_sha256"] = str(tmp_path / "CALIB.json"), "0" * 64
    with pytest.raises(SystemExit, match="REFUSED"):
        V.run_bits("navtest", spec, tmp_path / "o")
    with pytest.raises(SystemExit, match="REFUSED"):
        V.make_spec(0, "navtest", s0="a", s1="b", shuf="c", calib=str(tmp_path / "CALIB.json"), calib_sha="0" * 64)


def test_spec_requires_explicit_mapfree():
    with pytest.raises(ValueError, match="mapfree"):
        V.spec_arms({"arms": [{"name": "a", "src": "gt0", "mode": "gt_sc"}]})
    with pytest.raises(ValueError, match="duplicate"):
        V.spec_arms({"arms": [{"name": "a", "src": "gt0", "mode": "gt_sc", "mapfree": True}] * 2})


def test_card_is_frozen():
    V.need_card_frozen()


def test_hc40_token_list_sha():
    c = V.load_hc40()
    assert c.N == 3482 and len(set(c.logs)) == 40


# ------------------------------------------------------------------ the analysis path equals gate F2's committed reading (real data, numpy only)
def test_analysis_path_reproduces_gate_f2_d0m_agg32_cell():
    """merged ttcveto/mft d0m bits + the banked C1 table through THIS driver's loaders / ranking / pick / Boot must give GATE_F2.json's d0m|agg32 cell."""
    import glob
    f2 = json.load(open(V.F2_JSON))["cells"]
    toks, nc, ttc = [], [], []
    for f in sorted(glob.glob(V.F2_MERGED + "ttc_*of*_part*.npz")):
        z = np.load(f, allow_pickle=True)
        toks += [str(t) for t in z["token"]]
        nc.append(z["nc_d0m"]); ttc.append(z["ttc_d0m"])
    order = np.argsort(toks)
    toks = [toks[i] for i in order]
    nc, ttc = np.concatenate(nc)[order], np.concatenate(ttc)[order]
    assert len(toks) == 12146
    c1 = V.load_navtest(toks)
    B = V.Boot(c1.logs)
    assert B.L == 136
    ev = V.arm_eval(c1, V.survive(nc, ttc), "agg32", B)
    ref = f2["d0m|agg32"]
    for key in ("point", "lo", "hi"):
        assert abs(ev["pdms"][key] - ref[key]) < 1e-9, (key, ev["pdms"][key], ref[key])
    assert ev["n_switched"] == ref["n_switched"]
    assert abs(ev["ttc"]["point"] - ref["dTTC"]["point"]) < 1e-9
    ev2 = V.arm_eval(c1, V.survive(nc, ttc), "pdac*p_ep", B)
    assert abs(ev2["pdms"]["point"] - f2["d0m|pdac*p_ep"]["point"]) < 1e-9


def test_ctrl_id_real_navtest_pass():
    c1 = V.load_navtest()
    r = V.ctrl_id(c1)
    assert r["PASS"] and r["mean_ok_vs_92.5548"] is True and r["empty_set_pick_eq_c1"] == "12146/12146"
