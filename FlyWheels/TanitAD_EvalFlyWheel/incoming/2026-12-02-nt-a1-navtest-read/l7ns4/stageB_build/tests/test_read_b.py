"""Sec. 9.2 outcome table, B bars, controls."""
import numpy as np

import l7ns4b_read as RB


def _ctl(**over):
    c = {k: {"pass": True} for k in RB.CONTROLS_B}
    for k, v in over.items():
        c[k] = {"pass": v}
    return c


def _cv(a=True, b=True, c=True, d=True):
    return {"a": a, "b": b, "c": c, "d": d, "all": a and b and c and d}


def _ho(ok):
    return {"all": ok}


def test_outcome_table_rows():
    assert RB.draw_outcome_b(_ctl(), _cv(), _ho(True))["outcome"] == "B-PASS"
    assert RB.draw_outcome_b(_ctl(), _cv(), _ho(False))["outcome"] == "B-CV-ONLY"
    assert RB.draw_outcome_b(_ctl(), _cv(a=False), _ho(False))["outcome"] == "B-NULL"
    assert RB.draw_outcome_b(_ctl(), _cv(b=False), _ho(True))["outcome"] == "B-NULL"
    assert RB.draw_outcome_b(_ctl(), _cv(c=False), _ho(True))["outcome"] == "B-NULL"
    assert RB.draw_outcome_b(_ctl(), _cv(d=False), _ho(True))["outcome"] == "B-ADVERSE"
    o = RB.draw_outcome_b(_ctl(), _cv(c=False, d=False), _ho(False))
    assert o["outcome"] == "B-NULL" and o["d_also_fails"] is True


def test_invalid_when_any_control_fails_or_is_missing():
    for k in RB.CONTROLS_B:
        assert RB.draw_outcome_b(_ctl(**{k: False}), _cv(), _ho(True))["outcome"] == "INVALID"
        c = _ctl()
        del c[k]
        assert RB.draw_outcome_b(c, _cv(), _ho(True))["outcome"] == "INVALID"
    assert {"C-STEP0", "C-FROZEN", "C-PASS"} <= set(RB.CONTROLS_B)


def test_b_cv_bars_use_the_stage_b_floor_of_3():
    G, lo = {0: 3.4, 1: 3.1}, {0: 0.5, 1: 0.2}
    paired = {0: {"lo": 0.1}, 1: {"lo": 0.1}}
    ok = RB.b_cv_bars(G, lo, 0.3, paired, {0: True, 1: True})
    assert ok["all"]
    assert not RB.b_cv_bars({0: 2.9, 1: 3.4}, lo, 0.3, paired, {0: True, 1: True})["b"]              # 2.9 clears Stage A's 2.0 but not B's 3.0
    assert not RB.b_cv_bars({0: 3.4, 1: 3.1}, lo, 1.6, paired, {0: True, 1: True})["b"]              # 2 x F_train = 3.2 > 3.1
    assert not RB.b_cv_bars(G, lo, 0.3, {0: {"lo": -0.1}, 1: {"lo": 0.1}}, {0: True, 1: True})["c"]
    assert not RB.b_cv_bars(G, lo, 0.3, paired, {0: True, 1: False})["d"]


def test_b_ho_requires_paired_gain_over_a_in_all_four_cells():
    cells = {(t, i): {"G": 1.5, "lo": 0.2} for t in (0, 1) for i in (0, 1)}
    F = {0: 0.1, 1: 0.1}
    pv = {(t, i): {"delta": 0.3, "lo": -0.1, "hi": 0.7} for t in (0, 1) for i in (0, 1)}
    assert RB.b_ho_bars(cells, F, F, {0: True, 1: True}, pv)["all"]
    pv[(1, 1)] = {"delta": -0.01}
    r = RB.b_ho_bars(cells, F, F, {0: True, 1: True}, pv)
    assert not r["all"] and not r["paired_all_gt_0"]


def test_c_step0_and_c_frozen_and_c_pass():
    q = np.random.default_rng(0).normal(size=(5, 4, 3))
    assert RB.c_step0(q, q + 5e-6)["pass"] and not RB.c_step0(q, q + 2e-5)["pass"] and not RB.c_step0(q, np.roll(q, 1, axis=1))["pass"]
    assert RB.c_frozen("a", "a")["pass"] and not RB.c_frozen("a", "b")["pass"]
    assert RB.c_pass({"G-PASS": {"status": "PASS"}, "G-PASS/regression": {"status": "FAIL"}})["pass"]
    assert not RB.c_pass({"G-PASS": {"status": "PASS"}, "G-PASS/regression": {"status": "PASS"}})["pass"]
