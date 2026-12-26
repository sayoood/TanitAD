import numpy as np

import l7ns4_head as H
import l7ns4_read as R
import l7ns4_stats as ST
from conftest import StandInCi


def _world(n=120, k=6, gain=1.0, seed=0):
    rng = np.random.default_rng(seed)
    Y = np.zeros((n, k, 7), np.float32)
    Y[..., :4] = 1.0
    Y[..., 4] = rng.random((n, k)) * 0.2
    Y[:, 3, 4] += gain * 0.5                                       # candidate 3 is much better on EP
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    logs = [f"L{i % 20}" for i in range(n)]
    return Y, np.ones((n, k), bool), np.zeros(n, np.int64), logs


def test_select_cell_picks_the_eligible_best_and_identity_when_none():
    ci = StandInCi()
    Y, valid, own, logs = _world()
    S_good = H.expected_pdms(Y[..., :5].astype(np.float64))
    cell, tab = ST.select_cell({5: S_good, 10: S_good}, valid, Y, own, logs, ci, (0.0, 0.02), [5, 10])
    assert cell == (5, 0.02) or cell == (5, 0.0) or cell[0] in (5, 10)
    best = max((c for c in tab if c["eligible"]), key=lambda c: c["gain"])
    assert best["gain"] > 0 and best["lo"] > 0
    S_bad = -S_good                                              # picks the worst: gain < 0 -> nothing eligible
    cell2, tab2 = ST.select_cell({5: S_bad}, valid, Y, own, logs, ci, (0.0,), [5])
    assert cell2 is None and not any(c["eligible"] for c in tab2)


def test_guard_blocks_a_cell_that_trades_a_safety_term_for_progress():
    ci = StandInCi()
    Y, valid, own, logs = _world()
    Y[:, 3, 0] = 0.0                                             # candidate 3: great EP but NC = 0 (a collision) -> PDMS 0 there
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    S = np.tile(np.array([0, 0, 0, 1.0, 0, 0]), (len(Y), 1))     # always picks candidate 3
    c = ST.eval_cell(Y[:, :6], H.pick_positions(S, valid, 0.0, own), own, logs, ci)
    assert c["terms"]["nc"]["separated_worse"] and not c["guard_ok"]


def test_c_id_c_form_c_red_c_untr():
    ci = StandInCi()
    Y, valid, own, logs = _world()
    assert R.c_id(Y[..., 6], own, valid) == {"pass": True, "G": 0.0}
    h_top = float(100 * (Y[..., 6].max(1) - Y[np.arange(len(Y)), own, 6]).mean())
    assert R.c_form(Y, valid, own, 6, h_top, logs, ci)["pass"]
    # permuted-arm control: rule chose identity and CI-hi < 0
    tab = [{"epoch": 40, "m": 0.0, "hi": -0.5, "lo": -2, "gain": -1, "eligible": False}]
    assert R.c_red({"full_table": tab, "full_bank_cell": None})["pass"]
    assert not R.c_red({"full_table": tab, "full_bank_cell": (40, 0.0)})["pass"]
    # an untrained head that is random inside the top-6 is worse than own (own = the best on average here? use anti-own scores)
    S0 = np.tile(np.array([0, 1.0, 1, 1, 1, 1]), (len(Y), 1)) * 0.5
    S0[:, 0] = 0.0
    Y2 = Y.copy()
    Y2[:, 0, 4] = 1.0
    Y2[..., 6] = H.expected_pdms(Y2[..., :5])
    assert R.c_untr(S0, valid, Y2, own, logs, ci)["pass"]


def test_bars_and_outcome_table_precedence():
    G, lo = {0: 2.6, 1: 2.4}, {0: 1.0, 1: 0.8}
    ok_hgb = {0: {"lo": 0.5}, 1: {"lo": 0.4}}
    cv = R.a_cv_bars(G, lo, abs(G[0] - G[1]), ok_hgb, {0: True, 1: True})
    assert cv["all"]
    cells = {(t, i): {"G": 1.5, "lo": 0.4} for t in (0, 1) for i in (0, 1)}
    ho = R.a_ho_bars(cells, {0: 0.1, 1: 0.1}, {0: 0.1, 1: 0.1}, {0: True, 1: True})
    assert ho["all"]
    ctl = {c: {"pass": True} for c in R.CONTROLS}
    assert R.draw_outcome(ctl, cv, ho)["outcome"] == "A-PASS"
    ho_bad = R.a_ho_bars({**cells, (0, 0): {"G": 0.5, "lo": -0.1}}, {0: 0.1, 1: 0.1}, {0: 0.1, 1: 0.1}, {0: True, 1: True})
    assert R.draw_outcome(ctl, cv, ho_bad)["outcome"] == "A-CV-ONLY"
    cv_t = R.a_cv_bars(G, lo, 0.2, {0: {"lo": -0.1}, 1: {"lo": 0.4}}, {0: True, 1: True})
    assert R.draw_outcome(ctl, cv_t, ho_bad)["outcome"] == "A-TARGET-NULL"
    cv_d = R.a_cv_bars(G, lo, 0.2, ok_hgb, {0: False, 1: True})
    assert R.draw_outcome(ctl, cv_d, ho)["outcome"] == "A-ADVERSE"
    cv_f = R.a_cv_bars({0: 0.1, 1: 0.2}, {0: -1, 1: -1}, 0.1, ok_hgb, {0: True, 1: True})
    assert R.draw_outcome(ctl, cv_f, ho)["outcome"] == "A-FAIL"
    # INVALID: a missing or failed control refuses to draw anything else
    assert R.draw_outcome({k: v for k, v in ctl.items() if k != "C-FAN"}, cv, ho)["outcome"] == "INVALID"
    assert R.draw_outcome({**ctl, "C-MASK": {"pass": False}}, cv, ho)["outcome"] == "INVALID"


def test_floor_clause_blocks_a_cell_below_twice_the_floor():
    cells = {(t, i): {"G": 1.2, "lo": 0.3} for t in (0, 1) for i in (0, 1)}
    ho = R.a_ho_bars(cells, {0: 0.7, 1: 0.1}, {0: 0.1, 1: 0.1}, {0: True, 1: True})
    assert not ho["all"] and not ho["cells"]["train0_inf0"]["gt_2floor"]


def test_hgb_code_pin_refuses_another_file(tmp_path):
    p = tmp_path / "l7ns3_bankcv.py"
    p.write_text("x = 1\n")
    assert not R.pin_hgb(str(p))["ok"]


def test_per_term_auc():
    rng = np.random.default_rng(0)
    Y = np.zeros((40, 8, 7), np.float32)
    Y[..., :5] = (rng.random((40, 8, 5)) > 0.5)
    P = Y[..., :6].copy()
    P = np.concatenate([P, np.zeros_like(P[..., :1])], -1)[..., :6]
    r = R.per_term_auc_top16(P, Y, np.ones((40, 8), bool))
    assert all(v["mean_auc"] == 1.0 for v in r.values())
