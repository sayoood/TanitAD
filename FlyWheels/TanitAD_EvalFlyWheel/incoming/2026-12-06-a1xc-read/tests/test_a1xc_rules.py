"""Must-fail and known-value tests for the Amendment 2 rules (pure functions). Each test names the amendment line it pins."""
import json
import os
import shutil

import pytest

import a1xc_rules as AR
import a1xc_read as R

NEW = {15598: (89.0, 89.2), 18717: (89.3, 89.5), 21837: (89.4, 89.6), 24956: (89.4, 89.6)}   # all below the incumbent 89.56675


def test_incumbent_wins_when_all_new_are_lower():                        # Amendment 2 lines 33-36
    r = AR.select_a1xc(NEW)
    assert r["chosen_step"] == 12478 and r["chosen_is_incumbent"] and r["navtest_read"] is False
    assert r["outcome_if_incumbent"] == "NO-SAMPLE-GAIN"


def test_exact_tie_goes_to_the_earlier_step_which_is_the_incumbent():    # line 35: "An exact tie goes to the earlier step"
    inc = AR.INCUMBENT_PDMS
    new = dict(NEW)
    new[24956] = inc
    assert AR.select_a1xc(new)["chosen_step"] == 12478
    new = {s: (80.0, 80.0) for s in AR.STEPS_X}
    new[18717] = (95.0, 95.0)
    new[21837] = (95.0, 95.0)                                           # tie between two NEW snapshots -> the earlier new one
    assert AR.select_a1xc(new)["chosen_step"] == 18717


def test_a_new_snapshot_that_wins_is_chosen_and_a_navtest_read_follows():
    new = dict(NEW)
    new[21837] = (90.5, 90.5)
    r = AR.select_a1xc(new)
    assert r["chosen_step"] == 21837 and r["navtest_read"] is True and r["outcome_if_incumbent"] is None


def test_F_inf_X_is_the_mean_over_the_FOUR_NEW_snapshots_only():        # line 37; a regression that averaged 5 would differ
    new = {15598: (90.0, 90.4), 18717: (90.0, 90.2), 21837: (90.0, 90.0), 24956: (90.0, 90.2)}
    r = AR.select_a1xc(new)
    assert r["F_inf"] == pytest.approx((0.4 + 0.2 + 0.0 + 0.2) / 4)
    wrong5 = (0.4 + 0.2 + 0.0 + 0.2 + abs(AR.INCUMBENT_PDMS[0] - AR.INCUMBENT_PDMS[1])) / 5
    assert abs(r["F_inf"] - wrong5) > 1e-3


def test_plateau_rule_is_24956_minus_18717_against_max_2F_or_1():        # line 38
    new = {15598: (90.0, 90.0), 18717: (90.0, 90.0), 21837: (90.5, 90.5), 24956: (90.99, 90.99)}
    r = AR.select_a1xc(new)
    assert r["plateau_gap"] == pytest.approx(0.99) and r["plateau_threshold"] == 1.0 and r["plateau_holds"] is True
    new[24956] = (91.01, 91.01)
    assert AR.select_a1xc(new)["plateau_holds"] is False                # 1.01 > 1.0
    big = {15598: (90.0, 91.5), 18717: (90.0, 91.5), 21837: (90.0, 91.5), 24956: (90.0, 91.5)}   # F_inf 1.5 -> threshold 3.0
    big[24956] = (92.9, 94.4)
    r = AR.select_a1xc(big)
    assert r["plateau_threshold"] == pytest.approx(3.0) and r["plateau_holds"] is True


def test_the_plateau_does_not_use_the_old_a1_rule():                     # A1 used EMA12478 - EMA6239; this is 24956 - 18717
    new = {15598: (50.0, 50.0), 18717: (90.0, 90.0), 21837: (90.0, 90.0), 24956: (90.0, 90.0)}
    assert AR.select_a1xc(new)["plateau_gap"] == pytest.approx(0.0)


@pytest.mark.parametrize("bad", [{1560: (1, 1)}, {15598: (1, 1)}, {**NEW, 12478: (1, 1)}])
def test_only_the_four_registered_steps_are_admitted(bad):              # line 32; ckpt_15000 / ckpt_20000 on Thor are NOT in the set
    with pytest.raises(ValueError):
        AR.select_a1xc(bad)


def test_incumbent_constants_reproduce_the_quoted_mean():                # line 34: 89.5667
    assert abs(sum(AR.INCUMBENT_PDMS) / 2 - AR.INCUMBENT_MEAN_QUOTED) <= AR.INCUMBENT_TOL


def test_outcome_requires_an_MM_ruling_on_R2():
    v = {"verdict": "DATA"}
    with pytest.raises(ValueError):
        AR.outcome(v, 90.0, "")
    with pytest.raises(ValueError):
        AR.outcome(v, 90.0, None)


def test_unspecified_cell_follows_the_ruling():
    v = {"verdict": "UNSPECIFIED_P_AT_OR_ABOVE_LINE_BUT_A1_MINUS_A0_NOT_SEPARATED"}
    assert AR.outcome(v, 90.0, "apply")["outcome"] == "DATA NOT SHOWN"
    assert AR.outcome(v, 90.0, "raw")["outcome"].startswith("UNSPECIFIED")


@pytest.mark.parametrize("p,hit", [(84.5, True), (85.5, True), (83.5, True), (85.51, False), (83.49, False), (75.0, True), (75.99, True), (76.01, False), (74.0, True)])
def test_band_edges_are_inclusive_at_1_0(p, hit):                       # lines 52-55
    assert AR.band_hit(p) is hit
    assert (AR.outcome({"verdict": "BOTH"}, p, "apply")["outcome"] == "BAND") is hit


def test_s1a_wording():
    assert "saturated" in AR.s1a_reading(True) and "still pays" in AR.s1a_reading(False)


# ---- reader guards ----------------------------------------------------------------------------------------------------------------
def test_a1_instruments_are_md5_pinned(tmp_path):
    src = os.environ.get("A1READ_CODE") or os.path.abspath(os.path.join(os.path.dirname(R.__file__), R.A1_READ_REL))
    if not os.path.isdir(src):
        pytest.skip("A1's read code is not at the sibling path in this checkout")
    d = tmp_path / "code"
    d.mkdir()
    for f in R.PINS:
        shutil.copyfile(os.path.join(src, f), d / f)
    R.load_a1_read(str(d))                                              # unmodified copy loads
    p = d / "nt_decide_rules.py"
    p.write_bytes(p.read_bytes() + b"\n# mutated\n")
    with pytest.raises(R.A1XCRefusal):
        R.load_a1_read(str(d))                                          # one extra line -> refused


def test_read_refuses_a_selection_that_chose_the_incumbent(tmp_path):
    src = os.environ.get("A1READ_CODE") or os.path.abspath(os.path.join(os.path.dirname(R.__file__), R.A1_READ_REL))
    if not os.path.isdir(src):
        pytest.skip("A1's read code is not at the sibling path in this checkout")
    sel = AR.select_a1xc(NEW)
    sel.update({"schema": R.SCHEMA, "status": "OK"})
    p = tmp_path / "sel.json"
    p.write_text(json.dumps(sel))
    pair = {"s0": "x", "s1": "x"}
    with pytest.raises(R.A1XCRefusal, match="NO navtest read"):
        R.read({"inputs": "x", "a1x": pair, "a1": pair, "a0": pair, "selection": str(p), "r2": "apply"}, src)


def test_read_refuses_a_failed_control_selection(tmp_path):
    src = os.environ.get("A1READ_CODE") or os.path.abspath(os.path.join(os.path.dirname(R.__file__), R.A1_READ_REL))
    if not os.path.isdir(src):
        pytest.skip("A1's read code is not at the sibling path in this checkout")
    new = dict(NEW)
    new[24956] = (95.0, 95.0)
    sel = AR.select_a1xc(new)
    sel.update({"schema": R.SCHEMA, "status": "STOPPED_CONTROL_FAILED"})
    p = tmp_path / "sel.json"
    p.write_text(json.dumps(sel))
    pair = {"s0": "x", "s1": "x"}
    with pytest.raises(R.A1XCRefusal, match="controls did not pass"):
        R.read({"inputs": "x", "a1x": pair, "a1": pair, "a0": pair, "selection": str(p), "r2": "apply"}, src)
