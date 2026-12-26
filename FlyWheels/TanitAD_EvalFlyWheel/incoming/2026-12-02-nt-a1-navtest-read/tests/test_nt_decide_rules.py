import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
import nt_decide_rules as R  # noqa: E402


def snaps(vals):
    return {s: v for s, v in zip(R.STEPS, vals)}


def test_selection_highest_mean_tie_goes_earlier():
    r = R.select_snapshot(snaps([(70, 70), (72, 72), (75, 75), (75, 75), (74, 74)]))
    assert r["chosen_step"] == 6239                      # exact tie 6239 / 9359 -> earlier
    r = R.select_snapshot(snaps([(70, 70), (72, 72), (74, 74), (75, 75), (76, 76)]))
    assert r["chosen_step"] == 12478


def test_finf_and_plateau():
    r = R.select_snapshot(snaps([(70, 71), (72, 73), (74, 75), (75, 76), (76, 77)]))
    assert r["F_inf"] == pytest.approx(1.0)
    assert r["plateau_gap"] == pytest.approx(2.0) and r["plateau_threshold"] == pytest.approx(2.0) and r["plateau_holds"]
    r = R.select_snapshot(snaps([(70, 70), (72, 72), (74, 74), (75, 75), (77.01, 77.01)]))   # gap 3.01 > max(0, 1.0)
    assert not r["plateau_holds"]
    with pytest.raises(ValueError):
        R.select_snapshot({1560: (1, 1)})


def test_verdict_table():
    v = R.verdict(87.0, 72.8, True, True, True)
    assert v["verdict"] == "DATA" and not v["needs_A1r_replicate"]
    assert R.verdict(87.0, 72.8, True, False, True)["verdict"].startswith("UNSPECIFIED")
    assert R.verdict(74.0, 72.8, True, True, True)["verdict"] == "SENSORS/BACKBONE"
    assert R.verdict(74.0, 72.8, True, True, False)["verdict"] == "UNDERTRAINED"
    assert R.verdict(80.0, 72.8, True, True, True)["verdict"] == "BOTH"
    assert R.verdict(84.0, 72.8, True, True, True)["needs_A1r_replicate"]        # |84 - 84.5| <= 1
    assert R.verdict(75.9, 72.8, True, True, True)["needs_A1r_replicate"]


def test_shares_match_prereg_illustration():
    # PREREG 4.2 illustration: A0 = 72.8 -> D_M >= 0.8 iff P >= 82.1 ; D_M < 0.5 iff P < 78.6
    assert R.verdict(82.1, 72.8, True, True, True)["D_M"] >= 0.8 - 5e-3
    assert R.verdict(78.6, 72.8, True, True, True)["D_M"] == pytest.approx(0.5, abs=5e-3)


def test_x3_outcome():
    assert R.x3_outcome(0.1, False, 0.1) == "NOTHING_BELOW_FLOOR"
    assert R.x3_outcome(2.0, True, 0.1) == "COST_SEPARATED_LOADBEARING"
    assert R.x3_outcome(-2.0, True, 0.1) == "GAIN_SEPARATED_BRANCH_HURTS"
    assert R.x3_outcome(1.0, False, 0.1) == "INCONCLUSIVE_ABOVE_THRESHOLD_NOT_SEPARATED"
