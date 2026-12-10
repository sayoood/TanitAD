"""The SELFIX outcome rows (r10_selfix_rules): every committed clause of PREREG_R10SCR_SELFIX sec. 3 has a RED arm, and the read-level rows hit every outcome. Pure functions, no data."""
import pytest

import r10_selfix_rules as SR


def pair(lo, hi, dlo=None, dhi=None, drive="OK", status="OK"):
    p = {"status": status, "log": {"lo": lo, "hi": hi}}
    if status == "OK":
        p["drive"] = {"status": drive, "lo": lo if dlo is None else dlo, "hi": hi if dhi is None else dhi}
    return p


def arm(d0, d1, p0, p1):
    return SR.arm_outcome({"s0": d0, "s1": d1}, {"s0": p0, "s1": p1})


UP = pair(0.05, 0.4)
DOWN = pair(-0.4, -0.05)
FLAT = pair(-0.1, 0.2)


def test_constants_are_the_cards_numbers():
    assert SR.D_THRESHOLD == 0.15 and SR.F_INF == 0.0709 and SR.ARMS == ("sv", "sp") and SR.ARM_MODE == {"sv": "veto", "sp": "ep_geom"}
    assert SR.OUTCOMES == ("PASS", "ADVERSE", "NULL") and SR.READ_OUTCOMES == ("SELFIX-PASS", "SELFIX-NONE")
    assert 2 * SR.F_INF == pytest.approx(0.1418, abs=1e-4) and SR.D_THRESHOLD > 2 * SR.F_INF


# ---- per-arm rows ------------------------------------------------------------------------------------------------ #
def test_PASS_needs_the_mean_and_separation_at_log_and_drive_at_both_seeds():
    o = arm(0.20, 0.16, UP, UP)                                             # mean 0.18 >= 0.15
    assert o["outcome"] == "PASS" and o["mean_D_x100"] == pytest.approx(0.18) and o["why_not_pass"] is None


def test_RED_mean_below_the_threshold_is_NULL_even_when_separated():
    o = arm(0.16, 0.12, UP, UP)                                             # mean 0.14 < 0.15
    assert o["outcome"] == "NULL" and not o["clause_mean_ge_threshold"] and o["clause_separated_above_0_both_seeds_log_and_drive"]


def test_RED_one_seed_not_separated_at_log_is_NULL():
    o = arm(0.30, 0.30, UP, pair(-0.02, 0.5))
    assert o["outcome"] == "NULL" and o["separated_above_0"] == {"s0": True, "s1": False}


def test_RED_separated_at_log_but_not_at_drive_is_NULL():
    o = arm(0.30, 0.30, UP, pair(0.05, 0.4, dlo=-0.1))
    assert o["outcome"] == "NULL" and o["separated_above_0"]["s1"] is False


def test_RED_a_drive_level_that_cannot_rule_is_not_separated():
    assert arm(0.3, 0.3, UP, pair(0.05, 0.4, drive="CANNOT-RULE"))["outcome"] == "NULL"
    assert arm(0.3, 0.3, UP, {"status": "CANNOT-RULE"})["outcome"] == "NULL"


def test_ADVERSE_needs_separated_below_at_log_level_at_BOTH_seeds():
    o = arm(-0.2, -0.2, DOWN, DOWN)
    assert o["outcome"] == "ADVERSE" and o["separated_below_0_log"] == {"s0": True, "s1": True}
    o = arm(-0.2, -0.2, DOWN, pair(-0.5, 0.05))                              # s1 not separated below
    assert o["outcome"] == "NULL"
    o = arm(-0.2, 0.3, DOWN, UP)                                             # mixed seeds
    assert o["outcome"] == "NULL"


def test_ADVERSE_names_the_log_level_only_a_drive_level_that_cannot_rule_still_reads_adverse():
    d = pair(-0.4, -0.05, drive="CANNOT-RULE")
    assert arm(-0.2, -0.2, d, d)["outcome"] == "ADVERSE"


def test_boundary_exactly_at_the_threshold_passes_just_below_does_not():
    assert arm(0.15, 0.15, UP, UP)["outcome"] == "PASS"
    assert arm(0.1499, 0.1499, UP, UP)["outcome"] == "NULL"


@pytest.mark.parametrize("bad", [float("nan"), None, "x", float("inf")])
def test_RED_a_non_finite_delta_is_refused(bad):
    with pytest.raises(ValueError):
        arm(bad, 0.2, UP, UP)


# ---- read level ------------------------------------------------------------------------------------------------ #
def rows(a, b):
    return {"sv": a, "sp": b}


PASS_V = arm(0.20, 0.20, UP, UP)
PASS_P = arm(0.30, 0.34, UP, UP)
NULL_ = arm(0.05, 0.05, FLAT, FLAT)
ADV = arm(-0.2, -0.2, DOWN, DOWN)


def test_SELFIX_PASS_one_arm_passes():
    r = SR.read_outcome(rows(PASS_V, NULL_))
    assert r["outcome"] == "SELFIX-PASS" and r["winner"] == "sv" and r["winner_mode"] == "veto" and r["other_arm_reported_beside"] == ["sp"]
    r = SR.read_outcome(rows(ADV, PASS_P))
    assert r["outcome"] == "SELFIX-PASS" and r["winner"] == "sp" and r["winner_mode"] == "ep_geom"
    assert "PI decision" in r["named_next_arm"] and "H-ESTIM-SEED-1" in r["named_next_arm"]


def test_SELFIX_PASS_both_pass_the_larger_mean_wins_the_other_is_beside():
    r = SR.read_outcome(rows(PASS_V, PASS_P))
    assert r["winner"] == "sp" and r["other_arm_reported_beside"] == ["sv"] and r["passing_arms"] == ["sv", "sp"]
    r = SR.read_outcome(rows(PASS_P, PASS_V))
    assert r["winner"] == "sv"


def test_SELFIX_NONE_when_no_arm_passes_every_arm_row_combination():
    for a in (NULL_, ADV):
        for b in (NULL_, ADV):
            r = SR.read_outcome(rows(a, b))
            assert r["outcome"] == "SELFIX-NONE" and r["winner"] is None and r["other_arm_reported_beside"] == ["sv", "sp"]
            assert "listwise" in r["named_next_arm"] and "PI go" in r["named_next_arm"]


def test_RED_a_missing_or_unknown_arm_row_is_refused():
    with pytest.raises(ValueError):
        SR.read_outcome({"sv": PASS_V})
    with pytest.raises(ValueError):
        SR.read_outcome({"sv": PASS_V, "sp": {"outcome": "MAYBE"}})


def test_every_outcome_row_of_the_card_is_reachable():
    seen = {arm(0.3, 0.3, UP, UP)["outcome"], arm(0.0, 0.0, FLAT, FLAT)["outcome"], arm(-0.3, -0.3, DOWN, DOWN)["outcome"]}
    assert seen == set(SR.OUTCOMES)
    assert {SR.read_outcome(rows(PASS_V, NULL_))["outcome"], SR.read_outcome(rows(NULL_, ADV))["outcome"]} == set(SR.READ_OUTCOMES)
