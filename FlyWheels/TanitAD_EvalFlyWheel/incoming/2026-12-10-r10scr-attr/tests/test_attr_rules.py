"""The attribution outcome rows (r10_attr_rules): every committed clause has a RED arm. Pure functions, no data."""
import pytest

import r10_attr_rules as AR


def pair(lo, hi, dlo=None, dhi=None, drive="OK", status="OK"):
    p = {"status": status, "log": {"lo": lo, "hi": hi}}
    if status == "OK":
        p["drive"] = {"status": drive, "lo": lo if dlo is None else dlo, "hi": hi if dhi is None else dhi}
    return p


def run(d0, d1, p0, p1):
    return AR.attr_outcome({"s0": d0, "s1": d1}, {"s0": p0, "s1": p1})


def test_constants_are_the_MMs_numbers():
    assert AR.R_THRESHOLD == 1.09 and AR.HEADS_DELTA_VS_A1XC == -2.183 and AR.OUTCOMES == ("SELECTOR-DOMINANT", "DECODER-DOMINANT")


def test_selector_dominant_needs_both_clauses_GREEN():
    o = run(1.30, 1.00, pair(0.5, 2.0), pair(0.2, 1.8))                 # mean 1.15 >= 1.09, both separated above 0 at log and drive
    assert o["outcome"] == "SELECTOR-DOMINANT" and o["R_x100"] == pytest.approx(1.15) and o["why_decoder_dominant"] is None
    assert "ZERO training" in o["named_next_arm"] and "EP calibration" in o["named_next_arm"]


def test_RED_R_below_the_threshold_is_decoder_dominant_even_when_separated():
    o = run(1.10, 1.00, pair(0.5, 2.0), pair(0.2, 1.8))                 # mean 1.05 < 1.09
    assert o["outcome"] == "DECODER-DOMINANT" and not o["clause_R_ge_threshold"] and o["clause_separated_above_0_both_seeds_log_and_drive"]
    assert "q DETACHED" in o["named_next_arm"]


def test_RED_R_at_the_threshold_but_one_seed_not_separated_at_log_is_decoder_dominant():
    o = run(1.5, 1.5, pair(0.5, 2.0), pair(-0.1, 3.0))
    assert o["outcome"] == "DECODER-DOMINANT" and o["clause_R_ge_threshold"] and o["separated_above_0"] == {"s0": True, "s1": False}


def test_RED_separated_at_log_but_not_at_drive_level_is_not_separated():
    o = run(1.5, 1.5, pair(0.5, 2.0), pair(0.5, 2.0, dlo=-0.2))
    assert o["outcome"] == "DECODER-DOMINANT" and o["separated_above_0"]["s1"] is False


def test_RED_a_drive_level_that_cannot_rule_is_not_separated():
    o = run(1.5, 1.5, pair(0.5, 2.0), pair(0.5, 2.0, drive="CANNOT-RULE"))
    assert o["outcome"] == "DECODER-DOMINANT"
    o2 = run(1.5, 1.5, pair(0.5, 2.0), {"status": "CANNOT-RULE"})
    assert o2["outcome"] == "DECODER-DOMINANT"


def test_boundary_exactly_at_the_threshold_is_selector_dominant():
    o = run(1.09, 1.09, pair(0.1, 2.0), pair(0.1, 2.0))
    assert o["outcome"] == "SELECTOR-DOMINANT"
    o = run(1.0899, 1.0899, pair(0.1, 2.0), pair(0.1, 2.0))
    assert o["outcome"] == "DECODER-DOMINANT"


def test_a_negative_R_is_decoder_dominant_and_the_recovered_fraction_is_reported():
    o = run(-0.3, -0.1, pair(-1.0, 0.5), pair(-1.0, 0.5))
    assert o["outcome"] == "DECODER-DOMINANT" and o["recovered_fraction_of_heads_loss"] < 0


@pytest.mark.parametrize("bad", [float("nan"), None, "x"])
def test_RED_a_non_finite_delta_is_refused(bad):
    with pytest.raises(ValueError):
        run(bad, 1.0, pair(0.1, 2.0), pair(0.1, 2.0))
