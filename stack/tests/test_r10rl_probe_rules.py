"""R10-RL in-run halt rules K4, K5, K6: strict bars, the consecutive requirement, and the HALT.json hand-off to the reader."""
from __future__ import annotations

import json
import math

import pytest

from tanitad.rl import r10rl_probe_rules as R

OK = {"NC": {"hi": 0.4}, "DAC": {"hi": 0.2}, "TTC": {"hi": 1.0}}
BAD = {"NC": {"hi": -0.1}, "DAC": {"hi": 0.2}, "TTC": {"hi": 1.0}}


def test_k4_needs_two_consecutive_probes():
    assert not R.k4([BAD])["fired"]
    assert not R.k4([BAD, OK, BAD])["fired"]
    assert R.k4([OK, BAD, BAD])["fired"]
    assert R.k4([BAD, BAD])["outcome_row"] == "ADVERSE"
    assert not R.k4([OK, OK])["fired"]


def test_k4_hi_exactly_zero_is_not_separated_worse():
    assert not R.k4([{"NC": {"hi": 0.0}}, {"NC": {"hi": 0.0}}])["fired"]
    assert not R.k4([{"NC": {"hi": float("nan")}}, {"NC": {"hi": None}}])["fired"]


def test_k5_both_conditions_strict():
    assert R.k5(-0.51, -0.01)["fired"]
    assert not R.k5(-0.50, -0.01)["fired"]          # not MORE than 0.5
    assert not R.k5(-0.9, 0.0)["fired"]             # CI-hi not below 0
    assert not R.k5(-0.9, 0.3)["fired"]
    assert not R.k5(None, -1.0)["fired"] and not R.k5(None, -1.0)["evaluable"]


def test_k6_best_drop_or_spread():
    assert R.k6(-1.01, 1.0, 1.0)["fired"] and R.k6(-1.01, 1.0, 1.0)["by"] == ["best_of_fan"]
    assert not R.k6(-1.0, 1.0, 1.0)["fired"]
    r = R.k6(0.0, 0.59, 1.0)
    assert r["fired"] and r["by"] == ["endpoint_spread"]
    assert not R.k6(0.0, 0.60, 1.0)["fired"]
    assert not R.k6(0.0, 0.1, 0.0)["fired"] and not R.k6(0.0, 0.1, 0.0)["evaluable"]


def test_endpoint_spread_known_value():
    fan = [[(1.0, 0.0), (-1.0, 0.0)], [(0.0, 3.0), (0.0, -3.0)]]
    assert R.endpoint_spread(fan) == pytest.approx((1.0 + 3.0) / 2.0)
    assert R.endpoint_spread([[(5.0, 5.0)] * 4]) == 0.0


def test_evaluate_and_halt_record_precedence():
    assert R.evaluate_probe([OK], 0.2, 0.9, 0.0, 1.0, 1.0) == []
    assert R.halt_record([]) == {"halted": False, "rule": None, "value": None}
    fired = R.evaluate_probe([BAD, BAD], -0.8, -0.1, -2.0, 1.0, 1.0)
    assert [f["rule"] for f in fired] == ["K4", "K5", "K6"]
    h = R.halt_record(fired)
    assert h["halted"] and h["rule"] == "K5"                       # HALTED outranks ADVERSE
    assert R.halt_record(R.evaluate_probe([BAD, BAD], 0.0, 1.0, 0.0, 1.0, 1.0))["rule"] == "K4"
    json.dumps(h)


def check_fails_closed(Rm):
    """MM 2026-12-15: a probe with a missing or non-finite input must HALT (FAIL-BUILD), never read as 'no rule fired'."""
    nan = float("nan")
    cases = [
        ([{"NC": {"hi": 0.4}, "DAC": {"hi": 0.2}}], 0.2, 0.9, 0.0, 1.0, 1.0, ["K4"]),        # TTC missing
        ([{"NC": {"hi": nan}, "DAC": {"hi": 0.2}, "TTC": {"hi": 1.0}}], 0.2, 0.9, 0.0, 1.0, 1.0, ["K4"]),
        ([OK], nan, 0.9, 0.0, 1.0, 1.0, ["K5"]),
        ([OK], 0.2, None, 0.0, 1.0, 1.0, ["K5"]),
        ([OK], 0.2, 0.9, nan, 1.0, 1.0, ["K6"]),
        ([OK], 0.2, 0.9, 0.0, 1.0, 0.0, ["K6"]),                                               # base spread 0
        ([], 0.2, 0.9, 0.0, 1.0, 1.0, ["K4"]),                                                  # no probe row at all
    ]
    for hist, d5, h5, d6, srl, sb, bad in cases:
        fired = Rm.evaluate_probe(hist, d5, h5, d6, srl, sb)
        unev = [f for f in fired if f["rule"] == Rm.UNEVALUABLE]
        assert len(unev) == 1 and unev[0]["value"]["unevaluable"] == bad, (hist, d5, h5, d6, srl, sb, fired)
        rec = Rm.halt_record(fired)
        assert rec["halted"] and rec["rule"] == Rm.UNEVALUABLE


def test_unevaluable_probe_fails_closed_and_outranks_every_rule():
    check_fails_closed(R)
    nan = float("nan")
    fired = R.evaluate_probe([BAD, BAD], -0.8, -0.1, nan, 1.0, 1.0)              # K4 + K5 fire, K6 unevaluable
    assert [f["rule"] for f in fired] == ["K4", "K5", R.UNEVALUABLE]
    assert R.halt_record(fired)["rule"] == R.UNEVALUABLE                         # FAIL-BUILD over HALTED over ADVERSE


def test_mutation_without_the_fail_closed_line_goes_red(tmp_path):
    import importlib.util
    src = open(R.__file__, encoding="utf-8").read()
    old = "    if bad:\n        fired.append("
    assert src.count(old) == 1
    p = tmp_path / "mut_r10rl_probe_rules.py"
    p.write_text(src.replace(old, "    if False:\n        fired.append("), encoding="utf-8", newline="\n")
    spec = importlib.util.spec_from_file_location("mut_r10rl_probe_rules", p)
    Rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Rm)
    with pytest.raises(AssertionError):
        check_fails_closed(Rm)
