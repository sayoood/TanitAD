"""synthetic-input tests of card_b2.py (the card's names, word for word, the replicated-cost rule, STILL-SHORT, the seed-100 baseline rule, the beside tests); every row of the table is reached, and a planted mutation of each rule reads differently."""
import importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("card_b2", os.path.join(HERE, "card_b2.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
T, B = "V2DB_s0", "V2DBb_s0"
P = "ACTCONS-V2D-"


def arm(b1=True, b2=True, b3=True, b4=True, b5=True, ok=True, s=0.2, ratio=1.0, lb=True):
    return {"bars": {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5}, "controls_ok": ok, "s": s, "ratio": ratio, "lb_pos": lb}


def cells(worse=(), D=0.01):
    ks = ["LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"]
    return {k: {"D": (0.02 if k in worse else -0.001), "separated_worse": k in worse} for k in ks}


FLOOR = {"LONGITUDINAL:along_mae_m": {"D": -0.0528}, "LATERAL:cross_mae_m": {"D": 0.01}, "TACTICAL:ade_tac_m": {"D": -0.0395}, "STRATEGIC:pos_30m_tick3": {"D": 0.0}}
LON, LAT, TAC = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m"
OKX = {"shift_v2db_over_v2tb": 0.6, "par_last_v2db": 2.0, "par_last_v2tb": 3.10}            # STILL-SHORT does not fire: shift > 0.10 and par below V2TB_s0's


def name(a, b, ca, cb, floor=FLOOR, extra=OKX):
    return C.card_name({T: a, B: b}, {T: ca, B: cb}, floor, extra)[0]


def test_every_row_of_the_table_is_reached():
    assert name(arm(), arm(), cells(), cells()) == P + "CARRY"
    # INVALID: a control on either arm, bar 5; first, whatever else holds
    assert name(arm(ok=False), arm(), cells(), cells()) == P + "INVALID"
    assert name(arm(), arm(b5=False), cells(), cells()) == P + "INVALID"
    assert name(arm(ok=False), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.0, "par_last_v2db": 9.0, "par_last_v2tb": 3.1}) == P + "INVALID"       # INVALID before STILL-SHORT
    # STILL-SHORT: shift <= 0.10 (inclusive), or last-sixth par NOT below V2TB_s0's (equal counts as not below), before CARRY
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.10, "par_last_v2db": 2.0, "par_last_v2tb": 3.10}) == P + "STILL-SHORT"
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.1001, "par_last_v2db": 2.0, "par_last_v2tb": 3.10}) == P + "CARRY"
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": -0.3, "par_last_v2db": 2.0, "par_last_v2tb": 3.10}) == P + "STILL-SHORT"
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.6, "par_last_v2db": 3.10, "par_last_v2tb": 3.10}) == P + "STILL-SHORT"
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.6, "par_last_v2db": 3.5, "par_last_v2tb": 3.10}) == P + "STILL-SHORT"
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LON,)), extra={"shift_v2db_over_v2tb": 0.05, "par_last_v2db": 2.0, "par_last_v2tb": 3.1}) == P + "STILL-SHORT"      # before FAIL-COST-REPL
    # CARRY and the cost rows
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LON,))) == P + "FAIL-COST-REPL"
    ca = cells(); ca[LON] = {"D": 0.012, "separated_worse": True}                           # a single-seed cost inside the floor pair's |D| keeps CARRY
    assert name(arm(b3=False), arm(), ca, cells()) == P + "CARRY"
    ca[LON] = {"D": 0.2, "separated_worse": True}
    assert name(arm(b3=False), arm(), ca, cells()) == P + "FAIL-COST-FLOOR"
    # FAIL-LEVEL: bar 2 fails with s / c* in band, no cost
    assert name(arm(b2=False), arm(), cells(), cells()) == P + "FAIL-LEVEL"
    assert name(arm(), arm(b2=False, ratio=1.2), cells(), cells()) == P + "FAIL-LEVEL"
    assert name(arm(b2=False, ratio=1.9), arm(), cells(), cells()) != P + "FAIL-LEVEL"     # out of band: not this row
    # LOW: bar 1 fails on V2DB_s0 with s / c* < 0.5, ANY SIGN, shift over V2TB_s0 > 0.10, bar 2 kept
    assert name(arm(b1=False, b4=False, ratio=0.3, s=0.05), arm(), cells(), cells()) == P + "LOW"
    assert name(arm(b1=False, b4=False, ratio=-0.8, s=-0.2, lb=False), arm(), cells(), cells()) == P + "LOW"
    assert name(arm(b1=False, b4=False, ratio=0.3, s=0.05, b2=False), arm(), cells(), cells()) != P + "LOW"        # bar 2 not kept: not LOW
    assert name(arm(b1=False, b4=False, ratio=0.3, s=0.05), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.10, "par_last_v2db": 2.0, "par_last_v2tb": 3.1}) == P + "STILL-SHORT"      # shift <= 0.10 is STILL-SHORT, not LOW
    # OVER
    assert name(arm(b1=False, ratio=1.9, s=0.5), arm(), cells(), cells()) == P + "OVER"
    assert name(arm(b1=False, ratio=1.5000001, s=0.5), arm(), cells(), cells()) == P + "OVER" and name(arm(ratio=1.5), arm(), cells(), cells()) == P + "CARRY"
    # UNREPLICATED
    assert name(arm(), arm(b1=False, ratio=0.2, lb=False), cells(), cells()) == P + "UNREPLICATED"
    assert name(arm(), arm(b4=False), cells(), cells()) == P + "UNREPLICATED"
    assert name(arm(), arm(b2=False, ratio=1.9), cells(), cells()) == P + "UNREPLICATED"
    # AM3 row: V2DB_s0 fails bar 4 only (bar 1 holds); a wrong-sign lower-bound-only failure with ratio in band
    assert name(arm(b4=False), arm(), cells(), cells()) == P + "INSIDE-FLOOR"
    assert name(arm(b1=False, lb=False, ratio=0.9, s=0.15), arm(), cells(), cells()) == P + "UNRESOLVED"
    # there is no WRONG-SIGN or FAIL-RESPONSE card row in ADD185: the per-arm suffix only
    assert not any(x.endswith(("WRONG-SIGN", "FAIL-RESPONSE", "FAIL-RESPONSE-LOW")) for x in [name(arm(b1=False, b4=False, ratio=-0.8, s=-0.2, lb=False), arm(), cells(), cells())])


def test_pending_never_reads_as_a_row():
    assert name(arm(b3=None), arm(), cells(), cells()).startswith("PENDING") or name(arm(b3=None), arm(), cells(), cells()) == P + "CARRY"
    assert name(arm(ok=None), arm(), cells(), cells()).startswith("PENDING (controls")
    # an unread shift / par pends the card unless STILL-SHORT already fires on the other clause
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": None, "par_last_v2db": 2.0, "par_last_v2tb": 3.1}).startswith("PENDING (STILL-SHORT")
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.6, "par_last_v2db": None, "par_last_v2tb": 3.1}).startswith("PENDING (STILL-SHORT")
    assert name(arm(), arm(), cells(), cells(), extra=None).startswith("PENDING (STILL-SHORT")
    assert name(arm(), arm(), cells(), cells(), extra={"shift_v2db_over_v2tb": 0.0, "par_last_v2db": None, "par_last_v2tb": None}) == P + "STILL-SHORT"                 # one clause firing is enough


def test_still_short_and_par_clause():
    assert C.par_not_below(3.1, 3.1) is True and C.par_not_below(3.0999, 3.1) is False and C.par_not_below(None, 3.1) is None
    assert C.still_short({"shift_v2db_over_v2tb": 0.5, "par_last_v2db": 1.0, "par_last_v2tb": 3.1})[0] is False
    assert C.still_short({"shift_v2db_over_v2tb": 0.10, "par_last_v2db": 1.0, "par_last_v2tb": 3.1})[0] is True
    assert C.STILL_SHORT_SHIFT == 0.10 and C.V2T_PAR_LAST_CARD == 3.10 and C.V2T_PERP_LAST_CARD == 6.97


def test_replicated_cost_rule_needs_the_same_cell_in_both_pairs():
    rep, sa, sb = C.replicated_costs(cells((LON, LAT)), cells((LON, TAC)))
    assert rep == [LON] and sa == [LAT] and sb == [TAC]
    assert C.replicated_costs(cells((LON,)), cells((LAT,)))[0] == []
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LAT,)), floor=FLOOR) in (P + "FAIL-COST-FLOOR", P + "CARRY")
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LON,))) == P + "FAIL-COST-REPL"


def test_floor_inside_test_and_missing_floor_cell_counts_outside():
    ca = cells(); ca[LON] = {"D": 0.05, "separated_worse": True}
    assert C.single_cost_outside_floor([LON], ca, FLOOR) == []
    ca[LON] = {"D": 0.06, "separated_worse": True}
    assert C.single_cost_outside_floor([LON], ca, FLOOR) == [LON]
    assert C.single_cost_outside_floor([LON], ca, {}) == [LON] and C.single_cost_outside_floor([LON], ca, None) == [LON]


def test_per_arm_names_and_flags():
    bars = lambda **k: dict({"b1": True, "b2": True, "b3": True, "b4": True, "b5": True}, **k)    # noqa: E731
    assert C.PREFIX == P
    assert C.decide_arm(bars(), True, 0.2, 1.0)[0] == P + "PASS"
    assert C.decide_arm(bars(b3=False), True, 0.2, 1.0)[0] == P + "FAIL-COST"
    assert C.decide_arm(bars(b3=False, b2=False), True, 0.2, 1.0)[0] == P + "FAIL-COST"
    assert C.decide_arm(bars(b2=False), True, 0.2, 1.0)[0] == P + "FAIL-LEVEL"
    assert C.decide_arm(bars(b1=False), True, -0.1, 0.5)[0] == P + "FAIL-RESPONSE-WRONG-SIGN"
    assert C.decide_arm(bars(b1=False), True, 0.5, 3.0)[0] == P + "FAIL-RESPONSE-OVER"
    assert C.decide_arm(bars(b5=False), True, -0.1, 3.0)[0] == P + "INVALID"
    assert C.decide_arm(bars(b3=None), True, 0.2, 1.0)[0].startswith("PENDING")
    assert C.decide_arm(bars(), False, 0.2, 1.0)[0] == P + "INVALID"


def test_seed100_baseline_rule():
    only1 = arm(b1=False, ratio=0.4, s=-0.7)                                    # bars 2-5 hold, bar 1 fails
    assert C.seed100_baseline_first(arm(), only1, 1.0, 1.1) is True            # its shift over its own control >= V2DB_s0's
    assert C.seed100_baseline_first(arm(), only1, 1.0, 1.0) is True
    assert C.seed100_baseline_first(arm(), only1, 1.0, 0.9) is False
    assert C.seed100_baseline_first(arm(), arm(b1=False, b4=False), 1.0, 1.1) is False     # fails bar 4 as well: not "bar 1 only"
    assert C.seed100_baseline_first(arm(), arm(), 1.0, 1.1) is False
    assert C.seed100_baseline_first(arm(), only1, None, 1.1) is None
    # the card's stated required shifts: s / c* = 0.5 needs 0.5 c* - s_control
    assert abs(C.required_shift(0.169, -0.966) - 1.0505) < 1e-9 and abs(C.required_shift(0.168, -1.223) - 1.307) < 1e-9 and C.required_shift(None, 0.0) is None


def test_beside_tests():
    assert C.comovement(1.0, -0.2) == "SUPPORTED"
    assert C.comovement(1.0, -0.6).startswith("NOT SUPPORTED") and C.comovement(1.0, -0.517).startswith("NOT SUPPORTED")
    assert C.comovement(2.0, 0.3).startswith("A4 ratio outside") and C.comovement(None, 0.0) == "NOT READ"
    f = C.orth_fall([10.0] * 6 + [9.0] * 6 + [8.0] * 6 + [7.0] * 6 + [6.0] * 6 + [5.0] * 6)
    assert f["read"] and f["met"] and abs(f["ratio"] - 0.5) < 1e-12
    g = C.orth_fall([10.0] * 6 + [9.0] * 24 + [8.0] * 6)
    assert g["read"] and not g["met"]
    assert C.orth_fall([1.0, 2.0])["read"] is False
    s = C.sixths([1.0] * 6 + [2.0] * 12 + [3.0] * 6)                                       # k = 4: first 4 rows 1.0, last 4 rows 3.0
    assert s["read"] and s["k"] == 4 and s["first_sixth"] == 1.0 and s["last_sixth"] == 3.0 and s["ratio"] == 3.0
    assert C.mechanism_split(2.9, 6.0, 3.10, 6.97) == {"par_last_sixth_below_V2TB_s0": True, "perp_last_sixth_below_V2TB_s0": True}
    assert C.mechanism_split(3.2, 7.5, 3.10, 6.97) == {"par_last_sixth_below_V2TB_s0": False, "perp_last_sixth_below_V2TB_s0": False}
    assert C.mechanism_split(None, 1.0, 3.1, 6.97)["par_last_sixth_below_V2TB_s0"] is None
    assert C.c0r0b_bar2_state([-84.7, -1.0]) is True and C.c0r0b_bar2_state([-84.7, 105.1]) is False and C.c0r0b_bar2_state(None) is None
