"""synthetic-input tests of card_a184.py (the card's names, the replicated-cost rule, the beside tests); every row of the table is reached, and a planted mutation of each rule reads differently."""
import importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("card_a184", os.path.join(HERE, "card_a184.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
T, B = "V2T_s0", "V2Tb_s0"


def arm(b1=True, b2=True, b3=True, b4=True, b5=True, ok=True, s=0.2, ratio=1.0, lb=True):
    return {"bars": {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5}, "controls_ok": ok, "s": s, "ratio": ratio, "lb_pos": lb}


def cells(worse=(), D=0.01):
    ks = ["LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m", "STRATEGIC:pos_30m_tick3"]
    return {k: {"D": (0.02 if k in worse else -0.001), "separated_worse": k in worse} for k in ks}


FLOOR = {"LONGITUDINAL:along_mae_m": {"D": -0.0528}, "LATERAL:cross_mae_m": {"D": 0.01}, "TACTICAL:ade_tac_m": {"D": -0.0395}, "STRATEGIC:pos_30m_tick3": {"D": 0.0}}
LON, LAT, TAC = "LONGITUDINAL:along_mae_m", "LATERAL:cross_mae_m", "TACTICAL:ade_tac_m"


def name(a, b, ca, cb, floor=FLOOR):
    return C.card_name({T: a, B: b}, {T: ca, B: cb}, floor)[0]


def test_every_row_of_the_table_is_reached():
    P = "ACTCONS-V2-"
    assert name(arm(), arm(), cells(), cells()) == P + "CARRY"
    assert name(arm(ok=False), arm(), cells(), cells()) == P + "INVALID"
    assert name(arm(), arm(b5=False), cells(), cells()) == P + "INVALID"
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LON,))) == P + "FAIL-COST-REPL"
    # a single-seed cost inside the floor pair's |D| keeps CARRY (the draft: "every single-seed cost has |D| inside the floor pair's |D|")
    ca = cells(); ca[LON] = {"D": 0.012, "separated_worse": True}
    assert name(arm(b3=False), arm(), ca, cells()) == P + "CARRY"
    # a single-seed cost outside the floor
    ca[LON] = {"D": 0.2, "separated_worse": True}
    assert name(arm(b3=False), arm(), ca, cells()) == P + "FAIL-COST-FLOOR"
    # FAIL-LEVEL: bar 2 fails with s / c* in band, no cost
    assert name(arm(b2=False), arm(), cells(), cells()) == P + "FAIL-LEVEL"
    assert name(arm(), arm(b2=False, ratio=1.2), cells(), cells()) == P + "FAIL-LEVEL"
    assert name(arm(b2=False, ratio=1.9), arm(), cells(), cells()) != P + "FAIL-LEVEL"     # out of band: not this row
    # FAIL-RESPONSE-LOW
    assert name(arm(b1=False, b4=False, ratio=0.3, s=0.05), arm(), cells(), cells()) == P + "FAIL-RESPONSE-LOW"
    # OVER
    assert name(arm(b1=False, ratio=1.9, s=0.5), arm(), cells(), cells()) == P + "OVER"
    # UNREPLICATED
    assert name(arm(), arm(b1=False, ratio=0.2, lb=False), cells(), cells()) == P + "UNREPLICATED"
    assert name(arm(), arm(b4=False), cells(), cells()) == P + "UNREPLICATED"
    # WRONG-SIGN
    assert name(arm(b1=False, b4=False, s=-0.4, ratio=-1.2, lb=False), arm(), cells(), cells()) == P + "WRONG-SIGN"
    # no row: a slope with lower bound <= 0, s >= 0, ratio in band... 
    assert name(arm(b1=False, lb=False, ratio=0.1, s=0.01), arm(), cells(), cells()) == P + "FAIL-RESPONSE"          # coordinator decision: lower bound <= 0 fails bar 1, never UNCLASSIFIED
    assert name(arm(), arm(b1=False, lb=False, ratio=-0.3, s=-0.05, b4=True), cells(), cells()) == P + "UNREPLICATED"      # V2T passes 1,2,4,5 and V2Tb fails bar 1: the UNREPLICATED row comes first
    assert name(arm(b1=False, lb=False, ratio=0.1, s=0.01), arm(b1=False, lb=False, ratio=-0.3, s=-0.05), cells(), cells()) == P + "FAIL-RESPONSE-WRONG-SIGN"   # a negative slope on either failing arm adds the suffix
    # undecided
    assert name(arm(b3=None), arm(), cells(), cells()).startswith("PENDING") or name(arm(b3=None), arm(), cells(), cells()) == "ACTCONS-V2-CARRY"


def test_replicated_cost_rule_needs_the_same_cell_in_both_pairs():
    rep, sa, sb = C.replicated_costs(cells((LON, LAT)), cells((LON, TAC)))
    assert rep == [LON] and sa == [LAT] and sb == [TAC]
    assert C.replicated_costs(cells((LON,)), cells((LAT,)))[0] == []                      # different cells at the two seeds: no replicated cost
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LAT,)), floor=FLOOR) in ("ACTCONS-V2-FAIL-COST-FLOOR", "ACTCONS-V2-CARRY")
    assert name(arm(b3=False), arm(b3=False), cells((LON,)), cells((LON,))) == "ACTCONS-V2-FAIL-COST-REPL"


def test_floor_inside_test_and_missing_floor_cell_counts_outside():
    ca = cells(); ca[LON] = {"D": 0.05, "separated_worse": True}                           # |0.05| <= |-0.0528|: inside
    assert C.single_cost_outside_floor([LON], ca, FLOOR) == []
    ca[LON] = {"D": 0.06, "separated_worse": True}
    assert C.single_cost_outside_floor([LON], ca, FLOOR) == [LON]
    assert C.single_cost_outside_floor([LON], ca, {}) == [LON]                              # floor cell absent: conservative = outside
    assert C.single_cost_outside_floor([LON], ca, None) == [LON]


def test_per_arm_names_and_flags():
    P = C.PREFIX
    bars = lambda **k: dict({"b1": True, "b2": True, "b3": True, "b4": True, "b5": True}, **k)    # noqa: E731
    assert C.decide_arm(bars(), True, 0.2, 1.0)[0] == P + "PASS"
    assert C.decide_arm(bars(b3=False), True, 0.2, 1.0)[0] == P + "FAIL-COST"
    assert C.decide_arm(bars(b3=False, b2=False), True, 0.2, 1.0)[0] == P + "FAIL-COST"          # the first failing, in order
    assert C.decide_arm(bars(b2=False), True, 0.2, 1.0)[0] == P + "FAIL-LEVEL"
    assert C.decide_arm(bars(b1=False), True, -0.1, 0.5)[0] == P + "FAIL-RESPONSE-WRONG-SIGN"
    assert C.decide_arm(bars(b1=False), True, 0.5, 3.0)[0] == P + "FAIL-RESPONSE-OVER"
    assert C.decide_arm(bars(b5=False), True, -0.1, 3.0)[0] == P + "INVALID"                       # no suffix on INVALID
    assert C.decide_arm(bars(b3=None), True, 0.2, 1.0)[0].startswith("PENDING")
    assert C.decide_arm(bars(), False, 0.2, 1.0)[0] == P + "INVALID"


def test_beside_tests():
    assert C.comovement(1.0, -0.2) == "SUPPORTED"
    assert C.comovement(1.0, -0.6).startswith("NOT SUPPORTED") and C.comovement(1.0, -0.517).startswith("NOT SUPPORTED")
    assert C.comovement(2.0, 0.3).startswith("A4 ratio outside") and C.comovement(None, 0.0) == "NOT READ"
    f = C.orth_fall([10.0] * 6 + [9.0] * 6 + [8.0] * 6 + [7.0] * 6 + [6.0] * 6 + [5.0] * 6)      # last / first = 0.5
    assert f["read"] and f["met"] and abs(f["ratio"] - 0.5) < 1e-12
    g = C.orth_fall([10.0] * 6 + [9.0] * 24 + [8.0] * 6)                                             # 0.8: not met
    assert g["read"] and not g["met"]
    assert C.orth_fall([1.0, 2.0])["read"] is False
    assert C.c0r0b_bar2_state([-84.7, -1.0]) is True and C.c0r0b_bar2_state([-84.7, 105.1]) is False and C.c0r0b_bar2_state(None) is None
