"""test_card_rows_a185.py -- the three freeze-time rows of card ADD185, and an enumeration: no reachable bar state reads UNCLASSIFIED."""
import importlib.util, itertools, os
H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("card_a185_rows", os.path.join(H, "card_a185.py"))
C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)
T, B = C.ARMS
OK = {"slope_v2d": 0.5, "slope_v2t": -0.189}


def arm(ratio, lb, b2, b4=True):
    b1 = bool(lb and C.RATIO_BAND[0] <= ratio <= C.RATIO_BAND[1])
    return {"bars": {"b1": b1, "b2": b2, "b3": True, "b4": b4, "b5": True}, "controls_ok": True, "s": ratio * 0.168, "ratio": ratio, "lb_pos": lb}


def name(a, b, monkeypatch):
    monkeypatch.setattr(C, "still_short", lambda extra: (False, "not short"))
    return C.card_name({T: a, B: b}, {T: {}, B: {}}, {}, extra=OK)[0]


def test_the_three_rows(monkeypatch):
    good = arm(1.0, True, True)
    assert name(arm(2.0, True, False), good, monkeypatch) == C.PREFIX + "OVER-LEVEL"
    assert name(arm(0.2, True, False), good, monkeypatch) == C.PREFIX + "LOW-LEVEL"
    assert name(arm(-0.4, False, False), good, monkeypatch) == C.PREFIX + "LOW-LEVEL"
    assert name(arm(0.6, False, True), good, monkeypatch) == C.PREFIX + "UNRESOLVED"


def test_the_drafted_rows_do_not_change(monkeypatch):
    good = arm(1.0, True, True)
    assert name(good, good, monkeypatch) == C.PREFIX + "CARRY"
    assert name(arm(2.0, True, True), good, monkeypatch) == C.PREFIX + "OVER"
    assert name(arm(0.2, True, True), good, monkeypatch) == C.PREFIX + "LOW"
    assert name(arm(1.0, True, False), good, monkeypatch) == C.PREFIX + "FAIL-LEVEL"
    assert name(good, arm(0.2, True, True), monkeypatch) == C.PREFIX + "UNREPLICATED"


def test_no_reachable_state_is_unclassified(monkeypatch):
    """ratio x lower bound x bar 2 on both arms. A ratio below 0 cannot carry a positive lower bound. Bar 4 alone cannot fail here: a shift over C0R0_s0 at or below 0.257 is a shift over V2T_s0 below 0.10, so STILL-SHORT is read first."""
    states = [arm(r, lb, b2) for r, lb, b2 in itertools.product((-0.4, 0.2, 0.6, 1.0, 2.0), (True, False), (True, False)) if not (r < 0 and lb)]
    # a ratio above 1.5 with a lower bound at or below 0 is covered by OVER / OVER-LEVEL, which read the ratio only
    seen = {name(a, b, monkeypatch) for a in states for b in states}
    assert C.PREFIX + "UNCLASSIFIED" not in seen, seen
    assert {C.PREFIX + x for x in ("OVER-LEVEL", "LOW-LEVEL", "UNRESOLVED", "CARRY", "LOW", "OVER", "FAIL-LEVEL", "UNREPLICATED")} <= seen
