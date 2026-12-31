"""edit_card_rows_a185.py -- freeze-time edit (coordinator, 2026-12-12, before any ADD185 data): three named rows for the outcomes the draft table left uncovered. Counted replacements; run once."""
import os

H = os.path.dirname(os.path.abspath(__file__))
p = H + "/card_a185.py"
s = open(p, encoding="utf-8").read()
old = '''    return PREFIX + "UNCLASSIFIED", "no row of the card's table matches: the coordinator reads the bars", detail
'''
assert s.count(old) == 1
new = '''    r, b1, b2 = a.get("ratio"), a["bars"].get("b1"), a["bars"].get("b2")      # freeze-time rows (card status paragraph): read last, so no drafted row changes
    if r is not None and r > RATIO_BAND[1] and b2 is False:
        return PREFIX + "OVER-LEVEL", "s / c* > 1.5 on V2D_s0 and bar 2 fails: the level is judged in band, so the dose comes down first", detail
    if r is not None and r < RATIO_BAND[0] and b2 is False:
        return PREFIX + "LOW-LEVEL", "s / c* < 0.5 on V2D_s0 and bar 2 fails: the level is lost before the response reaches the band", detail
    if b1 is False and in_band(a) and a.get("lb_pos") is False and b2 is True:
        return PREFIX + "UNRESOLVED", "s / c* in [0.5, 1.5] on V2D_s0 with a lower bound at or below 0: the response is not separated from zero", detail
    return PREFIX + "UNCLASSIFIED", "no row of the card's table matches: the coordinator reads the bars", detail
'''
s = s.replace(old, new)
old2 = "LOW, OVER, UNREPLICATED. A situation that no row covers reads UNCLASSIFIED (the draft fixes no row).\"\"\""
assert s.count(old2) == 1
s = s.replace(old2, "LOW, OVER, UNREPLICATED, then the three rows added at freeze: OVER-LEVEL, LOW-LEVEL, UNRESOLVED. A situation that no row covers reads UNCLASSIFIED.\"\"\"")
open(p, "w", encoding="utf-8", newline="\n").write(s)

t = H + "/test_card_rows_a185.py"
open(t, "w", encoding="utf-8", newline="\n").write('''"""test_card_rows_a185.py -- the three freeze-time rows of card ADD185, and an enumeration: no reachable bar state reads UNCLASSIFIED."""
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
''')
print("card_a185.py edited; test_card_rows_a185.py written")
