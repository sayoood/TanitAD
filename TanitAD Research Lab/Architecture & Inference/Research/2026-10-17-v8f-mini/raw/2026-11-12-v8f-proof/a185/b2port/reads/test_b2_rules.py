"""test_b2_rules.py -- ADD185 AM2: the pure rules added by the amendment (floor rule, machine check), and an ENUMERATION of bar states through the real assembler decision (A.decide) in which every state is named; the one state the card
has no row for is PINNED here, not hidden."""
import collections, itertools, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import test_assemble_b2 as T          # noqa: E402

A, C = T.A, T.C
P = T.P


def test_bar4_floor_pure():
    assert C.FLOOR_BAR4_CARD == 0.257
    assert C.bar4_floor(-0.709, -0.966) == max(0.257, abs(-0.709 - -0.966))
    assert C.bar4_floor(-0.75, -0.95) == 0.257                         # |D| 0.20: the card constant stands
    assert abs(C.bar4_floor(-0.55, -0.95) - 0.40) < 1e-12              # |D| 0.40: harder
    assert abs(C.bar4_floor(-0.95, -0.55) - 0.40) < 1e-12              # absolute difference
    assert C.bar4_floor(None, -0.95) is None and C.bar4_floor(-0.75, None) is None          # unread: undecided, never the constant
    for hi, lo in ((-0.3, -0.9), (0.0, -0.1), (-0.5, -0.5)):
        assert C.bar4_floor(hi, lo) >= 0.257                                # it can only get harder


def test_machine_check_pure():
    pairs = {"C0R0B_s0-C0R0_s0": 0.05, "C0R0Bb_s0-C0R0b_s0": -0.10, "V2TB_s0-V2T_s0": 0.30}
    m = C.machine_check(pairs, 0.20)
    assert m["do_not_pool"] is False and m["v2t_pair_exceeds_floor_beside"] is True and "not met" in m["statement"]            # the treated pair exceeds, but is not a control pair
    m = C.machine_check(dict(pairs, **{"C0R0B_s0-C0R0_s0": 0.21}), 0.20)
    assert m["do_not_pool"] is True and m["statement"].startswith("MACHINE CHECK (ADD185 AM2 section 3): a control pair differs on A4 L2 k5 by more than the box-2 floor pair does")
    assert "pod and box-2 arms are not to be pooled or compared, and ADD182's and ADD184's pod numbers stand only against their own pod controls" in m["statement"]
    m = C.machine_check(dict(pairs, **{"C0R0Bb_s0-C0R0b_s0": -0.2001}), 0.20)                    # sign does not matter, |d| counts
    assert m["do_not_pool"] is True and m["pairs"]["C0R0Bb_s0-C0R0b_s0"]["exceeds_floor"] is True
    m = C.machine_check({"C0R0B_s0-C0R0_s0": 0.20, "C0R0Bb_s0-C0R0b_s0": -0.20, "V2TB_s0-V2T_s0": 0.0}, 0.20)       # equal: not MORE than
    assert m["do_not_pool"] is False
    m = C.machine_check(dict(pairs, **{"C0R0B_s0-C0R0_s0": None}), 0.20)
    assert m["do_not_pool"] is None and "NOT DECIDED" in m["statement"]                          # unread control pair, nothing exceeds
    m = C.machine_check(dict(pairs, **{"C0R0B_s0-C0R0_s0": None, "C0R0Bb_s0-C0R0b_s0": 0.5}), 0.20)
    assert m["do_not_pool"] is True                                                              # an exceeding pair decides even if the other is unread
    m = C.machine_check(pairs, None)
    assert m["do_not_pool"] is None
    assert C.MACHINE_PAIRS == ("C0R0B_s0-C0R0_s0", "C0R0Bb_s0-C0R0b_s0", "V2TB_s0-V2T_s0") and C.CONTROL_PAIRS == C.MACHINE_PAIRS[:2]


def test_card_names_are_the_parents_unchanged():
    assert C.PREFIX == "ACTCONS-V2D-" and C.ARMS == ("V2DB_s0", "V2DBb_s0") and C.RATIO_BAND == (0.5, 1.5) and C.STILL_SHORT_SHIFT == 0.10
    assert C.BASES == ("INVALID", "FAIL-COST", "FAIL-LEVEL", "FAIL-RESPONSE")


# ---------------------------------------------------------------- enumeration
def _ci(s, wide):
    return (s - 0.2, s + 0.2) if wide else (s - 0.04, s + 0.04)


def _cells(worse):
    return {c: {"D": (0.2 if worse and c == T.LAT else -0.001), "interval": [0, 0], "separated_worse": bool(worse and c == T.LAT)} for c in T.CELLS}


def state(sD, wD, sDb, wDb, cC, cCb, sT, wor_t, wor_b, par, fam, cstar=0.17):
    """the decision of the REAL assembler (A.decide) on synthetic inputs: V2DB_s0 / V2DBb_s0 slopes with a narrow or wide interval, the box-2 controls, V2TB_s0, bar 2 flags, the par clause, the family cost mode"""
    imag = {"V2DB_s0": T.imag(sD, _ci(sD, wD), 0.5, wor_t), "V2DBb_s0": T.imag(sDb, _ci(sDb, wDb), 0.5, wor_b), "C0R0B_s0": T.imag(cC, (cC - 0.1, cC + 0.1), -1.0),
            "C0R0Bb_s0": T.imag(cCb, (cCb - 0.1, cCb + 0.1), -0.5), "V2TB_s0": T.imag(sT, (sT - 0.1, sT + 0.1), 0.5)}
    ceil = {"V2DB_s0": cstar, "V2DBb_s0": cstar}
    fam_d = {"bar3": {"ADD185": {"pairs": {"V2DB-C0R0B": {"bar3": "FAIL" if fam in ("repl", "single") else "PASS"}, "V2DBb-C0R0Bb": {"bar3": "FAIL" if fam == "repl" else "PASS"}}}},
             "pairs": {"V2DB-C0R0B": {"cells": _cells(fam in ("repl", "single"))}, "V2DBb-C0R0Bb": {"cells": _cells(fam == "repl")}}, "floor": {"cells": {k: {"D": d} for k, d in T.FLOOR_D.items()}}}
    floors = {2: C.bar4_floor(A.S_OF(imag["C0R0Bb_s0"]), A.S_OF(imag["C0R0B_s0"]))}
    extra = {"shift_v2db_over_v2tb": A.S_OF(imag["V2DB_s0"]) - A.S_OF(imag["V2TB_s0"]), "par_last_v2db": par, "par_last_v2tb": 0.10}
    return A.decide(imag, ceil, fam_d, {"V2DB_s0": True, "V2DBb_s0": True}, floors, {"neg3": -1.305, "c0r0": -0.966}, None, None, None, None, None, extra, None)


GRID = list(itertools.product((-0.6, 0.0, 0.1, 0.3, 0.6), (False, True), (-0.6, 0.0, 0.1, 0.3, 0.6), (False, True), (-0.97, 0.0), (-0.7, 0.1), (-0.19, 0.1), (False, True), (False, True), (0.05, 0.2), ("none", "repl", "single")))
KNOWN = {P + x for x in ("INVALID", "STILL-SHORT", "CARRY", "FAIL-COST-REPL", "FAIL-COST-FLOOR", "FAIL-LEVEL", "LOW", "OVER", "UNREPLICATED", "OVER-LEVEL", "LOW-LEVEL", "UNRESOLVED", "INSIDE-FLOOR")}


def _is_the_pinned_gap(r):
    """the single state no card row covers: V2DB_s0 passes bars 1, 2, 3, 5 and fails bar 4 (STILL-SHORT quiet, no cost row, no level row)"""
    b = r["bars"]["V2DB_s0"]
    return bool(b["bar1"]["pass"] is True and b["bar2"]["pass"] is True and b["bar3"]["pass"] is True and b["bar5"]["pass"] is True and b["bar4"]["pass"] is False)


def test_enumeration_every_bar_state_is_named():
    seen, unnamed = collections.Counter(), []
    for g in GRID:
        r = state(*g)
        n = r["card_name"]
        seen[n] += 1
        assert not n.startswith("PENDING"), (g, n)                  # every input is present in every state
        assert n in KNOWN, (g, n)                                   # AM3: no state is unnamed
        if n == P + "INSIDE-FLOOR":
            unnamed.append((g, r))
        for a in ("V2DB_s0", "V2DBb_s0"):                           # per-arm names are the card's six or PASS
            assert r["names"][a].startswith(P) and r["names"][a].split("-")[2] in ("PASS", "INVALID", "FAIL"), r["names"][a]
    assert KNOWN - {P + "INVALID"} <= set(seen), sorted(KNOWN - set(seen))        # every drafted and freeze-time row is reached (INVALID needs a failed control: tested in test_assemble_b2)
    assert unnamed, "the pinned gap must be reachable by the enumeration (if this fails the card or the code changed: re-read the gap note)"
    for g, r in unnamed:
        assert _is_the_pinned_gap(r), (g, r["bars"])               # NO OTHER state is unnamed


def test_the_pinned_gap_is_only_reachable_through_a_hard_floor():
    """the pod card's argument that bar 4 alone cannot fail (STILL-SHORT is read first) rested on the constant floor 0.257. AM2's floor is data-dependent: V2DB_s0 can pass bar 1 (s >= 0.5 c* > 0) and fail bar 4 only when
    s - s(C0R0B_s0) <= max(0.257, |floor pair|), i.e. with a control slope above s - floor. Region of the banked box-2-like numbers (control near -0.95, floor pair below 0.257): never."""
    for sD, wD in ((0.1, False), (0.2, False), (0.5, False)):
        r = state(sD, wD, 0.2, False, -0.95, -0.75, -0.2, False, False, 0.05, "none")
        assert r["card_name"] != P + "INSIDE-FLOOR" and r["bars"]["V2DB_s0"]["bar4"]["pass"] is True
    r = state(0.1, False, 0.2, False, -0.97, 0.1, -0.2, False, False, 0.05, "none")                   # floor pair 1.07: reachable, and it reads INSIDE-FLOOR
    assert r["card_name"] == P + "INSIDE-FLOOR" and _is_the_pinned_gap(r) and r["bars"]["V2DB_s0"]["bar4"]["floor"] > 1.0


def test_inside_floor_says_why():
    r = state(0.1, False, 0.2, False, -0.97, 0.1, -0.2, False, False, 0.05, "none")
    assert "inside the box-2 floor" in r["card_name_why"]
