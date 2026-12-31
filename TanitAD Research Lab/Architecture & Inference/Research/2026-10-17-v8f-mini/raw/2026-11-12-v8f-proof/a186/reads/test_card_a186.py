"""test_card_a186.py -- the per-dose names and the nine card-level names of ADD186 (card_a186.py), driven by synthetic inputs; and the ENUMERATION: every reachable bar state of both doses is run through the real dose_name and card_name,
and every state that lands in row 9 (UNCLASSIFIED) is listed (written to ENUM_ROW9_A186.json next to this file when A186_ENUM_OUT is set, and pinned here)."""
import collections, importlib.util, itertools, json, os

H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("card_a186", os.path.join(H, "card_a186.py"))
C = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C)
P = C.PREFIX


def arm(ratio, lb, b2=True, b4=True, b3=True, b5=True, ok=True):
    inb = C.RATIO_BAND[0] <= ratio <= C.RATIO_BAND[1]
    b1 = bool(lb and inb)
    return {"bars": {"b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5}, "controls_ok": ok, "s": ratio * 0.17, "ratio": ratio, "lb_pos": lb}


def cells(mode):
    """cost mode per pair: None | 'worse_in' (separated worse, |D| inside the floor) | 'worse_out' (outside)"""
    base = {"lat": {"D": -0.001, "separated_worse": False}, "lon": {"D": -0.001, "separated_worse": False}}
    if mode == "worse_in":
        base["lat"] = {"D": 0.005, "separated_worse": True}
    if mode == "worse_out":
        base["lat"] = {"D": 0.2, "separated_worse": True}
    return base


FLOOR = {"lat": {"D": 0.01}, "lon": {"D": -0.05}}


def dose(d, a, b, ca=None, cb=None):
    T, B = C.ARMS[d]
    return C.dose_name(d, {T: a, B: b}, {T: cells(ca), B: cells(cb)}, FLOOR)


GOOD = lambda: arm(1.0, True)          # noqa: E731


# ---------------------------------------------------------------- constants and per-dose names
def test_constants_are_the_cards():
    assert C.PREFIX == "ACTCONS-V2EF-" and C.DOSES == ("F", "E") and C.ARMS == {"E": ("V2E_s0", "V2Eb_s0"), "F": ("V2F_s0", "V2Fb_s0")} and C.RATIO_BAND == (0.5, 1.5)
    assert [n for _, n, _ in C.ROWS] == ["INVALID", "CARRY", "THIRD-SEED", "COST-REPL", "BRACKETED", "OVER", "LEVEL", "LOW", "UNCLASSIFIED"] and [n for n, _, _ in C.ROWS] == list(range(1, 10))
    assert C.bar4_floor(-1.241294703945577, -0.9785989758090675) == 0.26269572813650954 == C.FLOOR_PAIR_REPRODUCE
    assert C.bar4_floor(-0.75, -0.95) == 0.257 and C.bar4_floor(None, -0.9) is None


def test_stillshort_is_not_used():
    src = open(os.path.join(H, "card_a186.py")).read()
    assert "def still_short" not in src and "STILL_SHORT" not in src
    # a dose whose response is short but whose level is kept reads LOW (the parent's STILL-SHORT row would have fired first)
    d = dose("E", arm(0.2, True), GOOD())
    assert d["suffix"] == "LOW" and d["name"] == "ACTCONS-V2E-LOW"


def test_the_per_dose_rows_of_the_parent_table():
    good = GOOD
    assert dose("E", good(), good())["suffix"] == "CARRY" and dose("F", good(), good())["name"] == "ACTCONS-V2F-CARRY"
    assert dose("E", arm(2.0, True), good())["suffix"] == "OVER"
    assert dose("E", arm(0.2, True), good())["suffix"] == "LOW"
    assert dose("E", arm(-0.4, False), good())["suffix"] == "LOW"
    assert dose("E", arm(1.0, True, b2=False), good())["suffix"] == "FAIL-LEVEL"
    assert dose("E", good(), arm(0.2, True))["suffix"] == "UNREPLICATED"
    assert dose("E", arm(2.0, True, b2=False), good())["suffix"] == "OVER-LEVEL"
    assert dose("E", arm(0.2, True, b2=False), good())["suffix"] == "LOW-LEVEL" and dose("E", arm(-0.4, False, b2=False), good())["suffix"] == "LOW-LEVEL"
    assert dose("E", arm(0.6, False), good())["suffix"] == "UNRESOLVED"
    assert dose("E", arm(1.0, True, b4=False), good())["suffix"] == "INSIDE-FLOOR"
    assert dose("E", good(), good(), "worse_out", None)["suffix"] == "FAIL-COST-FLOOR"
    assert dose("E", good(), good(), "worse_in", None)["suffix"] == "CARRY"                  # a single-seed cost inside the floor pair's |D|
    r = dose("E", good(), good(), "worse_in", "worse_in")
    assert r["suffix"] == "FAIL-COST-REPL" and r["replicated"] is True
    assert dose("E", arm(1.0, True, ok=False), good())["suffix"] == "INVALID" and dose("E", good(), arm(1.0, True, b5=False))["invalid"] is True
    assert dose("E", arm(1.0, True, ok=None), good())["pending"] is True and dose("E", arm(1.0, True, b2=None), good())["pending"] is True


# ---------------------------------------------------------------- card-level rows
def card(e, f):
    return C.card_name({"E": dict(e, dose="E"), "F": dict(f, dose="F")})


def d_(suffix, ratio=1.0, b2=True, b2b=True, rep=False, pend=False):
    return {"dose": "?", "suffix": suffix, "name": suffix, "pending": pend, "invalid": suffix == "INVALID", "why": "x", "ratio_seed0": ratio, "b2_seed0": b2, "b2_both": [b2, b2b], "replicated": rep, "detail": {}}


def test_the_nine_rows_by_name():
    ok = lambda **k: d_("CARRY", **k)      # noqa: E731
    assert card(d_("LOW", 0.2), d_("INVALID"))[0] == P + "INVALID"
    assert card(d_("INVALID"), d_("CARRY"))[0] == P + "INVALID"                              # row 1 before row 2
    n, why, det = card(d_("CARRY"), d_("CARRY"))
    assert n == P + "CARRY" and det["candidate_dose"] == "F" and "lower dose" in why and det["row"] == 2                  # both: the lower dose
    assert card(d_("CARRY"), d_("LOW", 0.2))[2]["candidate_dose"] == "E"
    n, why, det = card(d_("UNREPLICATED"), d_("INSIDE-FLOOR"))
    assert n == P + "THIRD-SEED" and det["candidate_dose"] == "F"                            # lower dose first
    for s in ("UNREPLICATED", "UNRESOLVED", "INSIDE-FLOOR", "FAIL-COST-FLOOR"):
        assert card(d_("OVER", 2.0), d_(s))[0] == P + "THIRD-SEED", s
    assert card(d_("OVER", 2.0), d_("FAIL-COST-REPL", rep=True))[0] == P + "COST-REPL"
    assert card(d_("OVER", 2.0), d_("LOW", 0.2))[0] == P + "BRACKETED"
    assert card(d_("OVER", 2.0, b2=False), d_("LOW", 0.2))[0] == P + "BRACKETED"             # whatever E's bar 2
    assert card(d_("LOW", 0.2), d_("OVER", 2.0))[0] == P + "OVER" and card(d_("OVER", 2.0), d_("OVER", 2.0))[0] == P + "OVER"
    n, why, det = card(d_("OVER-LEVEL", 2.0, b2=False), d_("LOW-LEVEL", 0.2, b2=False))
    assert n == P + "LEVEL" and det["candidate_dose"] == "F" and det["lowest_dose_with_response_reached"] == "E"
    assert card(d_("LOW", 0.2), d_("LOW-LEVEL", 0.2, b2=False))[0] == P + "LEVEL"
    assert card(d_("LOW", 0.2), d_("LOW", 0.2))[0] == P + "LOW"
    assert card(d_("LOW", 0.2), d_("FAIL-LEVEL", 1.0, b2=False))[0] == P + "LEVEL"
    assert card(d_("LOW", 0.2), d_("LOW", 0.2, b2=True, b2b=False))[0] == P + "LEVEL"        # bar 2 fails on the dose's second arm: the level is lost at that dose
    assert card(d_("LOW", 0.2, pend=True), d_("LOW", 0.2))[0].startswith("PENDING")
    for row in C.ROWS:
        assert row[2]


def test_bracketed_needs_bar2_kept_on_f_and_the_response_of_e():
    assert card(d_("OVER", 1.4), d_("LOW", 0.2))[0] != P + "BRACKETED"                          # E s / c* 1.4 is not > 1.5
    assert card(d_("OVER", 2.0), d_("LOW", 0.2, b2=False))[0] == P + "LEVEL"                 # F reads LOW but its bar 2 is not kept
    assert card(d_("OVER", 2.0), d_("LOW", 0.2))[2]["next_lever"].startswith("dose at the geometric mean, 3.30499e-05")
    assert card(d_("LOW", 0.2), d_("OVER", 2.0))[2]["next_lever"].startswith("dose at the geometric mean of x3 and x3 sqrt(3), 1.90814e-05")
    assert abs((4.34961e-05 * 2.51125e-05) ** 0.5 - 3.30499e-05) < 1e-10 and abs((4.8329e-06 * 3 * 2.51125e-05 / 3 * 3) ** 0.5 * 0 + (1.44987e-05 * 2.51125e-05) ** 0.5 - 1.90814e-05) < 1e-10


# ---------------------------------------------------------------- the enumeration
RATIO_LB = [(-0.4, False), (0.2, True), (0.2, False), (0.6, True), (0.6, False), (1.0, True), (1.0, False), (2.0, True), (2.0, False)]
ARM_STATES = [arm(r, lb, b2, b4) for (r, lb) in RATIO_LB for b2 in (True, False) for b4 in (True, False)]
COST_MODES = [(None, None), ("worse_in", None), (None, "worse_in"), ("worse_out", None), (None, "worse_out"), ("worse_in", "worse_in"), ("worse_out", "worse_out"), ("worse_in", "worse_out")]


def _key(d):
    cls = "lt" if d["ratio_seed0"] < 0.5 else ("in" if d["ratio_seed0"] <= 1.5 else "gt")
    return (d["suffix"], d["replicated"], cls, d["b2_seed0"], tuple(d["b2_both"]))


def reachable_dose_states(dname):
    """every dose result reachable from the decided bar states of its two arms (b5 True, controls ok) and the cost modes, one representative per summary key"""
    seen = {}
    for a, b in itertools.product(ARM_STATES, ARM_STATES):
        for ca, cb in COST_MODES:
            d = dose(dname, a, b, ca, cb)
            assert not d["pending"], "every input is present in every enumerated state"
            seen.setdefault(_key(d), (d, (a["ratio"], a["lb_pos"], a["bars"]["b2"], a["bars"]["b4"], b["ratio"], b["lb_pos"], b["bars"]["b2"], b["bars"]["b4"], ca, cb)))
    return seen


def test_enumeration_every_reachable_state_and_the_row_9_list():
    sE, sF = reachable_dose_states("E"), reachable_dose_states("F")
    suffixes = {k[0] for k in sE}
    assert suffixes <= {"CARRY", "FAIL-COST-REPL", "FAIL-COST-FLOOR", "FAIL-LEVEL", "LOW", "OVER", "UNREPLICATED", "OVER-LEVEL", "LOW-LEVEL", "UNRESOLVED", "INSIDE-FLOOR", "UNCLASSIFIED"}, suffixes
    seen, row9, rows = collections.Counter(), [], collections.Counter()
    for (ke, (de, ie)), (kf, (df, if_)) in itertools.product(sE.items(), sF.items()):
        n, why, det = C.card_name({"E": de, "F": df})
        assert not n.startswith("PENDING")
        seen[n] += 1
        rows[det["row"]] += 1
        if det["row"] == 9:
            row9.append({"E": {"suffix": ke[0], "ratio_class": ke[2], "bar2_seed0": ke[3], "bar2_both": list(ke[4]), "replicated": ke[1], "inputs": list(ie)},
                         "F": {"suffix": kf[0], "ratio_class": kf[2], "bar2_seed0": kf[3], "bar2_both": list(kf[4]), "replicated": kf[1], "inputs": list(if_)}})
    # a failed control on any arm reaches row 1 from every state of the other dose
    inv = dose("E", arm(1.0, True, ok=False), GOOD())
    assert all(C.card_name({"E": inv, "F": d})[2]["row"] == 1 for d, _ in sF.values())
    out = {"n_dose_summaries": {"E": len(sE), "F": len(sF)}, "n_pairs": sum(rows.values()), "rows": dict(rows), "row9_count": len(row9), "row9": row9}
    if os.environ.get("A186_ENUM_OUT"):
        json.dump(out, open(os.environ["A186_ENUM_OUT"], "w"), indent=1, default=str)
    # rows 1..8 are all reached except row 1 (needs a failed control, tested above)
    assert set(rows) >= {2, 3, 4, 5, 6, 7, 8}, dict(rows)
    print("ROW9", len(row9), "of", sum(rows.values()), dict(rows))
    assert KNOWN_ROW9 == row9, "the row 9 list changed: re-read it (ENUM_ROW9_A186.json) and update the pinned list"


KNOWN_ROW9 = []


def test_unclassified_names_row_9():
    n, why, det = card(d_("LOW", 0.2, b2=False, b2b=True, pend=False), d_("LOW", 0.2))
    assert n == P + "LEVEL"
    # a synthetic state that matches no row: E has no reading of its own and F reads a suffix outside every row
    n, why, det = card(d_("ZZ", 1.0), d_("ZZ", 1.0))
    assert n == P + "UNCLASSIFIED" and det["row"] == 9 and det["next_lever"] == "the coordinator reads the bars"
