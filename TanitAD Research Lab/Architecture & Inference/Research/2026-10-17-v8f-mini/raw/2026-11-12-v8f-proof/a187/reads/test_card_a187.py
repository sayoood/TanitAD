"""tests of card_a187.py (ADD187): the seven names of section 3 (first matching), three-valued holds, the committed levers, the guard, the bar 4 floor, and the ENUMERATION of every reachable state:
every one of the seven names is reachable, no state falls outside {seven names, PENDING}, a PENDING reading is justified (two completions of the undecided inputs give two different names) and a decided reading is sound (every completion gives the same name)."""
import importlib.util, itertools, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load("card_a187.py")
G = load("guard_a187.py")
P = C.PREFIX
ARMS = C.ARMS


def arm(b1=True, b2=True, b4=True, b5=True, ok=True, ratio=1.0):
    return {"bars": {"b1": b1, "b2": b2, "b4": b4, "b5": b5}, "controls_ok": ok, "ratio": ratio}


def cl(worse=(), complete=True):
    return {"complete": complete, "worse": list(worse)}


def name(arms, cells=None, own_failing=None, x9=None):
    cells = cells or {a: cl() for a in ARMS}
    return C.card_name(dict(zip(ARMS, arms)), dict(zip(ARMS, cells)) if isinstance(cells, list) else cells, own_failing, x9)


# ---------------------------------------------------------------- the seven rows, one by one
def test_names_are_the_seven_of_the_card_in_order():
    assert C.NAMES == tuple(P + n for n in ("INVALID", "COST-REPL", "LEVEL", "CARRY", "OVER", "LOW", "MIXED")) and P == "V2F3-"
    assert [r[0] for r in C.ROWS] == [1, 2, 3, 4, 5, 6, 7]
    assert C.NEXT["COST-REPL"].startswith("reach set without act_embed at x3 sqrt(3) plus its twin")
    assert "RH_s1 / RH_s2" in C.NEXT["CARRY"] and "1.90814e-05" in C.NEXT["OVER"]


def test_carry_when_bars_1_2_4_pass_on_at_least_two_seeds():
    n, _, d = name([arm(), arm(), arm(b1=False)])
    assert n == P + "CARRY" and d["row"] == 4 and d["tallies"]["carry_seeds"] == [0, 100]
    n, _, d = name([arm(b4=False), arm(), arm()])
    assert n == P + "CARRY" and d["tallies"]["carry_seeds"] == [100, 200]
    assert name([arm(), arm(b4=False), arm(b1=False)])[0] != P + "CARRY"                      # one seed only: not a carry


def test_invalid_first_whatever_else_is_undecided_or_true():
    for bad in (arm(ok=False), arm(b5=False)):
        n, _, d = name([bad, arm(ok=None, b2=None), arm()], {a: cl(["A"], complete=False) for a in ARMS})
        assert n == P + "INVALID" and d["row"] == 1
    n, _, _ = name([arm(ok=None), arm(), arm()])                                              # an undecided control with no failing one: PENDING, never a name
    assert n.startswith("PENDING") and "row 1" in n


def test_cost_repl_needs_the_same_cell_in_two_of_three_pairs():
    n, _, d = name([arm(), arm(), arm()], {ARMS[0]: cl(["A"]), ARMS[1]: cl(["A"]), ARMS[2]: cl()})
    assert n == P + "COST-REPL" and d["cost"]["replicated_cells"] == ["A"]
    n, _, d = name([arm(), arm(), arm()], {ARMS[0]: cl(["A"]), ARMS[1]: cl(["B"]), ARMS[2]: cl()})        # different cells: no replicated cost
    assert n == P + "CARRY" and d["tallies"]["single_seed_costs"] == {ARMS[0]: ["A"], ARMS[1]: ["B"], ARMS[2]: []}
    n, _, _ = name([arm(), arm(), arm()], {ARMS[0]: cl(["A"]), ARMS[1]: cl(), ARMS[2]: cl(["A"])})
    assert n == P + "COST-REPL"
    n, _, _ = name([arm(), arm(), arm()], {a: cl(["A", "B"]) for a in ARMS})
    assert n == P + "COST-REPL"
    # a cost row beats LEVEL / CARRY / OVER / LOW
    n, _, _ = name([arm(b2=False), arm(b2=False), arm()], {ARMS[0]: cl(["A"]), ARMS[1]: cl(["A"]), ARMS[2]: cl()})
    assert n == P + "COST-REPL"


def test_level_when_bar_2_fails_on_two_of_three():
    n, _, d = name([arm(b2=False, b1=False), arm(b2=False), arm()])
    assert n == P + "LEVEL" and d["row"] == 3 and d["tallies"]["bar2_fail_seeds"] == [0, 100]
    assert name([arm(b2=False), arm(), arm()])[0] != P + "LEVEL"
    # LEVEL beats OVER / LOW
    assert name([arm(b2=False, ratio=2.0, b1=False), arm(b2=False, ratio=2.0, b1=False), arm(ratio=2.0, b1=False)])[0] == P + "LEVEL"


def test_over_and_low_need_two_seeds_and_bars_are_ignored_there():
    over = lambda: arm(b1=False, ratio=2.0)       # noqa: E731
    low = lambda: arm(b1=False, ratio=0.25)       # noqa: E731
    n, _, d = name([over(), over(), arm()])
    assert n == P + "OVER" and d["tallies"]["over_seeds"] == [0, 100]
    n, _, d = name([low(), arm(), low()])
    assert n == P + "LOW" and d["tallies"]["low_seeds"] == [0, 200]
    assert name([over(), low(), arm()])[0] == P + "MIXED"                                     # one of each, one good
    assert name([over(), low(), arm(b4=False)])[0] == P + "MIXED"
    assert name([over(), arm(b1=False, ratio=1.0, b4=False), low()])[0] == P + "MIXED"
    assert name([arm(b4=False), arm(b4=False), arm(b4=False)])[0] == P + "MIXED"             # in band, no shift over the floor on any seed
    # OVER beats LOW when both would hold (impossible with 3 seeds: documented by the enumeration), CARRY beats OVER (also exclusive)
    assert name([over(), over(), over()])[0] == P + "OVER"


def test_first_matching_order():
    # CARRY is checked before OVER / LOW but they are exclusive on three seeds; LEVEL before CARRY (exclusive too); INVALID before everything
    seq = [P + "INVALID", P + "COST-REPL", P + "LEVEL", P + "CARRY", P + "OVER", P + "LOW", P + "MIXED"]
    assert list(C.NAMES) == seq


# ---------------------------------------------------------------- three-valued behaviour
def test_pending_names_the_undecided_row_and_decided_rows_survive_missing_inputs():
    # two seeds already carry, the third is not read: still CARRY
    n, _, _ = name([arm(), arm(), arm(b1=None, b2=None, b4=None, ratio=None, ok=True)])
    assert n == P + "CARRY"
    # one carry, two unread: could still be a carry -> pending on the first row that can still match
    n, _, d = name([arm(), arm(b1=None, b2=None, b4=None, ratio=None), arm(b1=None, b2=None, b4=None, ratio=None)])
    assert n.startswith("PENDING") and d["row"] is None
    # an unread family on a pair keeps the cost row open
    n, _, d = name([arm(), arm(), arm()], {ARMS[0]: cl(["A"]), ARMS[1]: cl(complete=False), ARMS[2]: cl()})
    assert n.startswith("PENDING (row 2") and d["undecided_row"] == 2
    # two seeds that failed bar 2 decide LEVEL only once the cost row is decided: one unread pair alone cannot make a cell worse in two pairs, two unread pairs can
    n, _, _ = name([arm(b2=False), arm(b2=False), arm()], {ARMS[0]: cl(), ARMS[1]: cl(complete=False), ARMS[2]: cl()})
    assert n == P + "LEVEL"
    n, _, _ = name([arm(b2=False), arm(b2=False), arm()], {ARMS[0]: cl(), ARMS[1]: cl(complete=False), ARMS[2]: cl(complete=False)})
    assert n.startswith("PENDING (row 2")
    n, _, _ = name([arm(b2=False), arm(b2=False), arm()], {ARMS[0]: cl(), ARMS[1]: cl(), ARMS[2]: cl()})
    assert n == P + "LEVEL"
    # a worse cell listed on two pairs decides COST-REPL even when the third pair is unread
    n, _, _ = name([arm(), arm(), arm(b1=None)], {ARMS[0]: cl(["A"]), ARMS[1]: cl(["A"]), ARMS[2]: cl(complete=False)})
    assert n == P + "COST-REPL"
    # two incomplete pairs: an unlisted cell could be worse in both
    n, _, _ = name([arm(), arm(), arm()], {ARMS[0]: cl(complete=False), ARMS[1]: cl(complete=False), ARMS[2]: cl()})
    assert n.startswith("PENDING (row 2")
    # one incomplete pair and nothing listed: no cell can reach two pairs
    n, _, _ = name([arm(), arm(), arm()], {ARMS[0]: cl(complete=False), ARMS[1]: cl(), ARMS[2]: cl()})
    assert n == P + "CARRY"


def test_atleast_and_and3_truth_tables():
    for xs in itertools.product((True, False, None), repeat=3):
        t, n = xs.count(True), xs.count(None)
        want = True if t >= 2 else (False if t + n < 2 else None)
        assert C.atleast(list(xs)) is want, xs
    assert C.and3(True, True) is True and C.and3(True, None) is None and C.and3(None, False) is False and C.and3() is True


def test_ratio_hits_ignore_nan_and_unread():
    nan = float("nan")
    assert C.ratio_hit(None, "over") is None and C.ratio_hit(nan, "low") is None and C.ratio_hit(1.5, "over") is False and C.ratio_hit(1.5001, "over") is True
    assert C.ratio_hit(0.5, "low") is False and C.ratio_hit(0.4999, "low") is True


# ---------------------------------------------------------------- committed levers
def test_level_lever_resolution_from_the_failing_cells():
    arms_b2 = {ARMS[0]: False, ARMS[1]: False, ARMS[2]: True}
    sp = {ARMS[0]: ["L1|k5|speed"], ARMS[1]: ["L2|k5|lead_gap"]}
    assert C.resolve_lever(3, arms_b2, sp, None).startswith(C.TWO_REG)
    assert C.resolve_lever(3, arms_b2, {ARMS[0]: ["L2|k5|lead_gap"], ARMS[1]: ["L1|k10|lead_gap"]}, None).startswith(C.REPLACE_LEVER)
    assert "not resolved" in C.resolve_lever(3, arms_b2, {ARMS[0]: ["L2|k5|lead_gap"], ARMS[1]: None}, None)
    assert C.resolve_lever(3, {ARMS[0]: True, ARMS[1]: False, ARMS[2]: False}, {ARMS[1]: ["x|speed"], ARMS[2]: []}, None).startswith(C.TWO_REG)       # any failing seed
    # rows 6 and 7: x9's outcome in ADD186
    x9 = lambda b2, fc=None: {"b2": b2, "failing_cells": fc or {}}        # noqa: E731
    for row in (6, 7):
        assert C.resolve_lever(row, {}, {}, None).startswith("LEVEL lever at x9 not resolved")
        assert C.resolve_lever(row, {}, {}, x9([True, True])).startswith(C.SPLIT)
        assert C.resolve_lever(row, {}, {}, x9([True, None])).startswith("LEVEL lever at x9 not resolved")
        assert C.resolve_lever(row, {}, {}, x9([False, True], {"V2E_s0": ["L1|k5|speed"]})).startswith(C.TWO_REG)
        assert C.resolve_lever(row, {}, {}, x9([True, False], {"V2Eb_s0": ["L2|k5|lead_gap"]})).startswith(C.REPLACE_LEVER)
        assert "not resolved" in C.resolve_lever(row, {}, {}, x9([False, True], {}))
        assert C.resolve_lever(row, {}, {}, x9([False, False], {"V2E_s0": ["a|lead_gap"], "V2Eb_s0": ["b|speed"]})).startswith(C.TWO_REG)
    for row in (1, 2, 4, 5):
        assert C.resolve_lever(row, {}, {}, None) == C.NEXT[C.ROWS[row - 1][1]]


def test_card_name_carries_the_resolved_lever():
    own = {ARMS[0]: ["L1|k5|speed"], ARMS[1]: ["L2|k5|lead_gap"], ARMS[2]: []}
    n, _, d = name([arm(b2=False), arm(b2=False), arm()], None, own, None)
    assert n == P + "LEVEL" and d["next_lever_resolved"].startswith(C.TWO_REG) and d["next_lever"] == C.NEXT["LEVEL"]
    low = lambda: arm(b1=False, ratio=0.25)       # noqa: E731
    n, _, d = name([low(), low(), arm()], None, None, {"b2": [True, True], "failing_cells": {}})
    assert n == P + "LOW" and d["next_lever_resolved"].startswith(C.SPLIT)
    n, _, d = name([arm(b4=False), arm(b4=False), arm(b4=False)], None, None, {"b2": [False, True], "failing_cells": {"V2E_s0": ["L2|k5|lead_gap"]}})
    assert n == P + "MIXED" and d["next_lever_resolved"].startswith(C.REPLACE_LEVER)


# ---------------------------------------------------------------- floor and shifts
def test_bar4_floor_is_the_largest_control_pair_never_below_the_card_value():
    f = C.bar4_floor({"C0R0B_s0": -0.9785989758090675, "C0R0Bb_s0": -1.241294703945577, "C0R0Bc_s0": -1.10})
    assert f == 0.26270 and abs(-0.9785989758090675 - -1.241294703945577) < 0.26270                          # Bb - B = 0.262696 is the largest pair and sits just under the card constant: the constant holds
    assert abs(C.bar4_floor({"C0R0B_s0": -0.9785989758090675, "C0R0Bb_s0": -1.241294703945577 - 0.01, "C0R0Bc_s0": -1.10}) - (abs(-0.9785989758090675 - (-1.241294703945577 - 0.01)))) < 1e-12
    assert C.bar4_floor({"C0R0B_s0": -1.0, "C0R0Bb_s0": -1.0, "C0R0Bc_s0": -1.0}) == 0.26270                  # never below 0.26270
    assert C.bar4_floor({"C0R0B_s0": -1.0, "C0R0Bb_s0": -1.0, "C0R0Bc_s0": -0.2}) == 0.8                       # the third control sets the floor
    assert C.bar4_floor({"C0R0B_s0": -1.0, "C0R0Bb_s0": -1.5, "C0R0Bc_s0": -0.0}) == 1.5                       # the pair Bb - Bc (1.5) is the largest of the three, not the pair against C0R0B_s0
    assert C.bar4_floor({"C0R0B_s0": 0.0, "C0R0Bb_s0": -1.0, "C0R0Bc_s0": -1.0}) == 1.0                       # B - Bb and B - Bc
    assert C.bar4_floor({"C0R0B_s0": -1.0, "C0R0Bb_s0": -1.0}) is None and C.bar4_floor({"C0R0B_s0": -1.0, "C0R0Bb_s0": None, "C0R0Bc_s0": 1.0}) is None
    assert C.required_shift(0.17, -1.0) == 0.5 * 0.17 + 1.0 and C.required_shift(None, 0.0) is None


def test_reproduction_constants_are_adds185_values():
    assert C.FLOOR_PAIR_REPRODUCE == 0.26269572813650954 and C.V2DB_SLOPE_REPRODUCE == 0.04937208485189093 and round(C.FLOOR_PAIR_REPRODUCE, 5) == 0.2627


# ---------------------------------------------------------------- the guard (card section 0)
def test_guard_activates_only_on_third_seed_with_candidate_f():
    ok = {"card_name": "ACTCONS-V2EF-THIRD-SEED", "card_name_detail": {"candidate_dose": "F", "row": 3}}
    assert G.activation(ok)[0] is True
    for bad in ({"card_name": "ACTCONS-V2EF-CARRY", "card_name_detail": {"candidate_dose": "F"}}, {"card_name": "ACTCONS-V2EF-THIRD-SEED", "card_name_detail": {"candidate_dose": "E"}},
                {"card_name": "ACTCONS-V2EF-THIRD-SEED", "card_name_detail": {}}, {"card_name": "PENDING (dose F undecided)", "card_name_detail": {"row": None}}, {}, [], None, {"card_name": "ACTCONS-V2EF-THIRD-SEED"}):
        assert G.activation(bad)[0] is False, bad


def test_guard_exit_codes(tmp_path):
    import json, subprocess
    good = tmp_path / "g.json"
    good.write_text(json.dumps({"card_name": "ACTCONS-V2EF-THIRD-SEED", "card_name_detail": {"candidate_dose": "F"}}))
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps({"card_name": "ACTCONS-V2EF-OVER", "card_name_detail": {"candidate_dose": None}}))
    run = lambda p: subprocess.run([sys.executable, "-I", os.path.join(HERE, "guard_a187.py"), str(p)], capture_output=True, text=True, encoding="utf-8")        # noqa: E731
    assert run(good).returncode == 0 and run(bad).returncode == 5 and run(tmp_path / "absent.json").returncode == 5
    (tmp_path / "junk.json").write_text("{not json")
    assert run(tmp_path / "junk.json").returncode == 5


# ---------------------------------------------------------------- the enumeration: no unreachable and no uncovered state
def test_enumeration_every_name_is_reachable_and_nothing_else_appears():
    counts = C.enumerate_states()
    for n in C.NAMES:
        assert counts.get(n, 0) > 0, "UNREACHABLE name " + n
    extra = {k: v for k, v in counts.items() if k not in C.NAMES}
    assert set(extra) == {"PENDING (row 2 COST-REPL undecided)"}, extra                           # with every bar decided, only an unread family (an incomplete pair) can leave the name open
    assert sum(counts.values()) > 100_000


def test_enumeration_complete_pairs_leave_no_state_pending():
    S = [s for s in C.reduced_states(False) if s[1] is True]
    assert S
    seen = set()
    for tri in itertools.combinations_with_replacement(range(len(S)), 3):
        n = C.name_of_states([S[i] for i in tri])[0]
        assert n in C.NAMES, (tri, n)
        seen.add(n)
    assert seen == set(C.NAMES)                                                                    # all seven reachable among complete reads


def test_rule_is_symmetric_in_the_seeds():
    S = C.reduced_states(False)
    rnd = random.Random(7)
    for _ in range(4000):
        tri = [rnd.choice(S) for _ in range(3)]
        base = C.name_of_states(tri)[0]
        for perm in itertools.permutations(range(3)):
            assert C.name_of_states([tri[i] for i in perm])[0] == base


def test_projection_is_sufficient_on_random_full_states():
    full = C.arm_states(False)
    rnd = random.Random(11)
    red = {C.projection(s): s for s in C.reduced_states(False)}
    for _ in range(4000):
        tri = [rnd.choice(full) for _ in range(3)]
        proj = [red[C.projection(s)] for s in tri]
        assert C.name_of_states(tri)[0] == C.name_of_states(proj)[0]


def _completions(state):
    """every completion of one three-valued arm state: the undecided inputs take each admissible value (an incomplete pair may add any subset of the cells)"""
    v, c, s, b2, b4, lb, r = state
    vs = (True, False) if v is None else (v,)
    cs = [(True, tuple(sorted(set(s) | set(extra)))) for extra in ((), ("A",), ("B",), ("A", "B"))] if c is False else [(True, s)]
    b2s = (True, False) if b2 is None else (b2,)
    b4s = (True, False) if b4 is None else (b4,)
    rs = ("low", "mid", "high") if r is None else (r,)
    return [(vv, cc, ss, x2, x4, lb, rr) for vv in vs for cc, ss in cs for x2 in b2s for x4 in b4s for rr in rs]


def test_three_valued_reading_is_sound_and_pending_is_justified():
    S = C.reduced_states(True)
    rnd = random.Random(5)
    n_pending = n_decided = 0
    tried = 0
    while n_pending + n_decided < 1500 and tried < 200000:
        tried += 1
        tri = [rnd.choice(S) for _ in range(3)]
        size = 1
        for s in tri:
            size *= len(_completions(s))
        if size > 300:
            continue
        n, _, _ = C.name_of_states(tri)
        outs = set()
        for comp in itertools.product(*[_completions(s) for s in tri]):
            nm = C.name_of_states(list(comp))[0]
            outs.add(nm)
        assert all(o in C.NAMES for o in outs), outs
        if n.startswith("PENDING"):
            n_pending += 1
            assert len(outs) > 1, ("pending but every completion reads the same", tri, outs)
        else:
            n_decided += 1
            assert outs == {n}, ("decided reading changes under a completion", tri, n, outs)
    assert n_pending > 100 and n_decided > 100


def test_enumeration_of_lever_resolutions_covers_every_branch():
    outs = set()
    for x9b2 in ([True, True], [True, False], [False, True], [False, False], [None, True], [True, None]):
        for fc in ({}, {"V2E_s0": ["a|speed"]}, {"V2Eb_s0": ["a|lead_gap"]}, {"V2E_s0": ["a|lead_gap"], "V2Eb_s0": ["a|speed"]}, {"V2E_s0": [], "V2Eb_s0": []}):
            for row in (6, 7):
                t = C.resolve_lever(row, {}, {}, {"b2": x9b2, "failing_cells": fc})
                assert t and isinstance(t, str)
                outs.add(t if "not resolved" in t else t.split(" at x9")[0])
    assert outs == {C.SPLIT, C.TWO_REG, C.REPLACE_LEVER, "LEVEL lever at x9 not resolved: ADD186's x9 bar 2 undecided on a seed", "LEVEL lever at x9 not resolved: x9's failing cells not read"}
    own = set()
    for b2 in itertools.product((True, False), repeat=3):
        for fc in ({}, {a: ["x|speed"] for a in ARMS}, {a: ["x|lead_gap"] for a in ARMS}, {a: None for a in ARMS}):
            t = C.resolve_lever(3, dict(zip(ARMS, b2)), fc, None)
            assert t and isinstance(t, str)
            own.add(next(k for k in (C.TWO_REG, C.REPLACE_LEVER, "LEVEL lever not resolved: failing cells of a failing seed not read") if t.startswith(k)))
    assert own == {C.TWO_REG, C.REPLACE_LEVER, "LEVEL lever not resolved: failing cells of a failing seed not read"}
