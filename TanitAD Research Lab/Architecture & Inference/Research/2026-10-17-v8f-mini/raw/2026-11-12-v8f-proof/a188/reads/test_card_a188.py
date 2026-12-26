"""card_a188.py: the five names of PREREG_V8F_PROOF_ADD188 section 4, first matching, three-valued; enumeration of every abstract state; planted rows and mutations of the rule."""
import importlib.util, itertools, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True


def load(path=None):
    spec = importlib.util.spec_from_file_location("card_a188_t", path or os.path.join(HERE, "card_a188.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load()
B, Cc = C.PAIRS


def inp(ok=(True, True), bar5=True, bars=(True, True, True), d6=(0.05, 0.06), cells=None):
    cells = cells or {B: {"complete": True, "worse": []}, Cc: {"complete": True, "worse": []}}
    return {"controls_ok": {B: ok[0], Cc: ok[1]}, "bar5": bar5, "bars": {"b1": bars[0], "b2": bars[1], "b3": bars[2]}, "d6": {B: d6[0], Cc: d6[1]}, "cells": cells}


def name(i):
    return C.card_name(i)[0]


def test_five_names_in_card_order():
    assert C.NAMES == ("R1-INVALID", "R1-COST", "R1-CARRY", "R1-SPLIT", "R1-NO-GAIN")
    assert C.ROLLOUT_K == (10, 7, 3) and C.CONTROL_OF == {"C0R1Bb_s0": "C0R0Bb_s0", "C0R1Bc_s0": "C0R0Bc_s0"} and C.FINETUNE_SEED == {"C0R1Bb_s0": 100, "C0R1Bc_s0": 200}


def test_each_name_has_a_planted_row():
    assert name(inp()) == "R1-CARRY"
    assert name(inp(bar5=False)) == "R1-INVALID"
    assert name(inp(ok=(True, False))) == "R1-INVALID"
    assert name(inp(bars=(False, True, True))) == "R1-NO-GAIN"
    assert name(inp(bars=(True, False, True))) == "R1-NO-GAIN"
    assert name(inp(bars=(True, True, False))) == "R1-NO-GAIN"
    assert name(inp(bars=(False, True, True), d6=(0.05, -0.04))) == "R1-SPLIT"
    assert name(inp(bars=(False, True, True), d6=(-0.05, 0.04))) == "R1-SPLIT"
    assert name(inp(bars=(False, True, True), d6=(-0.05, -0.04))) == "R1-NO-GAIN"
    assert name(inp(bars=(False, True, True), d6=(0.0, 0.04))) == "R1-NO-GAIN"          # a zero is not a sign
    cells = {B: {"complete": True, "worse": ["A", "C"]}, Cc: {"complete": True, "worse": ["A"]}}
    n, why, det = C.card_name(inp(cells=cells))
    assert n == "R1-COST" and det["cost"]["replicated_cells"] == ["A"] and "A" in why
    assert C.card_name(inp(cells=cells))[2]["next_lever"].startswith("the half dose --wm-rollout-k 5 3 2")


def test_first_matching_order():
    cells = {B: {"complete": True, "worse": ["A"]}, Cc: {"complete": True, "worse": ["A"]}}
    assert name(inp(bar5=False, cells=cells)) == "R1-INVALID"          # a failed control beats a cost
    assert name(inp(cells=cells)) == "R1-COST"                         # a cost beats CARRY
    assert name(inp(cells=cells, bars=(False, True, True), d6=(0.05, -0.04))) == "R1-COST"          # a cost beats SPLIT
    one = {B: {"complete": True, "worse": ["A"]}, Cc: {"complete": True, "worse": []}}
    assert name(inp(cells=one)) == "R1-CARRY"                          # a single-pair cost does not stop a CARRY
    assert C.card_name(inp(cells=one))[2]["single_pair_costs"][B] == ["A"]


def test_three_valued_pending_and_early_invalid():
    assert name(inp(bar5=None)).startswith("PENDING")
    assert name(inp(bar5=False, ok=(None, None), bars=(None, None, None), d6=(None, None))) == "R1-INVALID"          # INVALID decides whatever else is undecided
    assert name(inp(bars=(None, True, True))).startswith("PENDING")
    assert name(inp(bars=(False, None, True))) == "R1-NO-GAIN"          # a False bar decides CARRY false whatever the others read
    inc = {B: {"complete": False, "worse": []}, Cc: {"complete": True, "worse": []}}
    assert name(inp(cells=inc)) == "R1-CARRY"                          # one unread pair cannot make a cell worse on both pairs
    inc2 = {B: {"complete": False, "worse": []}, Cc: {"complete": True, "worse": ["A"]}}
    assert name(inp(cells=inc2)).startswith("PENDING")                 # the unread pair could make A worse on both
    both = {B: {"complete": False, "worse": []}, Cc: {"complete": False, "worse": []}}
    assert name(inp(cells=both)).startswith("PENDING")
    assert name(inp(bars=(False, True, True), d6=(0.1, None))).startswith("PENDING")


def test_enumeration_reaches_every_name_and_only_the_names():
    c = C.enumerate_states()
    for n in C.NAMES:
        assert c.get(n, 0) > 0, n
    other = {k: v for k, v in c.items() if k not in C.NAMES and k != "_states"}
    assert set(other) <= {"PENDING (row 2 COST undecided)"}, other          # with every input read the only open row is an unread family on a pair
    assert c["_states"] == sum(v for k, v in c.items() if k != "_states")


def test_enumeration_is_symmetric_in_the_two_pairs():
    for ps in itertools.product(C.pair_states(False), repeat=2):
        for gs in C.global_states(False):
            a, b = C.build(ps, gs), C.build(ps[::-1], gs)
            assert (a is None) == (b is None)
            if a is not None:
                assert C.card_name(a)[0] == C.card_name(b)[0]


def test_three_valued_never_changes_a_decided_name_under_completion():
    rnd = random.Random(7)
    S3, G3 = C.pair_states(True), C.global_states(True)
    checked = 0
    for _ in range(1500):
        ps = (rnd.choice(S3), rnd.choice(S3)); gs = rnd.choice(G3)
        i = C.build(ps, gs)
        if i is None:
            continue
        n0 = C.card_name(i)[0]
        und = [("ok", 0), ("ok", 1)] + [("g", k) for k in range(4)]
        # complete every undecided input two-valued in a random way: a decided name must stay
        for _ in range(4):
            ps2 = [list(p) for p in ps]; gs2 = list(gs)
            for p in ps2:
                p[0] = rnd.choice((True, False)) if p[0] is None else p[0]
                p[3] = rnd.choice(("pos", "neg", "zero")) if p[3] is None else p[3]
            gs2 = [rnd.choice((True, False)) if g is None else g for g in gs2]
            i2 = C.build([tuple(p) for p in ps2], tuple(gs2))
            if i2 is None:
                continue
            n1 = C.card_name(i2)[0]
            if not n0.startswith("PENDING"):
                assert n1 == n0, (ps, gs, n0, n1)
            checked += 1
    assert checked > 500


def test_mutations_of_the_rule_are_caught(tmp_path):
    src = open(os.path.join(HERE, "card_a188.py"), encoding="utf-8").read()
    def mutant(a, b):
        assert a in src, a
        d = tmp_path / ("m%d" % len(os.listdir(tmp_path)))
        d.mkdir()
        p = str(d / "card_a188.py")
        open(p, "w", encoding="utf-8").write(src.replace(a, b, 1))
        return load(p)
    # replicated cost needs BOTH pairs
    m = mutant("if all(v is True for v in vals):", "if any(v is True for v in vals):")
    one = {B: {"complete": True, "worse": ["A"]}, Cc: {"complete": True, "worse": []}}
    assert name(inp(cells=one)) == "R1-CARRY" and m.card_name(inp(cells=one))[0] == "R1-COST"
    # the split needs opposite signs
    m = mutant("return bool((v[0] > 0 and v[1] < 0) or (v[0] < 0 and v[1] > 0))", "return bool(v[0] != v[1])")
    assert name(inp(bars=(False, True, True), d6=(0.05, 0.06))) == "R1-NO-GAIN" and m.card_name(inp(bars=(False, True, True), d6=(0.05, 0.06)))[0] == "R1-SPLIT"
    # bar 5 folded into INVALID
    m = mutant("vals = [(controls_ok or {}).get(p) for p in PAIRS] + [bar5]", "vals = [(controls_ok or {}).get(p) for p in PAIRS]")
    assert name(inp(bar5=False)) == "R1-INVALID" and m.card_name(inp(bar5=False))[0] == "R1-CARRY"
    # CARRY needs all three bars
    m = mutant("3: and3(bars.get(\"b1\"), bars.get(\"b2\"), bars.get(\"b3\"))", "3: and3(bars.get(\"b1\"), bars.get(\"b2\"))")
    assert name(inp(bars=(True, True, False))) == "R1-NO-GAIN" and m.card_name(inp(bars=(True, True, False)))[0] == "R1-CARRY"
