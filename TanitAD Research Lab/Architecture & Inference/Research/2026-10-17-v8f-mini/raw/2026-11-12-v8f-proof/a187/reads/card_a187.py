"""card_a187.py -- ADD187 decision rules, PURE (no file reads): the seven card names of PREREG_V8F_PROOF_ADD187 section 3 (FIRST MATCHING), the three-valued "holds" counting, the committed next lever of each row, and an
enumeration of every abstract state (used by the tests and callable as `python card_a187.py --enumerate`). The frozen card wins over any code that disagrees.

Arms: V2F_s0 (fine-tune seed 0, control C0R0B_s0), V2Fb_s0 (seed 100, control C0R0Bb_s0), V2Fc_s0 (seed 200, control C0R0Bc_s0); all x3 sqrt(3) (W 2.51125e-05). Each arm is read against its OWN-seed control.
"Holds" = at least 2 of the 3 seeds. "Cost" = a family cell separated worse against its own-seed control.
Per-arm input: {"bars": {"b1".."b5": True / False / None}, "controls_ok": True / False / None, "ratio": s / c* (None while unread)}; per-arm cells: {"complete": bool, "worse": [cell, ...]} (complete = all four families of the pair were read).
Every condition is THREE-VALUED (True / False / None). A row decides the name only when every earlier row is False and it is True; an undecided earlier row gives PENDING. "At least 2 of 3" is True with two True seeds, False when two seeds cannot be reached
even if every undecided seed turned out True, and None otherwise. INVALID (row 1) is True as soon as any arm's control fails, whatever else is undecided.
Row meaning (bars of ADD185 with AM2 / AM3 as read by ADD186):
  bar 1 = the A4 L2 k5 slope s is above zero (lower bound) and s / c* lies in [0.5, 1.5];  bar 2 = no A3 cell worse than copy and no L1 k10 / L2 k5 lead_gap cell separated worse than the own-seed control;
  bar 4 = the shift over the own-seed control exceeds the floor (largest |A4 L2 k5 difference| among the three control pairs, never below 0.26270);  bar 5 = the NEG3 reader control (a control, folded into INVALID).
"""
PREFIX = "V2F3-"
ARMS = ("V2F_s0", "V2Fb_s0", "V2Fc_s0")
CONTROL_OF = {"V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0", "V2Fc_s0": "C0R0Bc_s0"}
FINETUNE_SEED = {"V2F_s0": 0, "V2Fb_s0": 100, "V2Fc_s0": 200}
RATIO_BAND = (0.5, 1.5)
FLOOR_BAR4_CARD = 0.26270                      # card section 2: "never below 0.26270"
FLOOR_PAIR_REPRODUCE = 0.26269572813650954          # ADD185's C0R0Bb_s0 - C0R0B_s0 on A4 L2 k5: a reader control (1e-9)
V2DB_SLOPE_REPRODUCE = 0.04937208485189093          # ADD185's V2DB_s0 A4 L2 k5 slope: a reader control (1e-9)
REPLACE_LEVER = "vector target on the R1 rollout recipe (--wm-rollout-k 10 7 3)"
TWO_REG = "two-regressor target"
SPLIT = "split target (ADD185's STILL-SHORT row)"

ROWS = [(1, "INVALID", "fix the reader or the build first"),
        (2, "COST-REPL", "reach set without act_embed at x3 sqrt(3) plus its twin, own card"),
        (3, "LEVEL", "failing cell speed (on any failing seed): two-regressor target; lead_gap only: the vector target on the R1 rollout recipe (--wm-rollout-k 10 7 3). Own card"),
        (4, "CARRY", "RH_s1 / RH_s2 replication at x3 sqrt(3) (beta and rho per base), own note"),
        (5, "OVER", "dose 1.90814e-05 plus its twin, own note"),
        (6, "LOW", "x9 is the dose that reaches the response: the LEVEL lever of row 3 at x9, named by x9's failing cell in ADD186; if x9 kept bar 2 on both seeds, the split target"),
        (7, "MIXED", "no carry; the LEVEL lever at x9, as row 6")]
NEXT = {n: t for _, n, t in ROWS}
NAMES = tuple(PREFIX + n for _, n, _ in ROWS)


def and3(*xs):
    """three-valued AND: False dominates, then None, else True"""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def atleast(vals, k=2):
    """three-valued 'at least k of the values are True': True with k True; False when k cannot be reached even if every None turns out True; else None"""
    t = sum(1 for v in vals if v is True)
    n = sum(1 for v in vals if v is None)
    if t >= k:
        return True
    if t + n < k:
        return False
    return None


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def ratio_hit(ratio, kind):
    """kind 'over': s / c* > 1.5; 'low': s / c* < 0.5; None while the ratio is unread"""
    if not _num(ratio):
        return None
    return bool(ratio > RATIO_BAND[1]) if kind == "over" else bool(ratio < RATIO_BAND[0])


def arm_valid(a):
    """the arm's control verdict: its controls (build, trainer record, reader, argv, floor pair, ceilings) and its bar 5 (the NEG3 reader control)"""
    return and3(a.get("controls_ok"), (a.get("bars") or {}).get("b5"))


def cost_state(cells):
    """cells: {arm: {"complete": bool, "worse": [cell, ...]}} -> (state, replicated, undecided_cells, detail). The same cell separated worse in at least 2 of the 3 pairs = COST-REPL.
    A pair that is not complete (a family not read) may hide further worse cells: it counts as undecided for every cell, including a cell nobody has listed yet."""
    arms = list(ARMS)
    worse = {a: set((cells.get(a) or {}).get("worse") or []) for a in arms}
    incomplete = [a for a in arms if not (cells.get(a) or {}).get("complete")]
    universe = sorted(set().union(*worse.values()))
    rep, und = [], []
    per_cell = {}
    for k in universe:
        vals = [True if k in worse[a] else (None if a in incomplete else False) for a in arms]
        st = atleast(vals)
        per_cell[k] = {"seeds_worse": [FINETUNE_SEED[a] for a in arms if k in worse[a]], "state": st}
        if st is True:
            rep.append(k)
        elif st is None:
            und.append(k)
    unseen = len(incomplete) >= 2          # a cell nobody lists could still be worse in two incomplete pairs
    state = True if rep else (None if (und or unseen) else False)
    return state, rep, und, {"per_cell": per_cell, "incomplete_pairs": incomplete, "unlisted_cell_possible": bool(unseen)}


def single_costs(cells):
    """beside: the cells separated worse in exactly one pair, per arm"""
    worse = {a: set((cells.get(a) or {}).get("worse") or []) for a in ARMS}
    return {a: sorted(k for k in worse[a] if sum(1 for b in ARMS if k in worse[b]) == 1) for a in ARMS}


def rows_state(arms, cells):
    """the three-valued condition of each row, in order: {1: ..., 7: True}"""
    vals = [arm_valid(arms[a]) for a in ARMS]
    r1 = True if any(v is False for v in vals) else (None if any(v is None for v in vals) else False)
    r2, rep, und, cdet = cost_state(cells)
    r3 = atleast([None if arms[a]["bars"].get("b2") is None else (arms[a]["bars"]["b2"] is False) for a in ARMS])
    r4 = atleast([and3(arms[a]["bars"].get("b1"), arms[a]["bars"].get("b2"), arms[a]["bars"].get("b4")) for a in ARMS])
    r5 = atleast([ratio_hit(arms[a].get("ratio"), "over") for a in ARMS])
    r6 = atleast([ratio_hit(arms[a].get("ratio"), "low") for a in ARMS])
    return {1: r1, 2: r2, 3: r3, 4: r4, 5: r5, 6: r6, 7: True}, {"replicated_cells": rep, "undecided_cells": und, "cost": cdet}


def _has_speed(cells_list):
    return any("speed" in str(k) for k in (cells_list or []))


def resolve_lever(row, arms_b2, own_failing, x9):
    """the committed next lever with its branch resolved from the reads.
    row 3: the failing cells of the seeds whose bar 2 fails; row 6 / 7: x9's failing cells in ADD186 (x9 = {"b2": [b2 of V2E_s0, b2 of V2Eb_s0], "failing_cells": {arm: [cells]}} or None).
    Rule text of the card: a failing cell speed (on any failing seed) -> two-regressor target; lead_gap only -> the vector target on the R1 rollout recipe. A failing set with neither named cell resolves like lead_gap only (stated)."""
    if row in (1, 2, 4, 5):
        return NEXT[ROWS[row - 1][1]]
    if row == 3:
        failing = [a for a in ARMS if arms_b2.get(a) is False]
        cells = {a: (own_failing or {}).get(a) for a in failing}
        if any(v is None for v in cells.values()):
            return "LEVEL lever not resolved: failing cells of a failing seed not read"
        if any(_has_speed(v) for v in cells.values()):
            return "%s (a speed cell fails on seed %s)" % (TWO_REG, ", ".join(str(FINETUNE_SEED[a]) for a in failing if _has_speed(cells[a])))
        return "%s (lead_gap only fails, or no speed cell: stated)" % REPLACE_LEVER
    # rows 6 and 7: the LEVEL lever at x9
    if not x9 or not isinstance(x9.get("b2"), (list, tuple)) or len(x9["b2"]) != 2:
        return "LEVEL lever at x9 not resolved: ADD186's x9 reads absent"
    b2 = list(x9["b2"])
    if any(v is None for v in b2):
        return "LEVEL lever at x9 not resolved: ADD186's x9 bar 2 undecided on a seed"
    if all(v is True for v in b2):
        return "%s at x9 (x9 kept bar 2 on both seeds)" % SPLIT
    fc = x9.get("failing_cells") or {}
    failing = [a for a, v in zip(("V2E_s0", "V2Eb_s0"), b2) if v is False]
    cells = {a: fc.get(a) for a in failing}
    if any(v is None for v in cells.values()):
        return "LEVEL lever at x9 not resolved: x9's failing cells not read"
    if any(_has_speed(v) for v in cells.values()):
        return "%s at x9 (a speed cell fails at x9)" % TWO_REG
    return "%s at x9 (lead_gap only fails at x9, or no speed cell: stated)" % REPLACE_LEVER


def card_name(arms, cells, own_failing=None, x9=None):
    """arms: {arm: {"bars", "controls_ok", "ratio"}}, cells: {arm: {"complete", "worse"}} for the three arms of ARMS.
    Returns (name, why, detail); detail {"row", "next_lever", "next_lever_resolved", "rows_state", "tallies", ...}. PENDING (undecided) when a row that could still match is undecided."""
    for a in ARMS:
        if a not in arms or a not in cells:
            raise KeyError("arm %s missing from the inputs" % a)
    st, cdet = rows_state(arms, cells)
    tally = {
        "bar2_fail_seeds": [FINETUNE_SEED[a] for a in ARMS if arms[a]["bars"].get("b2") is False],
        "carry_seeds": [FINETUNE_SEED[a] for a in ARMS if and3(arms[a]["bars"].get("b1"), arms[a]["bars"].get("b2"), arms[a]["bars"].get("b4")) is True],
        "over_seeds": [FINETUNE_SEED[a] for a in ARMS if ratio_hit(arms[a].get("ratio"), "over") is True],
        "low_seeds": [FINETUNE_SEED[a] for a in ARMS if ratio_hit(arms[a].get("ratio"), "low") is True],
        "single_seed_costs": single_costs(cells)}
    det = {"rows_state": {str(k): v for k, v in st.items()}, "tallies": tally, "cost": cdet}
    arms_b2 = {a: arms[a]["bars"].get("b2") for a in ARMS}
    for row, nm, _ in ROWS:
        v = st[row]
        if v is None:
            det.update({"row": None, "undecided_row": row})
            return "PENDING (row %d %s undecided)" % (row, nm), "an input of row %d is not read yet and could still make it match" % row, det
        if v is True:
            det.update({"row": row, "next_lever": NEXT[nm], "next_lever_resolved": resolve_lever(row, arms_b2, own_failing, x9)})
            why = {1: "a control fails on an arm", 2: "the same family cell is separated worse in at least 2 of 3 pairs: " + ", ".join(cdet["replicated_cells"]), 3: "bar 2 fails on seeds %s" % tally["bar2_fail_seeds"],
                   4: "bars 1, 2 and 4 pass together on seeds %s (single base, PENDING until the RH_s1 / RH_s2 note reads)" % tally["carry_seeds"], 5: "s / c* > 1.5 on seeds %s" % tally["over_seeds"],
                   6: "s / c* < 0.5 on seeds %s" % tally["low_seeds"], 7: "no earlier row matches"}[row]
            return PREFIX + nm, why, det
    raise AssertionError("row 7 is always True")


# ---- bar 4 floor rule
def bar4_floor(slopes):
    """slopes = {control: A4 L2 k5 slope} for the three controls; the floor = max(0.26270, the largest |difference| among the three control pairs). None while any slope is unread."""
    xs = [slopes.get(c) for c in ("C0R0B_s0", "C0R0Bb_s0", "C0R0Bc_s0")]
    if any(not _num(x) for x in xs):
        return None
    pairs = [abs(xs[0] - xs[1]), abs(xs[0] - xs[2]), abs(xs[1] - xs[2])]
    return max([FLOOR_BAR4_CARD] + pairs)


def required_shift(c_star, s_control):
    """the A4 shift over the own-seed control that reaches s / c* = 0.5: 0.5 c* - s_control"""
    if c_star is None or s_control is None:
        return None
    return RATIO_BAND[0] * c_star - s_control


def c0r0b_bar2_state(a3_l2k15_lead_gap_ci):
    """beside: is the control's L2 k15 lead_gap WORSE-THAN-COPY? input: the interval [lo, hi] of copy minus imagined; worse = the whole interval below 0"""
    if not a3_l2k15_lead_gap_ci:
        return None
    return bool(a3_l2k15_lead_gap_ci[1] < 0)


# ---- enumeration of every abstract state
CELLS = ("A", "B")                          # two abstract cells are enough: the rule only compares sets
RATIO_CLASS = {"low": 0.25, "mid": 1.0, "high": 2.0, None: None}


def arm_states(three_valued=False):
    """every abstract arm state: (valid, complete, worse-subset, b2, b4, lower-bound-positive, ratio class). b1 = lower bound positive AND ratio in band (None while the ratio is unread and the bound is positive)."""
    import itertools
    valid = (True, False, None) if three_valued else (True, False)
    comp = (True, False)
    subs = [(), ("A",), ("B",), ("A", "B")]
    b24 = (True, False, None) if three_valued else (True, False)
    rc = ("low", "mid", "high", None) if three_valued else ("low", "mid", "high")
    out = []
    for v, c, s, b2, b4, lb, r in itertools.product(valid, comp, subs, b24, b24, (True, False), rc):
        out.append((v, c, s, b2, b4, lb, r))
    return out


def build_arm(state):
    v, c, s, b2, b4, lb, r = state
    ratio = RATIO_CLASS[r]
    if lb is False:
        b1 = False
    else:
        b1 = None if ratio is None else bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
    arm = {"bars": {"b1": b1, "b2": b2, "b4": b4, "b5": True}, "controls_ok": v, "ratio": ratio}
    return arm, {"complete": c, "worse": list(s)}


def name_of_states(states):
    """the card name of three abstract arm states (in the order of ARMS), no lever inputs"""
    arms, cells = {}, {}
    for a, s in zip(ARMS, states):
        arms[a], cells[a] = build_arm(s)
    return card_name(arms, cells)


def projection(state):
    """what the rule reads of one arm: (valid, complete, worse set, b2, carry value, over, low). Two arm states with the same projection are interchangeable (the tests check the claim on random full states)."""
    arm, cl = build_arm(state)
    b = arm["bars"]
    return (arm["controls_ok"], cl["complete"], tuple(cl["worse"]), b["b2"], and3(b["b1"], b["b2"], b["b4"]), ratio_hit(arm["ratio"], "over"), ratio_hit(arm["ratio"], "low"))


def reduced_states(three_valued=False):
    """one representative arm state per projection"""
    seen = {}
    for s in arm_states(three_valued):
        seen.setdefault(projection(s), s)
    return list(seen.values())


def enumerate_states():
    """every unordered triple of reduced two-valued arm states (the rule is symmetric in the seeds, asserted by the tests) -> {name: count}"""
    import itertools
    S = reduced_states(False)
    counts = {}
    for tri in itertools.combinations_with_replacement(range(len(S)), 3):
        nm = name_of_states([S[i] for i in tri])[0]
        counts[nm] = counts.get(nm, 0) + 1
    return counts


if __name__ == "__main__":
    import sys
    if "--enumerate" in sys.argv:
        c = enumerate_states()
        for n in NAMES:
            print("%-16s %d" % (n, c.get(n, 0)))
        print("other:", {k: v for k, v in c.items() if k not in NAMES})
