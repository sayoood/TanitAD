"""card_a188.py -- ADD188 decision rules, PURE (no file reads): the five names of PREREG_V8F_PROOF_ADD188 section 4 (FIRST MATCHING), three-valued, the committed next lever of each row, and an enumeration of every abstract state
(used by the tests; callable as `python card_a188.py --enumerate`). The frozen card wins over any code that disagrees.

Arms: C0R1Bb_s0 (fine-tune seed 100, own-seed control C0R0Bb_s0, ADD185) and C0R1Bc_s0 (seed 200, control C0R0Bc_s0, ADD187's chain); the ONE lever is --wm-rollout-k 10 7 3.
Inputs: controls_ok {pair: True / False / None} (build, trainer record, argv audit, reader reproduction and reader controls of the pair); bar5 True / False / None (the deliberate regression reads separated below 0);
bars {"b1", "b2", "b3"} True / False / None (computed over BOTH pairs by perclip_a188.bars); d6 {pair: D6 or None}; cells {pair: {"complete": bool, "worse": [cell, ...]}} (bar 4: complete = all four families of the pair were read).
Every condition is THREE-VALUED. A row decides the name only when every earlier row is False and it is True; an undecided earlier row gives PENDING.
R1-INVALID is True as soon as any control or bar 5 is False, whatever else is undecided."""
PREFIX = "R1-"
PAIRS = ("C0R1Bb_s0", "C0R1Bc_s0")
CONTROL_OF = {"C0R1Bb_s0": "C0R0Bb_s0", "C0R1Bc_s0": "C0R0Bc_s0"}
FINETUNE_SEED = {"C0R1Bb_s0": 100, "C0R1Bc_s0": 200}
ROLLOUT_K = (10, 7, 3)
ROWS = [(1, "INVALID", "fix the reader or the build first"),
        (2, "COST", "the half dose --wm-rollout-k 5 3 2 on the same two seeds, own card"),
        (3, "CARRY", "R1 enters the world-model recipe of the scaled-run candidate; then the lead: a distance reader that is not confounded with speed, and the lead-distance encoder's integration"),
        (4, "SPLIT", "a third unseen pair (seed 300, arm and control), own note"),
        (5, "NO-GAIN", "R1 stays out; go straight to the lead line of row 3")]
NEXT = {n: t for _, n, t in ROWS}
NAMES = tuple(PREFIX + n for _, n, _ in ROWS)


def and3(*xs):
    """three-valued AND: False dominates, then None, else True"""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def invalid_state(controls_ok, bar5):
    """True when any control or bar 5 is False; None while one is undecided and none is False; else False"""
    vals = [(controls_ok or {}).get(p) for p in PAIRS] + [bar5]
    if any(v is False for v in vals):
        return True
    return None if any(v is None for v in vals) else False


def cost_state(cells):
    """a replicated cost = the SAME cell separated worse on both pairs. A pair that is not complete may hide further worse cells: it counts as undecided for every cell, listed or not."""
    worse = {p: set((cells.get(p) or {}).get("worse") or []) for p in PAIRS}
    incomplete = [p for p in PAIRS if not (cells.get(p) or {}).get("complete")]
    universe = sorted(set().union(*worse.values()))
    rep, und = [], []
    for k in universe:
        vals = [True if k in worse[p] else (None if p in incomplete else False) for p in PAIRS]
        if all(v is True for v in vals):
            rep.append(k)
        elif any(v is False for v in vals):
            continue
        else:
            und.append(k)
    unseen = len(incomplete) == len(PAIRS)          # a cell nobody lists could still be worse in both incomplete pairs
    state = True if rep else (None if (und or unseen) else False)
    return state, rep, und, {"incomplete_pairs": incomplete, "unlisted_cell_possible": bool(unseen)}


def single_costs(cells):
    """beside: cells separated worse on exactly one pair, per pair"""
    worse = {p: set((cells.get(p) or {}).get("worse") or []) for p in PAIRS}
    return {p: sorted(k for k in worse[p] if sum(1 for q in PAIRS if k in worse[q]) == 1) for p in PAIRS}


def split_state(d6):
    """D6 has opposite signs on the two pairs: True; None while a value is unread; else False (equal signs or a zero)"""
    v = [(d6 or {}).get(p) for p in PAIRS]
    if any(not _num(x) for x in v):
        return None
    return bool((v[0] > 0 and v[1] < 0) or (v[0] < 0 and v[1] > 0))


def rows_state(inp):
    bars = inp.get("bars") or {}
    r2, rep, und, cdet = cost_state(inp.get("cells") or {})
    return {1: invalid_state(inp.get("controls_ok"), inp.get("bar5")), 2: r2, 3: and3(bars.get("b1"), bars.get("b2"), bars.get("b3")), 4: split_state(inp.get("d6")), 5: True}, {"replicated_cells": rep, "undecided_cells": und, "cost": cdet}


def card_name(inp):
    """returns (name, why, detail); PENDING (undecided) when a row that could still match is undecided"""
    st, cdet = rows_state(inp)
    det = {"rows_state": {str(k): v for k, v in st.items()}, "cost": cdet, "single_pair_costs": single_costs(inp.get("cells") or {})}
    for row, nm, _ in ROWS:
        v = st[row]
        if v is None:
            det.update({"row": None, "undecided_row": row})
            return "PENDING (row %d %s undecided)" % (row, nm), "an input of row %d is not read yet and could still make it match" % row, det
        if v is True:
            det.update({"row": row, "next_lever": NEXT[nm]})
            why = {1: "a control or bar 5 fails", 2: "the same family cell is separated worse on both pairs: " + ", ".join(cdet["replicated_cells"]), 3: "bars 1, 2 and 3 pass",
                   4: "D6 has opposite signs on the two pairs", 5: "no earlier row matches"}[row]
            return PREFIX + nm, why, det
    raise AssertionError("row 5 is always True")


# ---- enumeration of every abstract state
CELLS = ("A", "B")


def pair_states(three_valued=False):
    """(controls_ok, complete, worse subset, d6 sign) of one pair"""
    import itertools
    ok = (True, False, None) if three_valued else (True, False)
    subs = [(), ("A",), ("B",), ("A", "B")]
    return list(itertools.product(ok, (True, False), subs, ("pos", "neg", "zero") if not three_valued else ("pos", "neg", "zero", None)))


def global_states(three_valued=False):
    import itertools
    t = (True, False, None) if three_valued else (True, False)
    return list(itertools.product(t, t, t, t))          # bar5, b1, b2, b3


def build(ps, gs):
    """the card input of two pair states and one global state; b1 True needs D6 > 0 on both pairs (a state that breaks this is not a state the reader can produce: build returns None)"""
    bar5, b1, b2, b3 = gs
    sg = {"pos": 1.0, "neg": -1.0, "zero": 0.0, None: None}
    if b1 is True and not all(s[3] == "pos" for s in ps):
        return None
    return {"controls_ok": {p: s[0] for p, s in zip(PAIRS, ps)}, "bar5": bar5, "bars": {"b1": b1, "b2": b2, "b3": b3},
            "d6": {p: sg[s[3]] for p, s in zip(PAIRS, ps)}, "cells": {p: {"complete": s[1], "worse": list(s[2])} for p, s in zip(PAIRS, ps)}}


def enumerate_states():
    """every two-valued state the reader can produce -> {name: count}"""
    import itertools
    counts, n = {}, 0
    for ps in itertools.product(pair_states(False), repeat=2):
        for gs in global_states(False):
            inp = build(ps, gs)
            if inp is None:
                continue
            nm = card_name(inp)[0]
            counts[nm] = counts.get(nm, 0) + 1; n += 1
    counts["_states"] = n
    return counts


if __name__ == "__main__":
    import sys
    if "--enumerate" in sys.argv:
        c = enumerate_states()
        for n in NAMES:
            print("%-14s %d" % (n, c.get(n, 0)))
        print("states:", c["_states"], "other:", {k: v for k, v in c.items() if k not in NAMES and k != "_states"})
