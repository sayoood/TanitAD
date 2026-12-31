"""card_a184.py -- ADD184 (ACTCONS-V2) decision rules, PURE (no file reads): the per-arm names and the card-level names of PREREG_V8F_PROOF_ADD184 section 5, the replicated-cost rule, and the beside tests.
Written before any read exists; the assembler (assemble_a184.py, NOT built: see HANDOFF_A184.md) extracts the inputs and calls these functions. Every function is driven by synthetic inputs in test_card_a184.py.

Inputs per arm X in (V2T_s0, V2Tb_s0) (each against its OWN-seed control: C0R0_s0 for seed 0, C0R0b_s0 for seed 100):
  bars  {"b1": True/False/None, "b2": ..., "b3": ..., "b4": ..., "b5": ...}   (None = undecided)      controls_ok True/False/None
  s, ratio, lb_pos   A4 L2 k5 lead-gap slope s, s / c*, and whether the slope's interval lower bound is > 0
  cost_cells         {cell: {"D": float, "separated_worse": bool}}  the family cells of the pair X - control (read_acfam_a184.py)
Floor pair cells {cell: {"D": float}} = C0R0b_s0 - C0R0_s0 (beside every lever cell)."""
PREFIX = "ACTCONS-V2-"
BASES = ("INVALID", "FAIL-COST", "FAIL-LEVEL", "FAIL-RESPONSE")
RATIO_BAND = (0.5, 1.5)
ARMS = ("V2T_s0", "V2Tb_s0")
OWN_PROBE_U2D30_UPPER = -0.517          # ADD182 RESULT_A182.json own_u_probe_beside: U2D30_s0 -1.015 [-1.582, -0.517]
ORTH_FALL = 0.7


def and3(*xs):
    """three-valued AND: False dominates, then None, else True"""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def arm_name(first_fail, pending, s_x, ratio):
    """per-arm name (bars 1-5 exactly as ADD181 section 5): first failing of INVALID, FAIL-COST, FAIL-LEVEL, FAIL-RESPONSE; suffix -WRONG-SIGN when s < 0, -OVER when s / c* > 1.5 (never on INVALID)"""
    if first_fail is None and not pending:
        return PREFIX + "PASS"
    if pending:
        return None
    suf = ""
    if first_fail != "INVALID":
        if s_x is not None and s_x < 0:
            suf += "-WRONG-SIGN"
        if ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]:
            suf += "-OVER"
    return PREFIX + first_fail + suf


def decide_arm(bars, controls_ok, s_x, ratio):
    """(name, first_fail, pending) from the bar results; the order INVALID (controls and bar 5), FAIL-COST (bar 3), FAIL-LEVEL (bar 2), FAIL-RESPONSE (bars 1 and 4)"""
    chk = [("INVALID", and3(controls_ok, bars.get("b5"))), ("FAIL-COST", bars.get("b3")), ("FAIL-LEVEL", bars.get("b2")), ("FAIL-RESPONSE", and3(bars.get("b1"), bars.get("b4")))]
    first_fail, pending = None, []
    for nm, v in chk:
        if v is False:
            first_fail = nm
            break
        if v is None:
            pending.append(nm)
    if pending:
        name = "PENDING (undecided checks: %s)" % ", ".join(pending)
        if first_fail is not None:
            name += "; first failing so far: %s" % arm_name(first_fail, [], s_x, ratio)
        return name, first_fail, pending
    return arm_name(first_fail, [], s_x, ratio), first_fail, pending


def replicated_costs(cells_a, cells_b):
    """cells separated worse in BOTH pairs (card section 5: a replicated cost); single-seed costs are the cells separated worse in exactly one pair. Returns (replicated, single_a, single_b) as sorted lists."""
    wa = {k for k, c in (cells_a or {}).items() if c.get("separated_worse")}
    wb = {k for k, c in (cells_b or {}).items() if c.get("separated_worse")}
    return sorted(wa & wb), sorted(wa - wb), sorted(wb - wa)


def single_cost_outside_floor(single, cells, floor_cells):
    """the single-seed costs whose |D| is NOT inside the floor pair's |D| on that cell. A cell the floor pair did not read counts as OUTSIDE (the draft does not fix this: conservative)."""
    out = []
    for k in single:
        f = (floor_cells or {}).get(k)
        d = (cells or {}).get(k, {}).get("D")
        if f is None or f.get("D") is None or d is None or not abs(d) <= abs(f["D"]):
            out.append(k)
    return out


def card_name(arms, cells, floor_cells):
    """the card-level name, FIRST MATCHING row of the section 5 table. arms = {X: {"bars", "controls_ok", "s", "ratio", "lb_pos"}}, cells = {X: cost_cells}. Returns (name, why, detail).
    PENDING when an input needed by the rows above the first match is undecided; UNCLASSIFIED when no row matches (the draft's table has no row for e.g. a slope whose lower bound is <= 0 with s >= 0)."""
    T, B = ARMS
    a, b = arms[T], arms[B]
    ctl = [a.get("controls_ok"), b.get("controls_ok"), a["bars"].get("b5"), b["bars"].get("b5")]
    if any(c is False for c in ctl):
        return PREFIX + "INVALID", "a control of section 6 fails on an arm", {}
    if any(c is None for c in ctl):
        return "PENDING (controls undecided)", "", {}
    rep, sa, sb = replicated_costs(cells[T], cells[B])
    single_out = sorted(set(single_cost_outside_floor(sa, cells[T], floor_cells)) | set(single_cost_outside_floor(sb, cells[B], floor_cells)))
    detail = {"replicated_costs": rep, "single_seed_costs_V2T_only": sa, "single_seed_costs_V2Tb_only": sb, "single_costs_outside_floor": single_out}
    pass1245 = lambda x: and3(x["bars"].get("b1"), x["bars"].get("b2"), x["bars"].get("b4"), x["bars"].get("b5"))      # noqa: E731
    if and3(pass1245(a), pass1245(b)) is True and not rep and not single_out:
        return PREFIX + "CARRY", "both arms pass bars 1, 2, 4, 5; no replicated cost; every single-seed cost inside the floor pair's |D|", detail
    if rep:
        return PREFIX + "FAIL-COST-REPL", "a family cell is separated worse in both pairs: " + ", ".join(rep), detail
    if single_out:
        return PREFIX + "FAIL-COST-FLOOR", "no replicated cost, a single-seed cost outside the floor pair's |D|: " + ", ".join(single_out), detail
    in_band = lambda x: x.get("ratio") is not None and RATIO_BAND[0] <= x["ratio"] <= RATIO_BAND[1]            # noqa: E731
    for x in (a, b):
        if x["bars"].get("b2") is False and in_band(x):
            return PREFIX + "FAIL-LEVEL", "bar 2 fails with s / c* in [0.5, 1.5] on " + (T if x is a else B), detail
    if a["bars"].get("b1") is False and a.get("lb_pos") is True and a.get("ratio") is not None and a["ratio"] < RATIO_BAND[0] and a["bars"].get("b2") is True:
        return PREFIX + "FAIL-RESPONSE-LOW", "bar 1 fails on V2T_s0 with a positive lower bound and s / c* < 0.5, bar 2 kept", detail
    if a.get("ratio") is not None and a["ratio"] > RATIO_BAND[1] and a["bars"].get("b2") is True:
        return PREFIX + "OVER", "s / c* > 1.5 on V2T_s0, bar 2 kept", detail
    if pass1245(a) is True and (b["bars"].get("b1") is False or b["bars"].get("b2") is False or b["bars"].get("b4") is False):
        return PREFIX + "UNREPLICATED", "V2T_s0 passes bars 1, 2, 4, 5 and V2Tb_s0 fails bar 1, 2 or 4", detail
    if a.get("s") is not None and a["s"] < 0:
        return PREFIX + "WRONG-SIGN", "s < 0 on V2T_s0", detail
    if any(x["bars"].get(k) is None for x in (a, b) for k in ("b1", "b2", "b3", "b4")):
        return "PENDING (a bar is undecided)", "", detail
    low = [x for x in (a, b) if x["bars"].get("b1") is False and x.get("lb_pos") is False]          # coordinator decision: a slope whose lower bound is <= 0 fails bar 1, never UNCLASSIFIED
    if low:
        sfx = "-WRONG-SIGN" if any(x.get("s") is not None and x["s"] < 0 for x in low) else ""
        return PREFIX + "FAIL-RESPONSE" + sfx, "bar 1 fails: the slope's lower bound is <= 0 on " + ", ".join(T if x is a else B for x in low), detail
    return PREFIX + "UNCLASSIFIED", "no row of the card's table matches: the coordinator reads the bars", detail


# ---- beside tests (decide no name)
def comovement(ratio_v2t, own_slope_v2t):
    """section 5: A4 ratio in [0.5, 1.5] AND the own u-probe slope above U2D30_s0's upper bound -0.517 -> hypothesis supported; A4 in band with the own probe at or below -0.517 -> the vector arm reproduced U2D30's low-dose state, hypothesis NOT supported"""
    if ratio_v2t is None or own_slope_v2t is None:
        return "NOT READ"
    inb = RATIO_BAND[0] <= ratio_v2t <= RATIO_BAND[1]
    if inb and own_slope_v2t > OWN_PROBE_U2D30_UPPER:
        return "SUPPORTED"
    if inb:
        return "NOT SUPPORTED (low-dose state of U2D30: own u-probe at or below %.3f)" % OWN_PROBE_U2D30_UPPER
    return "A4 ratio outside [0.5, 1.5]: the co-movement test does not apply"


def orth_fall(perp_by_step):
    """section 5 beside: the orthogonal part (act_cons_perp of the train log) falls to <= 0.7 x its first-sixth mean by the last sixth. perp_by_step: list of values in log order."""
    n = len(perp_by_step)
    if n < 6:
        return {"read": False, "reason": f"{n} log rows"}
    k = n // 6
    first = sum(perp_by_step[:k]) / k
    last = sum(perp_by_step[-k:]) / k
    return {"read": True, "first_sixth": first, "last_sixth": last, "ratio": (last / first if first else None), "met": bool(first > 0 and last <= ORTH_FALL * first)}


def c0r0b_bar2_state(a3_l2k15_lead_gap_ci):
    """is C0R0b_s0's L2 k15 lead_gap WORSE-THAN-COPY (card section 8 last bullet)? input: the interval [lo, hi] of copy minus imagined; worse = the whole interval below 0"""
    if not a3_l2k15_lead_gap_ci:
        return None
    return bool(a3_l2k15_lead_gap_ci[1] < 0)
