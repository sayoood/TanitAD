"""card_b2.py -- ADD185 AM2 (the card trains on box 2; ACTCONS-V2D names unchanged) decision rules, PURE (no file reads): the per-arm names and the card-level names of DRAFT_PREREG_V8F_PROOF_ADD185 section 5 (word for word), the replicated-cost rule,
and the beside tests. Written before any read exists; the assembler (assemble_b2.py) extracts the inputs and calls these functions. Every function is driven by synthetic inputs in test_card_a185.py.

Inputs per arm X in (V2DB_s0, V2DBb_s0) (box-2 runs, each against its OWN-seed BOX-2 control: C0R0B_s0 for seed 0, C0R0Bb_s0 for seed 100; a pod control is never a control here):
  bars  {"b1": True/False/None, "b2": ..., "b3": ..., "b4": ..., "b5": ...}   (None = undecided)      controls_ok True/False/None
  s, ratio, lb_pos   A4 L2 k5 lead-gap slope s, s / c*, and whether the slope's interval lower bound is > 0
  cost_cells         {cell: {"D": float, "separated_worse": bool}}  the family cells of the pair X - control (read_acfam_b2.py)
Floor pair cells {cell: {"D": float}} = C0R0Bb_s0 - C0R0B_s0 (beside every lever cell).
extra (card-level only)  {"shift_v2db_over_v2tb": A4 L2 k5 slope of V2DB_s0 minus that of V2TB_s0 (ADD184),  "par_last_v2db": last-sixth mean act_cons_par of V2DB_s0's train log,  "par_last_v2tb": the same for V2TB_s0 (ADD184)}

Card rows, first matching (section 5): INVALID, STILL-SHORT, CARRY, FAIL-COST-REPL, FAIL-COST-FLOOR, FAIL-LEVEL, LOW, OVER, UNREPLICATED, then the three rows added at freeze: OVER-LEVEL, LOW-LEVEL, UNRESOLVED, then AM3's INSIDE-FLOOR. A situation that no row covers reads UNCLASSIFIED."""
PREFIX = "ACTCONS-V2D-"
BASES = ("INVALID", "FAIL-COST", "FAIL-LEVEL", "FAIL-RESPONSE")
RATIO_BAND = (0.5, 1.5)
ARMS = ("V2DB_s0", "V2DBb_s0")
OWN_PROBE_U2D30_UPPER = -0.517          # ADD182 RESULT_A182.json own_u_probe_beside: U2D30_s0 -1.015 [-1.582, -0.517]
ORTH_FALL = 0.7
STILL_SHORT_SHIFT = 0.10                # card row STILL-SHORT: shift of V2DB_s0 over V2TB_s0 on A4 L2 k5 <= 0.10 (draft Q3: the coordinator may set it from the reader's noise floor before freeze)
V2T_PAR_LAST_CARD = 3.10                # the card's value of the POD V2T_s0's last-sixth act_cons_par (ADD184); checked beside against that banked log, and V2TB_s0 (box 2) is the STILL-SHORT comparator
V2T_PERP_LAST_CARD = 6.97               # the card's value of the POD V2T_s0's last-sixth act_cons_perp


def and3(*xs):
    """three-valued AND: False dominates, then None, else True"""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def arm_name(first_fail, pending, s_x, ratio):
    """per-arm name (card section 5): first failing of INVALID, FAIL-COST, FAIL-LEVEL, FAIL-RESPONSE; suffix -WRONG-SIGN when s < 0, -OVER when s / c* > 1.5 (never on INVALID)"""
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


def par_not_below(par_v2d, par_v2t):
    """STILL-SHORT's second clause: the last-sixth act_cons_par of V2DB_s0 is NOT below V2TB_s0's. True = not below (clause fires), False = below, None = unread"""
    if par_v2d is None or par_v2t is None:
        return None
    return bool(not (par_v2d < par_v2t))


def still_short(extra):
    """(fires: True/False/None, why). Fires when the A4 shift of V2DB_s0 over V2TB_s0 is <= 0.10, or the last-sixth act_cons_par is not below V2TB_s0's. None = an input needed is unread and the other clause does not fire."""
    extra = extra or {}
    sh = extra.get("shift_v2db_over_v2tb")
    nb = par_not_below(extra.get("par_last_v2db"), extra.get("par_last_v2tb"))
    if sh is not None and sh <= STILL_SHORT_SHIFT:
        return True, "the A4 L2 k5 slope of V2DB_s0 exceeds V2TB_s0's by %.4f <= %.2f" % (sh, STILL_SHORT_SHIFT)
    if nb is True:
        return True, "the last-sixth act_cons_par of V2DB_s0 (%.4g) is not below V2TB_s0's (%.4g)" % (extra["par_last_v2db"], extra["par_last_v2tb"])
    if sh is None or nb is None:
        return None, "shift of V2DB_s0 over V2TB_s0 %s; act_cons_par comparison %s" % ("unread" if sh is None else "read", "unread" if nb is None else "read")
    return False, "shift %.4f > %.2f and the last-sixth act_cons_par is below V2TB_s0's" % (sh, STILL_SHORT_SHIFT)


def seed100_baseline_first(a, b, shift_a, shift_b):
    """card section 5 (the seed-100 baseline rule): V2DBb_s0 fails bar 1 ONLY (bars 2-5 hold) with its shift over its own control >= V2DB_s0's. True = the result says so first; the card name does not change."""
    bb = b["bars"]
    only1 = bb.get("b1") is False and all(bb.get(k) is True for k in ("b2", "b3", "b4", "b5"))
    if shift_a is None or shift_b is None:
        return None if bb.get("b1") is False else False
    return bool(only1 and shift_b >= shift_a)


def required_shift(c_star, s_control):
    """the A4 shift over the own-seed control that reaches s / c* = 0.5: 0.5 c* - s_control (card: V2DB_s0 >= 1.051, V2DBb_s0 >= 1.307 with c* 0.168 / 0.169)"""
    if c_star is None or s_control is None:
        return None
    return RATIO_BAND[0] * c_star - s_control


def card_name(arms, cells, floor_cells, extra=None):
    """the card-level name, FIRST MATCHING row of the section 5 table. arms = {X: {"bars", "controls_ok", "s", "ratio", "lb_pos"}}, cells = {X: cost_cells}. Returns (name, why, detail).
    PENDING when an input needed by the rows above the first match is undecided; UNCLASSIFIED when no row matches."""
    T, B = ARMS
    a, b = arms[T], arms[B]
    ctl = [a.get("controls_ok"), b.get("controls_ok"), a["bars"].get("b5"), b["bars"].get("b5")]
    if any(c is False for c in ctl):
        return PREFIX + "INVALID", "a control of section 6 fails on an arm", {}
    if any(c is None for c in ctl):
        return "PENDING (controls undecided)", "", {}
    rep, sa, sb = replicated_costs(cells[T], cells[B])
    single_out = sorted(set(single_cost_outside_floor(sa, cells[T], floor_cells)) | set(single_cost_outside_floor(sb, cells[B], floor_cells)))
    ss, ss_why = still_short(extra)
    detail = {"replicated_costs": rep, "single_seed_costs_V2DB_only": sa, "single_seed_costs_V2DBb_only": sb, "single_costs_outside_floor": single_out, "still_short": ss, "still_short_reading": ss_why}
    if ss is True:
        return PREFIX + "STILL-SHORT", ss_why, detail
    if ss is None:
        return "PENDING (STILL-SHORT inputs undecided: %s)" % ss_why, "", detail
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
    if a["bars"].get("b1") is False and a.get("ratio") is not None and a["ratio"] < RATIO_BAND[0] and a["bars"].get("b2") is True:
        return PREFIX + "LOW", "bar 1 fails on V2DB_s0 with s / c* < 0.5 (any sign), shift over V2TB_s0 > 0.10, bar 2 kept", detail
    if a.get("ratio") is not None and a["ratio"] > RATIO_BAND[1] and a["bars"].get("b2") is True:
        return PREFIX + "OVER", "s / c* > 1.5 on V2DB_s0, bar 2 kept", detail
    if pass1245(a) is True and (b["bars"].get("b1") is False or b["bars"].get("b2") is False or b["bars"].get("b4") is False):
        return PREFIX + "UNREPLICATED", "V2DB_s0 passes bars 1, 2, 4, 5 and V2DBb_s0 fails bar 1, 2 or 4", detail
    if any(x["bars"].get(k) is None for x in (a, b) for k in ("b1", "b2", "b3", "b4")):
        return "PENDING (a bar is undecided)", "", detail
    r, b1, b2 = a.get("ratio"), a["bars"].get("b1"), a["bars"].get("b2")      # freeze-time rows (card status paragraph): read last, so no drafted row changes
    if r is not None and r > RATIO_BAND[1] and b2 is False:
        return PREFIX + "OVER-LEVEL", "s / c* > 1.5 on V2DB_s0 and bar 2 fails: the level is judged in band, so the dose comes down first", detail
    if r is not None and r < RATIO_BAND[0] and b2 is False:
        return PREFIX + "LOW-LEVEL", "s / c* < 0.5 on V2DB_s0 and bar 2 fails: the level is lost before the response reaches the band", detail
    if b1 is False and in_band(a) and a.get("lb_pos") is False and b2 is True:
        return PREFIX + "UNRESOLVED", "s / c* in [0.5, 1.5] on V2DB_s0 with a lower bound at or below 0: the response is not separated from zero", detail
    if b1 is True and b2 is True and a["bars"].get("b4") is False:                # ADD185 AM3: reachable only through the data-dependent box-2 floor
        return PREFIX + "INSIDE-FLOOR", "V2DB_s0 passes bars 1 and 2 and its shift over C0R0B_s0 is inside the box-2 floor: the response is not larger than the seed-to-seed spread", detail
    return PREFIX + "UNCLASSIFIED", "no row of the card's table matches: the coordinator reads the bars", detail


# ---- beside tests (decide no name)
def comovement(ratio_v2d, own_slope_v2d):
    """ADD184 section 5 co-movement test (carried beside by ADD185): A4 ratio in [0.5, 1.5] AND the own u-probe slope above U2D30_s0's upper bound -0.517 -> SUPPORTED; A4 in band with the own probe at or below -0.517 -> NOT SUPPORTED"""
    if ratio_v2d is None or own_slope_v2d is None:
        return "NOT READ"
    inb = RATIO_BAND[0] <= ratio_v2d <= RATIO_BAND[1]
    if inb and own_slope_v2d > OWN_PROBE_U2D30_UPPER:
        return "SUPPORTED"
    if inb:
        return "NOT SUPPORTED (low-dose state of U2D30: own u-probe at or below %.3f)" % OWN_PROBE_U2D30_UPPER
    return "A4 ratio outside [0.5, 1.5]: the co-movement test does not apply"


def sixths(series):
    """first-sixth and last-sixth mean of a train-log series (k = n // 6 rows each), in log order; read False under 6 rows"""
    n = len(series)
    if n < 6:
        return {"read": False, "reason": f"{n} log rows"}
    k = n // 6
    first = sum(series[:k]) / k
    last = sum(series[-k:]) / k
    return {"read": True, "k": k, "n": n, "first_sixth": first, "last_sixth": last, "ratio": (last / first if first else None)}


def orth_fall(perp_by_step):
    """the orthogonal part (act_cons_perp of the train log) falls to <= 0.7 x its first-sixth mean by the last sixth"""
    s = sixths(perp_by_step)
    if not s["read"]:
        return s
    return dict(s, met=bool(s["first_sixth"] > 0 and s["last_sixth"] <= ORTH_FALL * s["first_sixth"]))


def mechanism_split(par_v2d, perp_v2d, par_v2t, perp_v2t):
    """card section 2 train-log split, paired on the seed-0 batches: V2DB_s0's last-sixth act_cons_par BELOW V2TB_s0's (3.10 in the card) and last-sixth act_cons_perp BELOW V2TB_s0's (6.97); beside, decides no name
    (the first clause is also STILL-SHORT's second clause). Returns {"par_below": bool/None, "perp_below": bool/None}."""
    pb = None if par_v2d is None or par_v2t is None else bool(par_v2d < par_v2t)
    qb = None if perp_v2d is None or perp_v2t is None else bool(perp_v2d < perp_v2t)
    return {"par_last_sixth_below_V2TB_s0": pb, "perp_last_sixth_below_V2TB_s0": qb}


def c0r0b_bar2_state(a3_l2k15_lead_gap_ci):
    """is C0R0Bb_s0's L2 k15 lead_gap WORSE-THAN-COPY? input: the interval [lo, hi] of copy minus imagined; worse = the whole interval below 0"""
    if not a3_l2k15_lead_gap_ci:
        return None
    return bool(a3_l2k15_lead_gap_ci[1] < 0)


# ---- ADD185 AM2 (box-2 arms): the floor rule of bar 4 and the machine check (section 3 of the frozen amendment)
FLOOR_BAR4_CARD = 0.257                 # the parent's constant (card section 1 / 5); the box-2 floor is max(this, |A4 L2 k5 difference of the box-2 floor pair|), so it can only get harder
MACHINE_PAIRS = ("C0R0B_s0-C0R0_s0", "C0R0Bb_s0-C0R0b_s0", "V2TB_s0-V2T_s0")          # box-2 minus pod, A4 L2 k5, A3, four families (beside, decides no name)
CONTROL_PAIRS = MACHINE_PAIRS[:2]       # "a control pair" of the amendment: the two pairs whose arms are controls; the V2TB-V2T pair is reported beside with its own flag
DO_NOT_POOL = ("pod and box-2 arms are not to be pooled or compared, and ADD182's and ADD184's pod numbers stand only against their own pod controls")


def bar4_floor(s_floor_hi, s_floor_lo):
    """AM2 section 3, bar 4 floor: the larger of the parent's 0.257 and the box-2 floor pair's absolute A4 L2 k5 difference (C0R0Bb_s0 minus C0R0B_s0). None while either slope is unread."""
    if s_floor_hi is None or s_floor_lo is None:
        return None
    return max(FLOOR_BAR4_CARD, abs(s_floor_hi - s_floor_lo))


def machine_check(d_by_pair, floor_abs):
    """AM2 section 3 machine check (beside; decides no name). d_by_pair = {pair: A4 L2 k5 slope of the box-2 arm minus the pod arm or None} for MACHINE_PAIRS; floor_abs = |A4 L2 k5 difference of the box-2 floor pair|
    (C0R0Bb_s0 minus C0R0B_s0). If a CONTROL pair differs by MORE than the floor pair does (strictly), the result says first that pod and box-2 arms are not to be pooled or compared.
    Returns {"do_not_pool": True/False/None, "statement": str, "pairs": {...}, "floor_abs": ..., "v2t_pair_exceeds_floor_beside": ...}. None = a control pair is unread and no read control pair exceeds."""
    pairs = {}
    for p in MACHINE_PAIRS:
        d = (d_by_pair or {}).get(p)
        pairs[p] = {"d_A4_L2_k5": d, "abs_d": None if d is None else abs(d), "exceeds_floor": (None if d is None or floor_abs is None else bool(abs(d) > floor_abs))}
    ctl = [pairs[p]["exceeds_floor"] for p in CONTROL_PAIRS]
    if any(x is True for x in ctl):
        fires = True
    elif any(x is None for x in ctl):
        fires = None
    else:
        fires = False
    v2t = pairs[MACHINE_PAIRS[2]]["exceeds_floor"]
    if fires is True:
        over = [p for p in CONTROL_PAIRS if pairs[p]["exceeds_floor"]]
        st = ("MACHINE CHECK (ADD185 AM2 section 3): a control pair differs on A4 L2 k5 by more than the box-2 floor pair does (%s against |D| %.4f): %s." %
              ("; ".join("%s |d| %.4f" % (p, pairs[p]["abs_d"]) for p in over), floor_abs, DO_NOT_POOL))
    elif fires is None:
        st = "MACHINE CHECK (ADD185 AM2 section 3): NOT DECIDED, an input is unread (control pairs %s; floor pair |D| %s); no read control pair exceeds the floor pair." % (ctl, floor_abs)
    else:
        st = "MACHINE CHECK (ADD185 AM2 section 3): neither control pair differs on A4 L2 k5 by more than the box-2 floor pair (|D| %.4f); the condition of the do-not-pool sentence is not met." % floor_abs
    return {"do_not_pool": fires, "statement": st, "pairs": pairs, "floor_abs": floor_abs, "v2t_pair_exceeds_floor_beside": v2t,
            "note": "beside; decides no name. The V2TB_s0 - V2T_s0 pair is not a control pair: it is reported with its own flag and does not enter the condition"}
