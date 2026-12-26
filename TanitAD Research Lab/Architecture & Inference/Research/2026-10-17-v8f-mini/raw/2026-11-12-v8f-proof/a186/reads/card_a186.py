"""card_a186.py -- ADD186 decision rules, PURE (no file reads): the per-dose names of ADD185's table (with AM3's INSIDE-FLOOR and the rows OVER-LEVEL, LOW-LEVEL, UNRESOLVED) with STILL-SHORT removed, and the nine card-level names of
PREREG_V8F_PROOF_ADD186 section 5 (first matching). Derived from card_b2.py (ADD185 AM2/AM3, the installed copy); the frozen card wins over any code that disagrees.

Doses: E = x9 (W 4.34961e-05; arms V2E_s0 seed 0, V2Eb_s0 seed 100), F = x3 sqrt(3) (W 2.51125e-05; arms V2F_s0, V2Fb_s0). F is the LOWER dose. Each arm is read against its OWN-seed ADD185 control (C0R0B_s0 seed 0, C0R0Bb_s0 seed 100).
Per-dose inputs, as in the parent: per arm {"bars": {"b1".."b5": True/False/None}, "controls_ok", "s", "ratio" (s / c*), "lb_pos"}, per-arm family cells {cell: {"D", "separated_worse"}} and the floor pair's cells.
Per-dose name = the parent's table, first matching: INVALID, CARRY, FAIL-COST-REPL, FAIL-COST-FLOOR, FAIL-LEVEL, LOW, OVER, UNREPLICATED, OVER-LEVEL, LOW-LEVEL, UNRESOLVED, INSIDE-FLOOR, else UNCLASSIFIED. STILL-SHORT is not used (the card: this card's LOW row takes its lever).
Dose reading of 'bar 2 at a dose': bar 2 FAILS at a dose when it fails on EITHER of the dose's two arms; 'bar 2 kept' on the seed-0 arm is what the parent's LOW / OVER rows read, unchanged. 'Response reached' = s / c* >= 0.5 on the dose's seed-0 arm.
Card-level names (section 5): nine rows, first matching; ROWS carries each row's committed next lever. A state that no row covers reads ACTCONS-V2EF-UNCLASSIFIED (row 9); the enumeration test lists every such state."""
PREFIX = "ACTCONS-V2EF-"
DOSE_PREFIX = {"E": "ACTCONS-V2E-", "F": "ACTCONS-V2F-"}
DOSES = ("F", "E")                       # lower dose first (the card's tie rule)
ARMS = {"E": ("V2E_s0", "V2Eb_s0"), "F": ("V2F_s0", "V2Fb_s0")}
FACTOR_TEXT = {"E": "x9", "F": "x3 sqrt(3)"}
BASES = ("INVALID", "FAIL-COST", "FAIL-LEVEL", "FAIL-RESPONSE")
RATIO_BAND = (0.5, 1.5)
FLOOR_BAR4_CARD = 0.257
FLOOR_PAIR_REPRODUCE = 0.26269572813650954          # ADD185's C0R0Bb_s0 - C0R0B_s0 on A4 L2 k5 (card section 4): the bar 4 floor of this card
V2DB_SLOPE_REPRODUCE = 0.04937208485189093          # ADD185's V2DB_s0 A4 L2 k5 slope (card section 1): a reader control, 1e-9
ORTH_FALL = 0.7

ROWS = [(1, "INVALID", "fix the reader or the build first"),
        (2, "CARRY", "RH_s1 / RH_s2 replication at that dose (beta and rho per base), own note"),
        (3, "THIRD-SEED", "seed 200 of that arm and of the control on box 2, own note"),
        (4, "COST-REPL", "reach set without act_embed at the lowest such dose, plus its seed-100 twin, own card"),
        (5, "BRACKETED", "dose at the geometric mean, 3.30499e-05, plus its twin, own note"),
        (6, "OVER", "dose at the geometric mean of x3 and x3 sqrt(3), 1.90814e-05, plus its twin, own note"),
        (7, "LEVEL", "failing cell speed: two-regressor target. lead_gap only: the vector target on the R1 rollout recipe (--wm-rollout-k 10 7 3) at the lowest dose whose response is reached, else at x9. Own card"),
        (8, "LOW", "the dose is spent: the split target of ADD185's STILL-SHORT row, own card"),
        (9, "UNCLASSIFIED", "the coordinator reads the bars")]
NEXT = {n: t for _, n, t in ROWS}
THIRD_SEED_SUFFIXES = ("UNREPLICATED", "UNRESOLVED", "INSIDE-FLOOR", "FAIL-COST-FLOOR")


def and3(*xs):
    """three-valued AND: False dominates, then None, else True"""
    if any(x is False for x in xs):
        return False
    return None if any(x is None for x in xs) else True


def arm_name(first_fail, pending, s_x, ratio, prefix):
    """per-arm name: first failing of INVALID, FAIL-COST, FAIL-LEVEL, FAIL-RESPONSE; suffix -WRONG-SIGN when s < 0, -OVER when s / c* > 1.5 (never on INVALID)"""
    if first_fail is None and not pending:
        return prefix + "PASS"
    if pending:
        return None
    suf = ""
    if first_fail != "INVALID":
        if s_x is not None and s_x < 0:
            suf += "-WRONG-SIGN"
        if ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]:
            suf += "-OVER"
    return prefix + first_fail + suf


def decide_arm(bars, controls_ok, s_x, ratio, prefix="ACTCONS-V2D-"):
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
            name += "; first failing so far: %s" % arm_name(first_fail, [], s_x, ratio, prefix)
        return name, first_fail, pending
    return arm_name(first_fail, [], s_x, ratio, prefix), first_fail, pending


def replicated_costs(cells_a, cells_b):
    """cells separated worse in BOTH pairs (a replicated cost); single-seed costs are the cells separated worse in exactly one pair. Returns (replicated, single_a, single_b) as sorted lists."""
    wa = {k for k, c in (cells_a or {}).items() if c.get("separated_worse")}
    wb = {k for k, c in (cells_b or {}).items() if c.get("separated_worse")}
    return sorted(wa & wb), sorted(wa - wb), sorted(wb - wa)


def single_cost_outside_floor(single, cells, floor_cells):
    """the single-seed costs whose |D| is NOT inside the floor pair's |D| on that cell. A cell the floor pair did not read counts as OUTSIDE (conservative)."""
    out = []
    for k in single:
        f = (floor_cells or {}).get(k)
        d = (cells or {}).get(k, {}).get("D")
        if f is None or f.get("D") is None or d is None or not abs(d) <= abs(f["D"]):
            out.append(k)
    return out


def required_shift(c_star, s_control):
    """the A4 shift over the own-seed control that reaches s / c* = 0.5: 0.5 c* - s_control"""
    if c_star is None or s_control is None:
        return None
    return RATIO_BAND[0] * c_star - s_control


def dose_name(dose, arms, cells, floor_cells):
    """The dose's name: ADD185's table applied to the dose's two arms, STILL-SHORT not used. arms / cells keyed by the arm names of ARMS[dose] (T = seed 0, B = seed 100).
    Returns {"dose", "suffix" (None while undecided), "name", "pending", "invalid", "why", "detail", "ratio_seed0", "b2_seed0", "b2_both_kept", "replicated"}."""
    T, B = ARMS[dose]
    a, b = arms[T], arms[B]
    pre = DOSE_PREFIX[dose]
    base = {"dose": dose, "ratio_seed0": a.get("ratio"), "b2_seed0": a["bars"].get("b2"), "b2_both": [a["bars"].get("b2"), b["bars"].get("b2")], "replicated": False, "pending": False, "invalid": False, "detail": {}}

    def out(suffix, why="", detail=None, pending=False):
        d = dict(base, suffix=suffix, why=why, detail=detail or {}, pending=pending, invalid=(suffix == "INVALID"))
        d["name"] = (pre + suffix) if suffix else "PENDING (%s)" % why
        d["replicated"] = bool((detail or {}).get("replicated_costs"))
        return d
    ctl = [a.get("controls_ok"), b.get("controls_ok"), a["bars"].get("b5"), b["bars"].get("b5")]
    if any(c is False for c in ctl):
        return out("INVALID", "a control fails on an arm")
    if any(c is None for c in ctl):
        return out(None, "controls undecided", pending=True)
    rep, sa, sb = replicated_costs(cells[T], cells[B])
    single_out = sorted(set(single_cost_outside_floor(sa, cells[T], floor_cells)) | set(single_cost_outside_floor(sb, cells[B], floor_cells)))
    detail = {"replicated_costs": rep, "single_seed_costs_%s_only" % T: sa, "single_seed_costs_%s_only" % B: sb, "single_costs_outside_floor": single_out}
    pass1245 = lambda x: and3(x["bars"].get("b1"), x["bars"].get("b2"), x["bars"].get("b4"), x["bars"].get("b5"))      # noqa: E731
    if and3(pass1245(a), pass1245(b)) is True and not rep and not single_out:
        return out("CARRY", "both arms pass bars 1, 2, 4, 5; no replicated cost; every single-seed cost inside the floor pair's |D|", detail)
    if rep:
        return out("FAIL-COST-REPL", "a family cell is separated worse in both pairs: " + ", ".join(rep), detail)
    if single_out:
        return out("FAIL-COST-FLOOR", "no replicated cost, a single-seed cost outside the floor pair's |D|: " + ", ".join(single_out), detail)
    in_band = lambda x: x.get("ratio") is not None and RATIO_BAND[0] <= x["ratio"] <= RATIO_BAND[1]            # noqa: E731
    for x in (a, b):
        if x["bars"].get("b2") is False and in_band(x):
            return out("FAIL-LEVEL", "bar 2 fails with s / c* in [0.5, 1.5] on " + (T if x is a else B), detail)
    if a["bars"].get("b1") is False and a.get("ratio") is not None and a["ratio"] < RATIO_BAND[0] and a["bars"].get("b2") is True:
        return out("LOW", "bar 1 fails on %s with s / c* < 0.5 (any sign), bar 2 kept" % T, detail)
    if a.get("ratio") is not None and a["ratio"] > RATIO_BAND[1] and a["bars"].get("b2") is True:
        return out("OVER", "s / c* > 1.5 on %s, bar 2 kept" % T, detail)
    if pass1245(a) is True and (b["bars"].get("b1") is False or b["bars"].get("b2") is False or b["bars"].get("b4") is False):
        return out("UNREPLICATED", "%s passes bars 1, 2, 4, 5 and %s fails bar 1, 2 or 4" % (T, B), detail)
    if any(x["bars"].get(k) is None for x in (a, b) for k in ("b1", "b2", "b3", "b4")):
        return out(None, "a bar is undecided", detail, pending=True)
    r, b1, b2 = a.get("ratio"), a["bars"].get("b1"), a["bars"].get("b2")
    if r is not None and r > RATIO_BAND[1] and b2 is False:
        return out("OVER-LEVEL", "s / c* > 1.5 on %s and bar 2 fails: the dose comes down first" % T, detail)
    if r is not None and r < RATIO_BAND[0] and b2 is False:
        return out("LOW-LEVEL", "s / c* < 0.5 on %s and bar 2 fails: the level is lost before the response reaches the band" % T, detail)
    if b1 is False and in_band(a) and a.get("lb_pos") is False and b2 is True:
        return out("UNRESOLVED", "s / c* in [0.5, 1.5] on %s with a lower bound at or below 0: the response is not separated from zero" % T, detail)
    if b1 is True and b2 is True and a["bars"].get("b4") is False:
        return out("INSIDE-FLOOR", "%s passes bars 1 and 2 and its shift over its control is inside the floor" % T, detail)
    return out("UNCLASSIFIED", "no row of the per-dose table matches: the coordinator reads the bars", detail)


def _bar2_fails(d):
    return d["b2_both"][0] is False or d["b2_both"][1] is False


def card_name(doses):
    """The card-level name, FIRST MATCHING row of section 5. doses = {"E": dose_name(...), "F": dose_name(...)}. Returns (name, why, detail) with detail {"row": n, "candidate_dose": ..., "next_lever": ...}.
    Rows: 1 INVALID (any control fails on any arm); 2 CARRY (a dose reads CARRY; both: the lower dose is the candidate); 3 THIRD-SEED (a dose reads UNREPLICATED, UNRESOLVED, INSIDE-FLOOR or FAIL-COST-FLOOR; lower dose first);
    4 COST-REPL (a dose has a replicated cost); 5 BRACKETED (F reads LOW with bar 2 kept and E has s / c* > 1.5, whatever its bar 2); 6 OVER (F has s / c* > 1.5 with bar 2 kept, whatever E reads);
    7 LEVEL (bar 2 fails at a dose, whatever its response); 8 LOW (bar 2 kept; E reads LOW); 9 UNCLASSIFIED. PENDING while a dose is undecided and no control has failed."""
    E, F = doses["E"], doses["F"]
    ds = [doses[d] for d in DOSES]

    def res(n, why, cand=None, extra=None):
        det = {"row": n, "candidate_dose": cand, "next_lever": NEXT[ROWS[n - 1][1]]}
        det.update(extra or {})
        return PREFIX + ROWS[n - 1][1], why, det
    if any(d["invalid"] for d in ds):
        return res(1, "a control of section 6 fails on an arm of dose " + ",".join(d["dose"] for d in ds if d["invalid"]))
    if any(d["pending"] for d in ds):
        return "PENDING (dose %s undecided: %s)" % (",".join(d["dose"] for d in ds if d["pending"]), "; ".join(d["why"] for d in ds if d["pending"])), "", {"row": None}
    carry = [d["dose"] for d in ds if d["suffix"] == "CARRY"]
    if carry:
        return res(2, "dose %s reads CARRY%s: single base, one of two looks, PENDING until the RH_s1 / RH_s2 note reads" % (",".join(carry), " (both: the lower dose is the candidate)" if len(carry) == 2 else ""), carry[0])
    third = [d["dose"] for d in ds if d["suffix"] in THIRD_SEED_SUFFIXES]
    if third:
        return res(3, "dose %s reads %s" % (",".join(third), ", ".join(doses[x]["suffix"] for x in third)), third[0])
    costs = [d["dose"] for d in ds if d["replicated"]]
    if costs:
        return res(4, "dose %s has a replicated cost" % ",".join(costs), costs[0])
    if F["suffix"] == "LOW" and F["b2_seed0"] is True and E["ratio_seed0"] is not None and E["ratio_seed0"] > RATIO_BAND[1]:
        return res(5, "F (x3 sqrt(3)) reads LOW with bar 2 kept and E (x9) has s / c* %.3f > 1.5" % E["ratio_seed0"])
    if F["ratio_seed0"] is not None and F["ratio_seed0"] > RATIO_BAND[1] and F["b2_seed0"] is True:
        return res(6, "F (x3 sqrt(3)) has s / c* %.3f > 1.5 with bar 2 kept" % F["ratio_seed0"])
    lv = [d["dose"] for d in ds if _bar2_fails(d)]
    if lv:
        reached = [d["dose"] for d in ds if d["ratio_seed0"] is not None and d["ratio_seed0"] >= RATIO_BAND[0]]
        return res(7, "bar 2 fails at dose %s" % ",".join(lv), lv[0], {"doses_with_response_reached": reached, "lowest_dose_with_response_reached": (reached[0] if reached else None)})
    if E["suffix"] == "LOW" and E["b2_seed0"] is True:
        return res(8, "bar 2 kept; E (x9) reads LOW")
    return res(9, "no row of the card's table matches: the coordinator reads the bars")


# ---- bar 4 floor rule (ADD185 AM2 section 3, carried by section 4 of this card)
def bar4_floor(s_floor_hi, s_floor_lo):
    """the larger of the parent's 0.257 and the floor pair's absolute A4 L2 k5 difference (C0R0Bb_s0 minus C0R0B_s0, ADD185). None while either slope is unread."""
    if s_floor_hi is None or s_floor_lo is None:
        return None
    return max(FLOOR_BAR4_CARD, abs(s_floor_hi - s_floor_lo))


def sixths(series):
    """first-sixth and last-sixth mean of a train-log series (k = n // 6 rows each), in log order; read False under 6 rows"""
    n = len(series)
    if n < 6:
        return {"read": False, "reason": f"{n} log rows"}
    k = n // 6
    first = sum(series[:k]) / k
    last = sum(series[-k:]) / k
    return {"read": True, "k": k, "n": n, "first_sixth": first, "last_sixth": last, "ratio": (last / first if first else None)}


def c0r0b_bar2_state(a3_l2k15_lead_gap_ci):
    """beside: is the arm's L2 k15 lead_gap WORSE-THAN-COPY? input: the interval [lo, hi] of copy minus imagined; worse = the whole interval below 0"""
    if not a3_l2k15_lead_gap_ci:
        return None
    return bool(a3_l2k15_lead_gap_ci[1] < 0)
