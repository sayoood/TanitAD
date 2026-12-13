#!/usr/bin/env python3
r"""assemble_b2.py -- ADD185 AM2 (the card trains on box 2) assembler: card PREREG_V8F_PROOF_ADD185 sections 5 and 6 read through the frozen amendment PREREG_V8F_PROOF_ADD185_AM2 section 3 (the amendment wins over any code that disagrees).
Derived from assemble_a185.py (not edited; assemble_a180.py is imported as a module for the shared helpers strip, maxrel, sha_file, a3_label, a4_label, worse_than_copy_cells, load_floors, load_neg3, the K_* cell keys).
The pure naming rules live in card_b2.py (imported by path, never copied here).
Five box-2 runs (one machine, one build): C0R0B_s0 (control, seed 0, pseudo seed 9047), V2DB_s0 (named arm, 9042), C0R0Bb_s0 (control and floor pair, fine-tune seed 100, 9048), V2DBb_s0 (seed replicate, 9043), V2TB_s0 (ADD184's weight, 9049).
Both lever arms are level 2 (cell L2 k5), the VECTOR target, ONE W = 3 x ADD184's W_V = 1.44987e-05. Each lever arm is read against its OWN-seed BOX-2 control: V2DB_s0 - C0R0B_s0 (family pair V2DB-C0R0B) and V2DBb_s0 - C0R0Bb_s0 (V2DBb-C0R0Bb).
A pod control is never a control of a box-2 arm. Cost floor pair (beside every lever cell): C0R0Bb_s0 - C0R0B_s0.
Bar 4 floor (AM2): the larger of the parent's 0.257 and the box-2 floor pair's absolute A4 L2 k5 difference. STILL-SHORT (AM2): A4 shift of V2DB_s0 over V2TB_s0 at most 0.10, or last-sixth act_cons_par of V2DB_s0 not below V2TB_s0's (V2TB_s0 = box 2; the pod V2T_s0 never decides).
Machine check (AM2, beside, decides no name): C0R0B_s0 - C0R0_s0, C0R0Bb_s0 - C0R0b_s0, V2TB_s0 - V2T_s0 on A4 L2 k5, A3 and the four families; the do-not-pool sentence and its condition are in card_b2.machine_check and come FIRST in VERDICT_A185B2.md when they fire.
Reader controls on the POD dumps unchanged: c* of the pod C0R0_s0 reproduces 0.169, of C0R0b_s0 0.170 (exists, finite), NEG3_s0 bar 5, r3, r1 / c9 on the lever arms.
Inputs (OUT = $B2_READ_DIR or C:/Users/Admin/v8proof_reads_a185b2): anticopy/A185B2_<RUN>/imag/RESULT_IMAG_s<P>.json (five runs), anticopy_r1/A185B2_<RUN>/R1_RESULT.json, anticopy/r3/imag/RESULT_IMAG_s9008.json,
  ceiling/A185B2_<RUN>/READER_CEILING_L2.json (five runs), ceiling/A157_C0R0_s0/ and ceiling/A157_C0R0b_s0/READER_CEILING_L2.json (pod, reader controls), fam/read/acfam_b2/READ_ACFAM.json, fam/read/hw_b2/RESULT_HEADWAY.json (beside),
  beside/OWN_PROBE_READ_A185B2.json, beside/ADAM_SAT_A185B2.json (beside); POD banked reads (never re-read): ADD157 anticopy/A157_C0R0_s0|C0R0b_s0/imag (9019 / 9027), ADD184's V2T_s0 imag (9040) and train log, ADD182's U2D10_s0 / U2D30_s0 imag (9038 / 9039), A179 (NEG3_s0);
  trainer: RUNS/A185B2_<RUN>/{selfcheck,PASS,RUN_RECORD,argv}.json, train_log.jsonl (pulled from box 2); build: actcons180/probe/PROBE180_U2_RH_s0.pt, U2PROBE180_s0.json, a185/b2port/code/PROBES_B2PORT.json.
Bars (card section 5, exactly ADD184's): 1 response (A4 L2 k5 lead-gap slope lower bound > 0 AND s / c* in [0.5, 1.5]); 2 level kept (no lead_gap / speed A3 cell at levels 1, 2 WORSE-THAN-COPY, and A3 lead_gap skill at L1 k10 and L2 k5 not
separated worse than the OWN-seed control's); 3 cost (no family cell separated worse than the own-seed control); 4 floor (s_X - s_control > the floor above); 5 regression (NEG3_s0 below C0R0_s0 by more than 0.257, reused for both arms).
Card rows (first matching): INVALID, STILL-SHORT, CARRY, FAIL-COST-REPL, FAIL-COST-FLOOR, FAIL-LEVEL, LOW, OVER, UNREPLICATED, then OVER-LEVEL, LOW-LEVEL, UNRESOLVED; a state no row covers reads UNCLASSIFIED.
Writes OUT/RESULT_A185B2.json and OUT/VERDICT_A185B2.md."""
import importlib.util, io, json, math, os, sys

sys.dont_write_bytecode = True
V = "F:/TanitAD-scratch/v8proof"
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py")
_CARD = os.environ.get("B2_CARD_PY") or (HERE + "/card_b2.py" if os.path.exists(HERE + "/card_b2.py") else V + "/a185/b2port/reads/card_b2.py")
C = _load("card_b2", _CARD)

OUT = os.environ.get("B2_READ_DIR", "C:/Users/Admin/v8proof_reads_a185b2")
REUSED = os.environ.get("B2_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")                  # the POD reads of ADD157 (C0R0_s0, C0R0b_s0): machine check and reader controls only
A179 = os.environ.get("B2_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
A182D = os.environ.get("B2_A182_DIR", "C:/Users/Admin/v8proof_reads_a182")
RUNS = os.environ.get("B2_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("B2_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("B2_PROBES_JSON", V + "/a185/b2port/code/PROBES_B2PORT.json")
A184D = os.environ.get("B2_A184_DIR", "C:/Users/Admin/v8proof_reads_a184")
ADAM_SAT_JSON = os.environ.get("B2_ADAM_SAT_JSON", "")            # default OUT/beside/ADAM_SAT_A185B2.json
RUNLIST = ["V2DB_s0", "V2DBb_s0"]                                     # the lever arms: bars 1-5, names
BOX2 = ["C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0"]    # the five box-2 runs (the chain's order)
CTL = {"V2DB_s0": "C0R0B_s0", "V2DBb_s0": "C0R0Bb_s0"}                # own-seed BOX-2 control of each arm (a pod control is never one)
PAIR = {"V2DB_s0": "V2DB-C0R0B", "V2DBb_s0": "V2DBb-C0R0Bb"}          # family pair of each arm
MACH_FAM = {"C0R0B_s0-C0R0_s0": "MACH C0R0B-C0R0", "C0R0Bb_s0-C0R0b_s0": "MACH C0R0Bb-C0R0b", "V2TB_s0-V2T_s0": "MACH V2TB-V2T"}          # machine pair -> family pair key of read_acfam_b2.py
PSEUDO_SEED = {"A185B2_V2DB_s0": 9042, "A185B2_V2DBb_s0": 9043, "A185B2_C0R0B_s0": 9047, "A185B2_C0R0Bb_s0": 9048, "A185B2_V2TB_s0": 9049,
               "A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027, "A184_V2T_s0": 9040, "A184_V2Tb_s0": 9041, "A182_U2D10_s0": 9038, "A182_U2D30_s0": 9039}
SEED = lambda label: PSEUDO_SEED[label]                               # noqa: E731
PARENT_W = "4.8329e-06"                                               # ADD184's W_V (V2T_s0 / V2Tb_s0)
FACTOR = 3                                                            # the card's single step
W_V3 = "1.44987e-05"                                                  # f"{FACTOR * float(PARENT_W):.6g}"
assert f"{FACTOR * float(PARENT_W):.6g}" == W_V3
W_V3_F = float(W_V3)
PARENT_W_F = float(PARENT_W)
W_TOL = 1e-4
W_NORM = 12.408699989318848                                           # |w| of PROBE180_U2_RH_s0.pt (as a185_chain.py)
PROBE_SHA_PREFIX = "03c9abe3"
K2 = B.K_A4_L2
K3_L1, K3_L2 = B.K_A3_L1GAP, B.K_A3_L2GAP
K3_L2_K15 = "L2|k15|lead_gap"
RATIO_BAND = B.RATIO_BAND
CEIL_C0R0B_L2_REF = 0.17027958614785915      # RESULT_A184.json controls/C0R0b_s0_ceiling (ADD185 AM3)
CEIL_CARD_L2 = B.CEIL_CARD[2]
CEIL_C0R0B_L1_BANKED = 0.153
J = B.J


def S_OF(R, k=K2):
    return None if R is None else R["A4"][k]["slope"]


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- decision (pure)
def bars_of(arm, imag, ceil, fam, floor, neg3):
    """bars 1-5 of one arm against its OWN-seed control; returns (detail dict, bars {"b1".."b5"}, s, ratio, lb_pos)"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    have = g is not None and ref is not None
    d = {"control": CTL[arm], "family_pair": PAIR[arm], "complete_inputs": have, "level": 2, "cell": K2}
    s_x, s_c = S_OF(g), S_OF(ref)
    c = (ceil or {}).get(arm)
    ratio, lb_pos = None, None
    b = {}
    if g is None:
        b["b1"] = None
        d["bar1"] = {"pass": None, "note": "arm imag absent"}
    else:
        c4 = g["A4"][K2]
        lb_pos = bool(c4["ci"][0] > 0)
        ratio = (c4["slope"] / c) if c else None
        inb = None if ratio is None else bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
        # a lower bound <= 0 fails bar 1 whatever c* reads (FAIL-RESPONSE; -WRONG-SIGN when s < 0); otherwise the band decides, pending while c* is unread
        b["b1"] = False if not lb_pos else inb
        d["bar1"] = {"slope": c4["slope"], "ci": c4["ci"], "ceiling": c, "ratio_s_over_cstar": ratio, "lower_bound_positive": lb_pos, "ratio_in_band": inb, "pass": b["b1"], "band": list(RATIO_BAND)}
    if have:
        worse, keys = B.worse_than_copy_cells(g)
        sw = {kk: bool(g["A3"][kk]["ci"][1] < ref["A3"][kk]["ci"][0]) for kk in (K3_L1, K3_L2)}
        b["b2"] = bool((not worse) and not any(sw.values()))
        d["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_skill_L1k10_L2k5_lead_gap": {kk: g["A3"][kk]["skill"] for kk in sw}, "control_skill": {kk: ref["A3"][kk]["skill"] for kk in sw},
                     "separated_worse_than_control": sw, "pass": b["b2"]}
        d["A4_uncalibrated_ADD155_label_beside"] = B.a4_label([g["A4"][K2]])
        d["A4_L1_cell_beside"] = {"cell": B.K_A4_L1, "slope": g["A4"][B.K_A4_L1]["slope"], "ci": g["A4"][B.K_A4_L1]["ci"], "control_slope": ref["A4"][B.K_A4_L1]["slope"]}
    else:
        b["b2"] = None
        d["bar2"] = {"pass": None}
    d4 = None if s_x is None or s_c is None else s_x - s_c
    b["b4"] = None if d4 is None or floor is None else bool(d4 > floor)
    d["bar4"] = {"diff_X_minus_control": d4, "floor": floor, "pass": b["b4"]}
    pr = (((fam or {}).get("bar3") or {}).get("ADD185") or {}).get("pairs", {}).get(PAIR[arm])
    st = None if pr is None else pr["bar3"]
    b["b3"] = False if st == "FAIL" else (True if st == "PASS" else None)
    d["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": b["b3"]}
    drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
    b["b5"] = None if drop is None else bool(drop > B.NEG3_FLOOR_BAR5)
    d["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": B.NEG3_FLOOR_BAR5, "pass": b["b5"]}
    return d, b, s_x, ratio, lb_pos


def decide(imag, ceil, fam, controls_ok, floors, neg3, own=None, hw=None, mech=None, orth=None, ctl_b2=None, extra=None, split=None):
    """pure: per-arm bars and names, the replicated-cost rule and the card name through card_a185. controls_ok: {arm: True/False/None}; floors {2: floor}."""
    out = {"bars": {}, "names": {}, "first_fail": {}, "floors": floors}
    arms_in, pend_any = {}, False
    for arm in RUNLIST:
        d, b, s_x, ratio, lb_pos = bars_of(arm, imag, ceil, fam, (floors or {}).get(2), neg3)
        name, ff, pend = C.decide_arm(b, (controls_ok or {}).get(arm), s_x, ratio)
        d["flags_beside"] = {"wrong_sign": bool(s_x is not None and s_x < 0), "over_1p5": bool(ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]), "s_over_cstar": ratio}
        out["bars"][arm], out["names"][arm], out["first_fail"][arm] = d, name, ff
        arms_in[arm] = {"bars": b, "controls_ok": (controls_ok or {}).get(arm), "s": s_x, "ratio": ratio, "lb_pos": lb_pos}
        pend_any = pend_any or name.startswith("PENDING")
    cells = {a: {k: {"D": c.get("D"), "separated_worse": bool(c.get("separated_worse"))} for k, c in (((fam or {}).get("pairs") or {}).get(PAIR[a]) or {}).get("cells", {}).items()} for a in RUNLIST}
    floor_cells = {k: {"D": c.get("D")} for k, c in (((fam or {}).get("floor") or {}).get("cells") or {}).items()}
    dead = any(arms_in[a]["controls_ok"] is False or arms_in[a]["bars"].get("b5") is False for a in RUNLIST)
    if any(arms_in[a]["bars"].get("b3") is None for a in RUNLIST) and not dead:
        card, why, detail = "PENDING (family reads: bar 3 undecided on an arm)", "", {}      # without this guard an unread family would read as 'no replicated cost'
    else:
        card, why, detail = C.card_name(arms_in, cells, floor_cells, extra)
    out["card_name"], out["card_name_why"], out["card_name_detail"] = card, why, detail
    out["pending_any_arm"] = pend_any
    out["family_cells_beside"] = family_beside(fam)
    out["c0r0b_s0_bar2_state_beside"] = {"A3_L2_k15_lead_gap_ci_copy_minus_imag": ctl_b2, "worse_than_copy": C.c0r0b_bar2_state(ctl_b2)}
    ot = (own or {}).get("V2DB_s0")
    out["co_movement_beside"] = C.comovement(arms_in["V2DB_s0"]["ratio"], None if not ot else ot.get("slope"))
    out["orthogonal_fall_beside"] = orth if orth is not None else "NOT READ"
    out["mechanism_prediction_beside"] = mech if mech is not None else "NOT READ (beside/ADAM_SAT_A185B2.json absent)"
    out["headway_beside"] = ("read" if hw else "not read")
    out["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"] = vs_parents(imag)
    out["shift_over_own_control_beside"] = {a: shift_of(imag, a) for a in RUNLIST}
    out["required_shift_for_s_over_cstar_0p5_beside"] = {a: C.required_shift((ceil or {}).get(a), S_OF(imag.get(CTL[a]))) for a in RUNLIST}
    out["seed100_baseline_first"] = C.seed100_baseline_first(arms_in[RUNLIST[0]], arms_in[RUNLIST[1]], out["shift_over_own_control_beside"][RUNLIST[0]], out["shift_over_own_control_beside"][RUNLIST[1]])
    out["still_short_inputs"] = extra
    out["train_log_split_beside"] = split
    out["mechanism_train_log_prediction_beside"] = C.mechanism_split(last_sixth(split, "V2DB_s0", "act_cons_par"), last_sixth(split, "V2DB_s0", "act_cons_perp"), last_sixth(split, "V2TB_s0", "act_cons_par"), last_sixth(split, "V2TB_s0", "act_cons_perp"))
    out["A3_L2_k15_lead_gap_beside"] = a3_k15_beside(imag)
    s_hi, s_lo = S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0"))
    out["bar4_floor_rule"] = {"rule": "AM2 section 3: max(0.257, |A4 L2 k5 slope of C0R0Bb_s0 minus C0R0B_s0|), both on box 2", "card_constant": C.FLOOR_BAR4_CARD, "box2_floor_pair_abs": None if s_hi is None or s_lo is None else abs(s_hi - s_lo), "floor_used": (floors or {}).get(2)}
    out["machine_check_beside"] = machine_check_read(imag, fam)
    return out


def machine_check_read(imag, fam):
    """AM2 section 3 machine check (beside; decides no name): A4 L2 k5 slope of each box-2 run minus its pod twin (card_b2.machine_check decides the do-not-pool condition against the box-2 floor pair), the A4 / A3 cell
    differences and the four-family cells of the same pairs (read_acfam_b2.py MACH pairs). None entries mean a run or a dump is unread."""
    d, rows = {}, {}
    for nm in C.MACHINE_PAIRS:
        a, b = nm.split("-")
        ga, gb = imag.get(a), imag.get(b)
        d[nm] = None if ga is None or gb is None else S_OF(ga) - S_OF(gb)
        if ga is None or gb is None:
            rows[nm] = None
            continue
        r = {"A4": {}, "A3": {}}
        for k in ga["A4"]:
            if k in gb["A4"]:
                r["A4"][k] = {"slope_diff": ga["A4"][k]["slope"] - gb["A4"][k]["slope"]}
        for k in ga["A3"]:
            if k in gb["A3"] and "skill" in ga["A3"][k] and "skill" in gb["A3"][k]:
                r["A3"][k] = {"skill_diff": ga["A3"][k]["skill"] - gb["A3"][k]["skill"]}
        rows[nm] = r
    hi, lo = S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0"))
    floor_abs = None if hi is None or lo is None else abs(hi - lo)
    res = C.machine_check(d, floor_abs)
    res["cells_A4_A3_beside"] = rows
    fams = {}
    for nm, fk in MACH_FAM.items():
        cells = (((fam or {}).get("pairs") or {}).get(fk) or {}).get("cells")
        fams[nm] = None if cells is None else {k: {"D": c.get("D"), "interval": c.get("interval"), "separated_worse": bool(c.get("separated_worse"))} for k, c in cells.items()}
    res["families_beside"] = fams
    return res


def family_beside(fam):
    """each arm's family cells beside the floor pair: every cell with the floor pair's D and whether |D| is within it; a floor cell that was not read counts as OUTSIDE"""
    out = {}
    fl = ((fam or {}).get("floor") or {}).get("cells") or {}
    for arm in RUNLIST:
        cells = (((fam or {}).get("pairs") or {}).get(PAIR[arm]) or {}).get("cells")
        if cells is None:
            out[arm] = None
            continue
        rows = []
        for k, c in cells.items():
            f = fl.get(k)
            within = None if f is None or f.get("D") is None or c.get("D") is None else bool(abs(c["D"]) <= abs(f["D"]))
            rows.append({"cell": k, "D": c.get("D"), "interval": c.get("interval"), "separated_worse": bool(c.get("separated_worse")), "floor_D": None if f is None else f.get("D"),
                         "abs_D_within_floor": bool(within), "floor_cell_read": f is not None})
        out[arm] = {"n_cells": len(rows), "separated_worse": [r for r in rows if r["separated_worse"]], "n_abs_D_within_floor_D": sum(1 for r in rows if r["abs_D_within_floor"]),
                    "floor_pair_separated_worse_cells": sorted(k for k, c in fl.items() if c.get("separated_worse"))}
    return out


def shift_of(imag, arm):
    """the arm's A4 L2 k5 slope minus its OWN-seed BOX-2 control's (card: V2DB_s0 >= 1.051 and V2DBb_s0 >= 1.307 reach s / c* 0.5 with the card's pod numbers; this read recomputes it on box 2)"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    return None if g is None or ref is None else S_OF(g) - S_OF(ref)


def shift_over_v2tb(imag):
    """STILL-SHORT's first clause (AM2: against V2TB_s0, box 2): A4 L2 k5 slope of V2DB_s0 minus that of V2TB_s0 (None while either is unread). The pod V2T_s0 never enters."""
    a, t = imag.get("V2DB_s0"), imag.get("V2TB_s0")
    return None if a is None or t is None else S_OF(a) - S_OF(t)


def vs_parents(imag):
    """beside: V2DB_s0 minus V2TB_s0 (same machine: the dose's own effect) and V2DB_s0 minus ADD182's POD U2D10_s0 (cross-machine: the target form's own effect at the same RMS-matched step; valid to read only if the machine check
    does not say not-to-pool), on every A4 slope and A3 skill cell; None when either file is absent. Family cells of these pairs are read by read_acfam_b2.py (beside pairs)."""
    out = {}
    for arm, par in (("V2DB_s0", "V2TB_s0"), ("V2DB_s0", "U2D10_s0")):
        a, u = imag.get(arm), imag.get(par)
        key = "%s_minus_%s" % (arm, par)
        if a is None or u is None:
            out[key] = None
            continue
        r = {"A4": {}, "A3": {}}
        for k in a["A4"]:
            if k in u["A4"]:
                r["A4"][k] = {"slope_diff": a["A4"][k]["slope"] - u["A4"][k]["slope"]}
        for k in a["A3"]:
            if k in u["A3"] and "skill" in a["A3"][k] and "skill" in u["A3"][k]:
                r["A3"][k] = {"skill_diff": a["A3"][k]["skill"] - u["A3"][k]["skill"]}
        out[key] = r
    return out


def a3_k15_beside(imag):
    """beside: the A3 L2 k15 lead_gap cell (skill and interval of copy minus imagined as read) of the five box-2 runs, then the POD references (C0R0_s0, C0R0b_s0, V2T_s0, ADD182's U2D10_s0 and U2D30_s0; card: -15.9, -38.5 [-99.9, +18.7], -81.4 [-156.0, -12.9])"""
    out = {}
    for arm in BOX2 + ["C0R0_s0", "C0R0b_s0", "V2T_s0", "U2D30_s0", "U2D10_s0"]:
        g = imag.get(arm)
        c = None if g is None else g["A3"].get(K3_L2_K15)
        out[arm] = None if c is None else {"skill": c.get("skill"), "ci": c.get("ci")}
    return out


def mechanism_summary(path=None):
    """card section 2.1 mechanism prediction (beside; decides no name): ADAM_SAT_A185B2.json's mechanism_prediction_beside (within 25 percent of sqrt(1 + (52,700 W_V rho)^2), own-seed BOX-2 control); None when absent"""
    path = path or ADAM_SAT_JSON or (OUT + "/beside/ADAM_SAT_A185B2.json")
    if not os.path.exists(path):
        return None
    m = (J(path).get("mechanism_prediction_beside") or {})
    arms = m.get("arms") or {}
    out = {}
    for a in RUNLIST:
        e = arms.get("A185B2_" + a)
        out[a] = None if e is None else {"ratio_predictors1": e.get("ratio_predictors1"), "predicted": e.get("predicted"), "within_25pct": e.get("within_25pct"), "own_seed_control": e.get("control_is_own_seed"),
                                         "implied_coefficient": e.get("implied_coefficient"), "coefficient_in_band": e.get("coefficient_in_band")}
    out["all_met"] = None if any(out[a] is None or out[a]["within_25pct"] is None for a in RUNLIST) else all(out[a]["within_25pct"] for a in RUNLIST)
    out["rho"] = m.get("rho")
    return out


# ---------------------------------------------------------------- controls
def load_probe(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def build_controls(probe_dir=None, probes_json=None):
    probe_dir = probe_dir or PROBE_DIR
    probes_json = probes_json or PROBES_JSON
    pj = J(probes_json)
    pf = f"{probe_dir}/PROBE180_U2_RH_s0.pt"
    exist = os.path.exists(pf)
    lp = load_probe(pf) if exist else None
    up = f"{probe_dir}/U2PROBE180_s0.json"
    u = J(up) if os.path.exists(up) else None
    ws = {a: str(pj.get("w", {}).get(a)) for a in RUNLIST}
    C_ = {a: {} for a in RUNLIST}
    for a in RUNLIST:
        c = C_[a]
        c["probe_file_sha_equals_PROBES_B2PORT"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
        c["probe_sha_is_03c9abe3"] = str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX)
        c["probes_json_W_not_placeholder"] = "@@" not in ws[a] and _isnum(_f(ws[a]))
        c["probes_json_W_rule_is_x3_of_add184"] = pj.get("w_rule") == "x3_of_add184"
        c["probes_json_W_parent_and_factor"] = bool(pj.get("w_parent_add184") == PARENT_W and pj.get("w_factor") == FACTOR and not isinstance(pj.get("w_factor"), bool))
        c["probes_json_W_equals_3x_parent_rounded"] = bool(ws[a] == W_V3 == f"{FACTOR * float(pj.get('w_parent_add184') or 0):.6g}")
        c["probes_json_W_is_not_the_parents"] = bool(ws[a] != PARENT_W)
        c["probes_json_V2TB_W_is_the_parents"] = bool(str(pj.get("w", {}).get("V2TB_s0")) == PARENT_W)
        c["probe_meta_base_sha256_equals_RH_s0"] = bool(lp is not None and lp["meta"].get("base_sha256") == B.RH_SHA)
        c["probe_b_zero_and_form_u_response_direction"] = bool(lp is not None and float(lp["b"]) == 0.0 and lp["meta"].get("probe_form") == "u_response_direction")
        c["probe_norm_equals_build_record"] = bool(lp is not None and u is not None and abs(float(lp["w"].double().norm()) - float(u["norm_w_probe180_U2"])) <= 1e-4 * float(u["norm_w_probe180_U2"]))
        c["probe_sha_equals_ADD180_build_record"] = bool(u is not None and u.get("probe_sha256") == pj["probes"].get(a))
    same = ws[RUNLIST[0]] == ws[RUNLIST[1]]
    for a in RUNLIST:
        C_[a]["probes_json_W_one_string_for_both_arms"] = bool(same)
        C_[a]["PASS"] = all(v is True for k, v in C_[a].items() if k != "PASS")
    exp = {"files": {a: pj["probes"].get(a) for a in RUNLIST}, "W": {a: _f(ws[a]) for a in RUNLIST}}
    return C_, exp


def _argv_of(runs_dir, label):
    p = f"{runs_dir}/{label}/argv.json"
    if os.path.exists(p):
        a = J(p).get("argv")
        if isinstance(a, list):
            return a
    p = f"{runs_dir}/{label}/RUN_RECORD.json"
    rr = J(p) if os.path.exists(p) else {}
    return rr.get("argv") if isinstance(rr.get("argv"), list) else None


def _seed_pair_control(a, b, s_a, s_b):
    """argv of a (seed s_a) and b (seed s_b) differ in --seed and the run dir only"""
    if a is None or b is None:
        return {"pass": None}
    if len(a) != len(b):
        return {"pass": False, "note": "argv length differs"}
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    allowed = sorted([a.index("--seed") + 1, a.index("--out") + 1]) if "--seed" in a and "--out" in a else None
    return {"pass": bool(allowed is not None and diff == allowed and a[a.index("--seed") + 1] == s_a and b[b.index("--seed") + 1] == s_b), "differing_indices": diff, "allowed": allowed}


def argv_controls(runs_dir):
    """card section 6 card controls on the BOX-2 argv (argv.json, else a RUN_RECORD argv list): V2DB_s0 and V2DBb_s0 differ in --seed (0 / 100) and the run dir only; V2DB_s0 and V2TB_s0 (box 2, never the pod V2T_s0) differ in --w-act-cons
    (4.8329e-06 -> 1.44987e-05) and the run dir only (same length). pass None while a file is absent (the chain's own render control is then the record: nothing is invented here). Beside: C0R0Bb_s0 vs C0R0B_s0 differ in --seed and the run dir only."""
    a, b = _argv_of(runs_dir, "A185B2_V2DB_s0"), _argv_of(runs_dir, "A185B2_V2DBb_s0")
    t = _argv_of(runs_dir, "A185B2_V2TB_s0")
    out = {"seed_pair": _seed_pair_control(a, b, "0", "100"), "vs_V2TB_s0": {"pass": None}}
    if a is not None and t is not None:
        if len(a) != len(t) or "--w-act-cons" not in a or "--out" not in a or "--w-act-cons" not in t:
            out["vs_V2TB_s0"] = {"pass": False, "note": "argv length differs or a flag is missing"}
        else:
            diff = [i for i in range(len(a)) if a[i] != t[i]]
            allowed = sorted([a.index("--w-act-cons") + 1, a.index("--out") + 1])
            out["vs_V2TB_s0"] = {"pass": bool(diff == allowed and t[t.index("--w-act-cons") + 1] == PARENT_W and a[a.index("--w-act-cons") + 1] == W_V3), "differing_indices": diff, "allowed": allowed}
    ps = [out["seed_pair"]["pass"], out["vs_V2TB_s0"]["pass"]]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    out["control_seed_pair_beside"] = _seed_pair_control(_argv_of(runs_dir, "A185B2_C0R0B_s0"), _argv_of(runs_dir, "A185B2_C0R0Bb_s0"), "0", "100")
    if out["pass"] is None:
        out["note"] = "an argv file is absent: the chain's render control is the record"
    return out


def box2_record_beside(runs_dir):
    """beside: the training records of the three runs that are not lever arms (C0R0B_s0, C0R0Bb_s0, V2TB_s0): PASS.json PASS and run name, RUN_RECORD argv equal to PASS; None while absent"""
    out = {}
    for r in ("C0R0B_s0", "C0R0Bb_s0", "V2TB_s0"):
        d = f"{runs_dir}/A185B2_{r}"
        if not all(os.path.exists(f"{d}/{n}") for n in ("PASS.json", "RUN_RECORD.json")):
            out[r] = None
            continue
        pas, rr = J(f"{d}/PASS.json"), J(f"{d}/RUN_RECORD.json")
        out[r] = bool(pas.get("PASS") is True and pas.get("run") == r and rr.get("run") == r and rr.get("argv_sha256") == pas.get("argv_sha256"))
    return out


def run_controls(runs_dir, exp):
    C_, ws = {}, {}
    for r in RUNLIST:
        d = f"{runs_dir}/A185B2_{r}"
        e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json", "train_log.jsonl"))}
        if e["present"]:
            sc = J(f"{d}/selfcheck.json")
            lv = sc["levers"]
            ini = lv["init_ckpt"]
            pas = J(f"{d}/PASS.json")
            rr = J(f"{d}/RUN_RECORD.json")
            terms = (sc.get("live") or {}).get("terms") or {}
            e["selfcheck_declared_vs_built_PASS"] = sc.get("declared_vs_built") == "PASS" and (sc.get("live") or {}).get("pass") is True
            e["glive_terms_finite"] = bool(terms) and all(_isnum(v) for v in terms.values()) and not (sc["live"].get("missing_terms")) and not (sc["live"].get("unexpected_terms"))
            e["PASS_json_pass"] = pas.get("PASS") is True and pas.get("run") == r
            e["run_record_argv_equals_PASS"] = rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r
            e["init_step0_equals_RH"] = bool(ini["sha256"] == B.RH_SHA and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
            e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
            rows = [json.loads(ln) for ln in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if ln.strip()]
            want_sha, want_w = exp["files"].get(r), exp["W"].get(r)
            ws[r] = lv.get("w_act_cons")
            e["w_act_cons_equals_PROBES_W"] = bool(_isnum(want_w) and lv.get("w_act_cons") == want_w)
            e["w_act_cons_equals_3x_W_V"] = bool(_isnum(lv.get("w_act_cons")) and abs(float(lv["w_act_cons"]) / W_V3_F - 1.0) <= W_TOL)
            e["probe_sha_declared"] = lv.get("act_cons_probe_sha256") == want_sha and pas.get("probe_sha256") == want_sha
            e["logs_act_cons_finite"] = bool(rows) and all(("act_cons" in x and "act_cons_n" in x) for x in rows) and all(_isnum(x["act_cons"]) and _isnum(x["act_cons_n"]) for x in rows)
            e["logs_carry_act_cons_par_and_perp"] = bool(rows) and all(("act_cons_par" in x and "act_cons_perp" in x) for x in rows) and all(_isnum(x["act_cons_par"]) and _isnum(x["act_cons_perp"]) for x in rows)
            ap = sc.get("act_cons_probe", {})
            built = sc.get("act_cons", {})
            e["selfcheck_n_valid_positive"] = bool(ap.get("n_valid", 0) > 0)
            e["grad_abs_sum_elsewhere_exactly_zero"] = ap.get("grad_abs_sum_elsewhere") == 0.0
            e["all_invalid_control_exactly_zero_no_graph"] = ap.get("control_all_invalid_term") == 0.0 and ap.get("control_all_invalid_has_graph") is False
            e["act_cons_probe_pass"] = ap.get("pass") is True
            e["grad_norms_positive_L2_predictor_macro_actembed"] = bool(ap.get("grad_norm_predictor_L2", 0) > 0 and ap.get("grad_norm_macro_L2", 0) > 0 and ap.get("grad_norm_act_embed", 0) > 0)
            e["no_level1_reach_key"] = "grad_norm_predictor_L1" not in ap
            e["built_record_level2_k5"] = bool(built.get("level") == 2 and built.get("l2_k") == 5)
            e["built_record_target_vector_eps_form"] = bool(built.get("target") == "vector" and built.get("eps_m") == 1e-6 and built.get("probe_form") == "u_response_direction")
            bn = built.get("beta_norm")
            e["built_beta_norm_is_1_over_w"] = bool(_isnum(bn) and abs(bn * W_NORM - 1.0) < 1e-6)
            e["levers_act_cons_target_vector"] = lv.get("act_cons_target") == "vector"
            e["probe_vector_split_par_perp"] = bool(ap.get("target") == "vector" and _isnum(ap.get("par")) and _isnum(ap.get("perp")) and _isnum(ap.get("term")) and ap["par"] <= ap["term"] + 1e-6
                                                    and ap["perp"] <= ap["term"] + 1e-6 and ap["perp"] > 0.0)
            e["levers_declare_level_2_or_default"] = lv.get("act_cons_level") in (None, 2)
            e["u2_probe_sha_is_03c9abe3"] = str(lv.get("act_cons_probe_sha256", "")).startswith(PROBE_SHA_PREFIX)
            e["PASS"] = all(v is True for k, v in e.items() if k not in ("present", "PASS"))
        C_[r] = e
    return C_, w_equal_control(ws)


def w_equal_control(ws):
    """V2D_s0 and V2Db_s0 carry ONE W (built W of V2D_s0 over that of V2Db_s0 is 1, relative 1e-9); pass None while a selfcheck is absent"""
    if any(ws.get(r) is None for r in RUNLIST):
        return {"built_W": ws, "pass": None, "note": "selfcheck absent for a run"}
    a, b = ws[RUNLIST[0]], ws[RUNLIST[1]]
    return {"built_W": ws, "pass": bool(_isnum(a) and _isnum(b) and a > 0 and b > 0 and abs(a / b - 1.0) < 1e-9)}


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A185B2_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A185B2_{r}/imag/RESULT_IMAG_s{SEED('A185B2_' + r)}.json"
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_arm"] = r1
    R["r2_c9_zero_offset_all_zero_per_arm"] = c9
    p3 = f"{out_dir}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = B.maxrel(B.strip(J(p3)), B.strip(J(ADD155)))
        R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result or ADD155 reference absent"}
    return R


def load_ceilings(out_dir=None):
    """c* (lead_gap, level 2): each box-2 run on its OWN extraction; the POD C0R0_s0 and C0R0b_s0 (reader controls: 0.169 / 0.170; the L2 ceiling of C0R0b_s0 is computed by this card's reads); None when absent"""
    out_dir = out_dir or OUT
    spec = {r: f"{out_dir}/ceiling/A185B2_{r}/READER_CEILING_L2.json" for r in BOX2}
    spec.update({"C0R0_s0": f"{out_dir}/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", "C0R0b_s0": f"{out_dir}/ceiling/A157_C0R0b_s0/READER_CEILING_L2.json"})
    return {k: (J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None) for k, p in spec.items()}


def ceiling_control(ceilings, a179_dir=None):
    """section 6: c* of the reused POD C0R0_s0 (the reader control, unchanged by AM2) at L2 k5 reproduces ADD179's banked 0.169 (1e-9) and rounds to the card value"""
    a179_dir = a179_dir or A179
    ref = None
    p = f"{a179_dir}/RESULT_A179.json"
    if os.path.exists(p):
        ref = (J(p).get("reader_ceilings_c_star_lead_gap_L2_k5") or {}).get("A157_C0R0_s0")
    c = ceilings.get("C0R0_s0")
    if c is None:
        return {"c_star": None, "pass": None}
    return {"c_star": c, "reference_artifact_value": ref, "card_value": CEIL_CARD_L2, "equals_artifact_1e-9": (None if ref is None else bool(abs(c - ref) <= 1e-9)), "rounds_to_card_value": bool(round(c, 3) == CEIL_CARD_L2),
            "pass": (None if ref is None else bool(abs(c - ref) <= 1e-9 and round(c, 3) == CEIL_CARD_L2))}


def c0r0b_ceiling_control(ceilings, out_dir=None):
    """the POD C0R0b_s0's L2 k5 c* (reader control, AM2 unchanged: 0.170) is computed in this card's reads: it must reproduce ADD184's value to 1e-9 (None while absent). The L1 k10 reproduction of the banked 0.153 is beside only: checked when a reproduced
    READER_CEILING_L1.json sits next to the L2 one, else reported 'not read' (the reads driver computes level 2 only)."""
    out_dir = out_dir or OUT
    c = ceilings.get("C0R0b_s0")
    res = {"c_star_L2_k5": c, "reference_value_ADD184": CEIL_C0R0B_L2_REF, "pass": (None if c is None else bool(_isnum(c) and abs(c - CEIL_C0R0B_L2_REF) <= 1e-9))}      # ADD185 AM3
    p = f"{out_dir}/ceiling/A157_C0R0b_s0/READER_CEILING_L1.json"
    if os.path.exists(p):
        v = J(p)["lead_gap"]["reader_ceiling_slope"]
        res["L1_k10_reproduction_beside"] = {"value": v, "banked": CEIL_C0R0B_L1_BANKED, "reproduces": bool(round(v, 3) == CEIL_C0R0B_L1_BANKED)}
    else:
        res["L1_k10_reproduction_beside"] = "NOT READ (the ADD185 AM2 reads driver computes level 2 only)"
    return res


def gather_imag(out_dir=None, reused_dir=None, a182_dir=None, a184_dir=None):
    out_dir = out_dir or OUT
    reused_dir = reused_dir or REUSED
    a182_dir = a182_dir or A182D
    a184_dir = a184_dir or A184D
    imag = {}
    for r in BOX2:                                                                                    # the five BOX-2 runs of this card
        p = f"{out_dir}/anticopy/A185B2_{r}/imag/RESULT_IMAG_s{SEED('A185B2_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    for lab, sd in (("C0R0_s0", 9019), ("C0R0b_s0", 9027)):                                           # POD (ADD157): machine check, reader controls; never a control of a box-2 arm
        p = f"{reused_dir}/anticopy/A157_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    p = f"{a184_dir}/anticopy/A184_V2T_s0/imag/RESULT_IMAG_s9040.json"                                # POD (ADD184): machine check only
    imag["V2T_s0"] = J(p) if os.path.exists(p) else None
    for lab, sd in (("U2D10_s0", 9038), ("U2D30_s0", 9039)):                                          # POD (ADD182): beside references
        p = f"{a182_dir}/anticopy/A182_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    return imag


def own_probe_summary(path=None):
    path = path or f"{OUT}/beside/OWN_PROBE_READ_A185B2.json"
    if not os.path.exists(path):
        return None, "NOT READ (see driver.log)"
    d = J(path)
    arms = d.get("arms", {})
    own = {}
    for a in RUNLIST + ["C0R0B_s0", "C0R0_s0"]:
        e = arms.get(f"{a}|U2")
        if e:
            own[a] = {"slope": e["own_probe_slope"], "ci": e["ci"], "on_target": bool(e["ci"][0] <= 1.0 <= e["ci"][1]), "g_b_slope": (arms.get(f"{a}|g_b") or {}).get("own_probe_slope")}
    return own, d


def arm_controls_ok(arm, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c):
    vals = [build_c[arm]["PASS"], run_c[arm]["PASS"] if run_c[arm].get("present") else None, rd_c["r1_copylast_exact_zero_per_arm"][arm], rd_c["r2_c9_zero_offset_all_zero_per_arm"][arm],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["pass"], floor_c[2]["pass"], neg3_c["pass"], wr_c["pass"]] + ([False] if argv_c["pass"] is False else [])          # the argv diff decides only when RUN_RECORD carries argv (else the chain's render control stands, reported beside)
    if arm == "V2DBb_s0":
        vals.append(c0b_c["pass"])
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def _log_rows(path):
    return [json.loads(ln) for ln in io.open(path, encoding="utf-8") if ln.strip()] if os.path.exists(path) else None


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        rows = _log_rows(f"{runs_dir}/A185B2_{r}/train_log.jsonl")
        if rows:
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "perp_series": [x.get("act_cons_perp") for x in rows if x.get("act_cons_perp") is not None],
                    "par_series": [x.get("act_cons_par") for x in rows if x.get("act_cons_par") is not None]}
    return T


def train_split(runs_dir):
    """card section 2 train-log split (beside; its par clause is also STILL-SHORT's second clause, AM2: against V2TB_s0 on box 2): first- and last-sixth mean act_cons_par and act_cons_perp of the box-2 runs V2DB_s0, V2DBb_s0, V2TB_s0 and,
    as a pod reference only, ADD184's banked V2T_s0 log (same data order and offsets on the seed-0 pair: V2DB_s0 and V2TB_s0 share seed 0). Also the check of the POD V2T_s0 values against the card's (3.10 / 6.97)."""
    out = {}
    for lab, name in (("A185B2_V2DB_s0", "V2DB_s0"), ("A185B2_V2DBb_s0", "V2DBb_s0"), ("A185B2_V2TB_s0", "V2TB_s0"), ("A184_V2T_s0", "V2T_s0")):
        rows = _log_rows(f"{runs_dir}/{lab}/train_log.jsonl")
        if not rows:
            out[name] = None
            continue
        out[name] = {"act_cons_par": C.sixths([x["act_cons_par"] for x in rows if x.get("act_cons_par") is not None]), "act_cons_perp": C.sixths([x["act_cons_perp"] for x in rows if x.get("act_cons_perp") is not None])}
    v2t = out.get("V2T_s0")
    if v2t and v2t["act_cons_par"]["read"] and v2t["act_cons_perp"]["read"]:
        out["card_values_of_pod_V2T_s0_check"] = {"par_last_sixth_card": C.V2T_PAR_LAST_CARD, "par_last_sixth_log": v2t["act_cons_par"]["last_sixth"], "perp_last_sixth_card": C.V2T_PERP_LAST_CARD,
                                                  "perp_last_sixth_log": v2t["act_cons_perp"]["last_sixth"], "agree_2dp_or_2pct": bool(abs(v2t["act_cons_par"]["last_sixth"] / C.V2T_PAR_LAST_CARD - 1.0) <= 0.02 and abs(v2t["act_cons_perp"]["last_sixth"] / C.V2T_PERP_LAST_CARD - 1.0) <= 0.02)}
    return out


def last_sixth(split, name, key):
    e = (split or {}).get(name)
    return None if not e or not e[key]["read"] else e[key]["last_sixth"]


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    pf = f"{OUT}/fam/read/acfam_b2/READ_ACFAM.json"
    fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_b2/RESULT_HEADWAY.json"
    hw = J(ph) if os.path.exists(ph) else None
    floors, floor_c = B.load_floors(REUSED)
    neg3, neg3_c = B.load_neg3(A179, REUSED)
    try:
        build_c, exp = build_controls()
    except Exception as ex:                                              # a build input that cannot be read is a failed control, never a silent pass
        build_c, exp = {a: {"PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:300])} for a in RUNLIST}, {"files": {}, "W": {}}
    run_c, wr_c = run_controls(RUNS, exp) if exp["files"] else ({r: {"present": False} for r in RUNLIST}, {"built_W": {}, "pass": None})
    rd_c = reader_controls()
    ceil_c = ceiling_control(ceilings)
    c0b_c = c0r0b_ceiling_control(ceilings)
    argv_c = argv_controls(RUNS)
    rec_b = box2_record_beside(RUNS)
    ok = {a: arm_controls_ok(a, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c) for a in RUNLIST}
    own, own_raw = own_probe_summary()
    mech = mechanism_summary()
    traj = trajectory(RUNS)
    ps = (traj.get("V2DB_s0") or {}).get("perp_series")
    orth = C.orth_fall(ps) if ps else None
    cb = imag.get("C0R0Bb_s0")
    ctl_b2 = None if cb is None else cb["A3"].get(K3_L2_K15, {}).get("ci")
    split = train_split(RUNS)
    extra = {"shift_v2db_over_v2tb": shift_over_v2tb(imag), "par_last_v2db": last_sixth(split, "V2DB_s0", "act_cons_par"), "par_last_v2tb": last_sixth(split, "V2TB_s0", "act_cons_par")}
    floors = dict(floors or {})
    floors[2] = C.bar4_floor(S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0")))          # AM2: max(0.257, |box-2 floor pair|); the pod floor stays a CONTROL (floor_c) only
    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech, orth, ctl_b2, extra, split)
    for r in traj.values():
        r.pop("perp_series", None)
        r.pop("par_series", None)
    res.update({"card": "PREREG_V8F_PROOF_ADD185 + PREREG_V8F_PROOF_ADD185_AM2 (box-2 arms)", "box2_training_records_beside": rec_b, "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2", "base": "RH_s0 (one base); box 2: fine-tune seeds 0 (V2DB_s0, C0R0B_s0, V2TB_s0) and 100 (V2DBb_s0, C0R0Bb_s0)",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "C0R0b_s0_ceiling": c0b_c, "floor_source": floor_c, "neg3_source": neg3_c, "W_equal_both_arms": wr_c, "argv_V2DB_vs_V2DBb_and_vs_V2TB": argv_c, "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "term_train_log_trajectory_beside": traj, "own_u_probe_beside": own, "own_probe_readings_beside": own_raw,
                "headway_file": ph if hw else None, "families_file": pf if fam else None, "W_rule": "x3_of_add184 (card section 2): W = 3 x 4.8329e-06 = 1.44987e-05", "W_V": W_V3_F, "W_V_ADD184": PARENT_W_F, "machine_stamp": "box 2 (RTX 4060 8 GB), one machine for all five runs; pod arms are banked comparators of the machine check only"})
    io.open(f"{OUT}/RESULT_A185B2.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD185 AM2 ACTCONS-V2D verdict (box-2 arms; generated by assemble_b2.py)", "", "Card-level name: **%s** %s" % (res["card_name"], res["card_name_why"]), "Detail: %s" % json.dumps(res["card_name_detail"], default=str), ""]
    for a in RUNLIST:
        b = res["bars"][a]
        L += ["## %s (level 2, vector target, W_V %.5e, cell %s, control %s)" % (a, W_V3_F, b["cell"], b["control"]), "Name: **%s**" % res["names"][a], "Controls ALL_PASS: %s" % ok[a], ""]
        L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
        L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b.get("bar1"), default=str), "Bar 4 (X - own control vs floor): %s" % json.dumps(b["bar4"], default=str), "Flags beside: %s" % json.dumps(b["flags_beside"]),
              "Own u-probe: %s" % json.dumps((own or {}).get(a), default=str), ""]
    if res.get("seed100_baseline_first"):
        sc = {a: S_OF(imag.get(CTL[a])) for a in RUNLIST}
        L.insert(2, "**SEED-100 BASELINE (card section 5, said first): V2DBb_s0 fails bar 1 only, with a shift over its own control >= V2DB_s0's; the seed-100 control starts lower or higher (box 2: C0R0Bb_s0 %s against C0R0B_s0 %s on A4 L2 k5). The card name does not change.**" % (sc["V2DBb_s0"], sc["V2DB_s0"]))
    L.insert(2, "**" + res["machine_check_beside"]["statement"] + "**")          # AM2: the machine check is said FIRST (beside; it decides no name)
    L += ["## Beside (decide no name)", "* co-movement: %s" % res["co_movement_beside"], "* orthogonal-part fall: %s" % json.dumps(res["orthogonal_fall_beside"], default=str),
          "* mechanism prediction: %s" % json.dumps(res["mechanism_prediction_beside"], default=str), "* C0R0b_s0 bar-2 state: %s" % json.dumps(res["c0r0b_s0_bar2_state_beside"], default=str),
          "* shift over the own box-2 control: %s; required for s / c* 0.5: %s" % (json.dumps(res["shift_over_own_control_beside"]), json.dumps(res["required_shift_for_s_over_cstar_0p5_beside"])),
          "* STILL-SHORT inputs: %s" % json.dumps(res["still_short_inputs"]), "* train-log split vs V2TB_s0: %s" % json.dumps(res["mechanism_train_log_prediction_beside"]),
          "* A3 L2 k15 lead_gap: %s" % json.dumps(res["A3_L2_k15_lead_gap_beside"], default=str),
          "* V2DB_s0 minus V2TB_s0 / ADD182 U2D10_s0 (A4, A3): %s" % ("read" if any(res["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"].values()) else "not read"), "* bar 4 floor rule: %s" % json.dumps(res["bar4_floor_rule"]), "* machine check: %s" % res["machine_check_beside"]["statement"], "* headway: %s" % res["headway_beside"], "",
          "Machine: box 2 for all five runs (AM2). Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level per pair "
          "(read_acfam_b2.py). One base: a CARRY is single-base and PENDING until RH_s1 / RH_s2 read."]
    io.open(f"{OUT}/VERDICT_A185B2.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A185B2.json", res["card_name"], res["names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
