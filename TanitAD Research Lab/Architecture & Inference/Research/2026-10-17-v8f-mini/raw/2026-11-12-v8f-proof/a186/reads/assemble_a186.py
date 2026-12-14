#!/usr/bin/env python3
r"""assemble_a186.py -- ADD186 assembler: card PREREG_V8F_PROOF_ADD186 (frozen) read through ADD185's frozen readers, cells, bars 1-5, floor rule and cost rule (the card wins over any code that disagrees).
Derived from assemble_b2.py (ADD185 AM2/AM3, the installed copy); assemble_a180.py is imported as a module for the shared helpers (strip, maxrel, sha_file, a4_label, worse_than_copy_cells, load_floors, load_neg3, the K_* cell keys).
The pure naming rules live in card_a186.py (imported by path).
Four NEW box-2 runs: V2E_s0 (x9, seed 0, pseudo seed 9050), V2Eb_s0 (x9, seed 100, 9051), V2F_s0 (x3 sqrt(3), seed 0, 9052), V2Fb_s0 (x3 sqrt(3), seed 100, 9053); labels A186_<RUN>. Each is read against its OWN-seed ADD185 control, REUSED and never re-extracted:
C0R0B_s0 (seed 0, 9047) and C0R0Bb_s0 (seed 100, 9048), read from ADD185's finished outputs (A185 = $A186_A185_DIR, default C:/Users/Admin/v8proof_reads_a185b2; runs under C:/Users/Admin/v8proof_runs/A185B2_*): read only, never written.
Cost floor pair (beside every lever cell): C0R0Bb_s0 - C0R0B_s0. Bar 4 floor = max(0.257, |A4 L2 k5 floor pair|); the floor pair must reproduce 0.26269572813650954 to 1e-9 and ADD185's V2DB_s0 slope 0.04937208485189093 to 1e-9 (two reader controls).
Reader controls of the parent stay: c* of the POD C0R0_s0 reproduces ADD179's 0.169, of C0R0b_s0 ADD184's 0.17027958614785915, NEG3_s0 bar 5, r3, r1 / c9 per new arm.
Per-dose names (card_a186.dose_name, STILL-SHORT not used) and the nine card-level names (card_a186.card_name). Distance keeping (headway, LONGITUDINAL) is the TWO-SEED read of headway_read_r2.py (fam/read/hw2_a186): the assembler prints "read" ONLY when the file's
controls.ALL_PASS is true, else "NOT READ (control failed: <name>)"; it is carried beside and decides no name.
Writes OUT/RESULT_A186.json and OUT/VERDICT_A186.md."""
import importlib.util, io, json, math, os, sys

sys.dont_write_bytecode = True
V = os.environ.get("A186_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py")
_CARD = os.environ.get("A186_CARD_PY") or (HERE + "/card_a186.py" if os.path.exists(HERE + "/card_a186.py") else V + "/a186/reads/card_a186.py")
C = _load("card_a186", _CARD)

OUT = os.environ.get("A186_READ_DIR", "C:/Users/Admin/v8proof_reads_a186")
A185 = os.environ.get("A186_A185_DIR", "C:/Users/Admin/v8proof_reads_a185b2")                  # ADD185's finished reads (the controls): read only
REUSED = os.environ.get("A186_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")                  # ADD157's POD reads: reader controls only
A179 = os.environ.get("A186_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
RUNS = os.environ.get("A186_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("A186_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("A186_PROBES_JSON", V + "/a186/code/PROBES_A186.json")
ADAM_SAT_JSON = os.environ.get("A186_ADAM_SAT_JSON", "")            # default OUT/beside/ADAM_SAT_A186.json
RUNLIST = ["V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0"]               # the lever arms: bars 1-5, per-dose names
CONTROLS = ["C0R0B_s0", "C0R0Bb_s0"]                               # ADD185's controls, reused
DOSE_OF = {"V2E_s0": "E", "V2Eb_s0": "E", "V2F_s0": "F", "V2Fb_s0": "F"}
CTL = {"V2E_s0": "C0R0B_s0", "V2Eb_s0": "C0R0Bb_s0", "V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0"}          # own-seed ADD185 control of each arm (a pod control is never one)
PAIR = {"V2E_s0": "V2E-C0R0B", "V2Eb_s0": "V2Eb-C0R0Bb", "V2F_s0": "V2F-C0R0B", "V2Fb_s0": "V2Fb-C0R0Bb"}          # family pair of each arm (read_acfam_a186.py)
PSEUDO_SEED = {"A186_V2E_s0": 9050, "A186_V2Eb_s0": 9051, "A186_V2F_s0": 9052, "A186_V2Fb_s0": 9053, "A185B2_C0R0B_s0": 9047, "A185B2_C0R0Bb_s0": 9048, "A185B2_V2DB_s0": 9042, "A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}
SEED = lambda label: PSEUDO_SEED[label]                               # noqa: E731
PARENT_W = "4.8329e-06"                                               # ADD184's W_V
W_CARD = {"E": "4.34961e-05", "F": "2.51125e-05"}                     # the card's literals: 9 x and 3 sqrt(3) x PARENT_W, 6 significant figures
FACTORS = {"E": 9.0, "F": 3.0 * math.sqrt(3.0)}
assert all(f"{FACTORS[d] * float(PARENT_W):.6g}" == W_CARD[d] for d in W_CARD)
W_RULE_NAME = "x9_and_3sqrt3_of_add184"
ADD185_W = "1.44987e-05"
W_TOL = 1e-4
W_NORM = 12.408699989318848                                           # |w| of PROBE180_U2_RH_s0.pt
PROBE_SHA_PREFIX = "03c9abe3"
K2 = B.K_A4_L2
K3_L1, K3_L2 = B.K_A3_L1GAP, B.K_A3_L2GAP
K3_L2_K15 = "L2|k15|lead_gap"
RATIO_BAND = B.RATIO_BAND
CEIL_C0R0B_L2_REF = 0.17027958614785915      # RESULT_A184.json controls/C0R0b_s0_ceiling
CEIL_CARD_L2 = B.CEIL_CARD[2]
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
    d = {"control": CTL[arm], "family_pair": PAIR[arm], "dose": DOSE_OF[arm], "complete_inputs": have, "level": 2, "cell": K2}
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
        b["b1"] = False if not lb_pos else inb          # a lower bound <= 0 fails bar 1 whatever c* reads; otherwise the band decides, pending while c* is unread
        d["bar1"] = {"slope": c4["slope"], "ci": c4["ci"], "ceiling": c, "ratio_s_over_cstar": ratio, "lower_bound_positive": lb_pos, "ratio_in_band": inb, "pass": b["b1"], "band": list(RATIO_BAND)}
    if have:
        worse, keys = B.worse_than_copy_cells(g)
        sw = {kk: bool(g["A3"][kk]["ci"][1] < ref["A3"][kk]["ci"][0]) for kk in (K3_L1, K3_L2)}
        b["b2"] = bool((not worse) and not any(sw.values()))
        d["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_skill_L1k10_L2k5_lead_gap": {kk: g["A3"][kk]["skill"] for kk in sw}, "control_skill": {kk: ref["A3"][kk]["skill"] for kk in sw},
                     "separated_worse_than_control": sw, "failing_cells": sorted(set(worse) | {kk for kk in sw if sw[kk]}), "pass": b["b2"]}
        d["A4_uncalibrated_ADD155_label_beside"] = B.a4_label([g["A4"][K2]])
    else:
        b["b2"] = None
        d["bar2"] = {"pass": None}
    d4 = None if s_x is None or s_c is None else s_x - s_c
    b["b4"] = None if d4 is None or floor is None else bool(d4 > floor)
    d["bar4"] = {"diff_X_minus_control": d4, "floor": floor, "pass": b["b4"]}
    pr = (((fam or {}).get("bar3") or {}).get("ADD186") or {}).get("pairs", {}).get(PAIR[arm])
    st = None if pr is None else pr["bar3"]
    b["b3"] = False if st == "FAIL" else (True if st == "PASS" else None)
    d["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": b["b3"]}
    drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
    b["b5"] = None if drop is None else bool(drop > B.NEG3_FLOOR_BAR5)
    d["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": B.NEG3_FLOOR_BAR5, "pass": b["b5"]}
    return d, b, s_x, ratio, lb_pos


def headway_status(hw):
    """the two-seed headway read, carried BESIDE (decides no name): 'read' ONLY when controls.ALL_PASS is True; else 'NOT READ (control failed: <name>)' naming the first failing control; a file without a controls block, or without ALL_PASS, is NOT READ too."""
    if not hw:
        return {"status": "not read (no RESULT_HEADWAY.json)", "pairs": None}
    ctl = hw.get("controls")
    if not isinstance(ctl, dict) or ctl.get("ALL_PASS") is not True:
        failed = [k for k, v in (ctl or {}).items() if isinstance(v, dict) and v.get("PASS") is False] if isinstance(ctl, dict) else []
        why = failed[0] if failed else ("no controls block" if not isinstance(ctl, dict) else "ALL_PASS is not true")
        return {"status": "NOT READ (control failed: %s)" % why, "pairs": None}
    pairs = {}
    for nm, p in (hw.get("pairs") or {}).items():
        cells = p.get("cells") or {}
        lab = {}
        for k, c in cells.items():
            lab[c.get("verdict", c.get("label"))] = lab.get(c.get("verdict", c.get("label")), 0) + 1
        pairs[nm] = {"seeds_read": p.get("seeds_read"), "n_cells": len(cells), "verdict_counts": lab, "unsafe_rate_cell_U": {k: cells[k].get(k2) for k in ("U",) if k in cells for k2 in ("D", "A_lo", "A_hi")}}
    return {"status": "read", "pairs": pairs}


def decide(imag, ceil, fam, controls_ok, floors, neg3, hw=None, mech=None, split=None, ctl_b2=None):
    """pure: per-arm bars and names, the per-dose names (card_a186.dose_name) and the card name (card_a186.card_name). controls_ok: {arm: True/False/None}; floors {2: floor}."""
    out = {"bars": {}, "names": {}, "first_fail": {}, "floors": floors, "doses": {}}
    arms_in = {}
    for arm in RUNLIST:
        d, b, s_x, ratio, lb_pos = bars_of(arm, imag, ceil, fam, (floors or {}).get(2), neg3)
        name, ff, pend = C.decide_arm(b, (controls_ok or {}).get(arm), s_x, ratio, C.DOSE_PREFIX[DOSE_OF[arm]])
        d["flags_beside"] = {"wrong_sign": bool(s_x is not None and s_x < 0), "over_1p5": bool(ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]), "s_over_cstar": ratio}
        out["bars"][arm], out["names"][arm], out["first_fail"][arm] = d, name, ff
        arms_in[arm] = {"bars": b, "controls_ok": (controls_ok or {}).get(arm), "s": s_x, "ratio": ratio, "lb_pos": lb_pos}
    cells = {a: {k: {"D": c.get("D"), "separated_worse": bool(c.get("separated_worse"))} for k, c in (((fam or {}).get("pairs") or {}).get(PAIR[a]) or {}).get("cells", {}).items()} for a in RUNLIST}
    floor_cells = {k: {"D": c.get("D")} for k, c in (((fam or {}).get("floor") or {}).get("cells") or {}).items()}
    for dose in C.DOSES:
        T, Bn = C.ARMS[dose]
        dead = any(arms_in[a]["controls_ok"] is False or arms_in[a]["bars"].get("b5") is False for a in (T, Bn))
        if any(arms_in[a]["bars"].get("b3") is None for a in (T, Bn)) and not dead:
            r = {"dose": dose, "suffix": None, "name": "PENDING (family reads: bar 3 undecided on an arm of dose %s)" % dose, "pending": True, "invalid": False, "why": "family reads: bar 3 undecided",      # an unread family must not read as 'no replicated cost'
                 "detail": {}, "ratio_seed0": arms_in[T]["ratio"], "b2_seed0": arms_in[T]["bars"].get("b2"), "b2_both": [arms_in[T]["bars"].get("b2"), arms_in[Bn]["bars"].get("b2")], "replicated": False}
        else:
            r = C.dose_name(dose, {T: arms_in[T], Bn: arms_in[Bn]}, {T: cells[T], Bn: cells[Bn]}, floor_cells)
        out["doses"][dose] = r
    card, why, detail = C.card_name(out["doses"])
    if detail.get("row") == 7:           # the committed lever of the LEVEL row reads the failing cells
        fc = {a: out["bars"][a]["bar2"].get("failing_cells") for a in RUNLIST}
        speed = any("speed" in k for a in RUNLIST for k in (fc[a] or []))
        detail["bar2_failing_cells"] = fc
        detail["failing_cell_is_speed"] = bool(speed)
        detail["next_lever_resolved"] = ("two-regressor target (a speed cell fails)" if speed else
                                         "the vector target on the R1 rollout recipe (--wm-rollout-k 10 7 3) at %s (lead_gap only fails)" % (
                                             ("dose " + detail["lowest_dose_with_response_reached"] + " (lowest dose whose response is reached)") if detail.get("lowest_dose_with_response_reached") else "x9 (no dose reached its response)"))
    out["card_name"], out["card_name_why"], out["card_name_detail"] = card, why, detail
    out["pending_any_dose"] = any(out["doses"][d]["pending"] for d in C.DOSES)
    out["family_cells_beside"] = family_beside(fam)
    out["A3_L2_k15_lead_gap_beside"] = a3_k15_beside(imag)
    out["c0r0bb_s0_bar2_state_beside"] = {"A3_L2_k15_lead_gap_ci_copy_minus_imag": ctl_b2, "worse_than_copy": C.c0r0b_bar2_state(ctl_b2)}
    out["shift_over_own_control_beside"] = {a: shift_of(imag, a) for a in RUNLIST}
    out["required_shift_for_s_over_cstar_0p5_beside"] = {a: C.required_shift((ceil or {}).get(a), S_OF(imag.get(CTL[a]))) for a in RUNLIST}
    out["headway_beside"] = headway_status(hw)
    out["mechanism_prediction_beside"] = mech if mech is not None else "NOT READ (beside/ADAM_SAT_A186.json absent)"
    out["train_log_split_beside"] = split
    s_hi, s_lo = S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0"))
    out["bar4_floor_rule"] = {"rule": "max(0.257, |A4 L2 k5 slope of C0R0Bb_s0 minus C0R0B_s0|), both ADD185 box-2 controls, reused", "card_constant": C.FLOOR_BAR4_CARD, "floor_pair_abs": None if s_hi is None or s_lo is None else abs(s_hi - s_lo),
                              "floor_used": (floors or {}).get(2), "reproduce_value": C.FLOOR_PAIR_REPRODUCE}
    return out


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
    """the arm's A4 L2 k5 slope minus its OWN-seed control's"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    return None if g is None or ref is None else S_OF(g) - S_OF(ref)


def a3_k15_beside(imag):
    """beside: the A3 L2 k15 lead_gap cell (skill and interval of copy minus imagined as read) of the four new runs, the two ADD185 controls and ADD185's V2DB_s0 (card section 1: V2DB_s0 [-123.7, +1.2])"""
    out = {}
    for arm in RUNLIST + CONTROLS + ["V2DB_s0"]:
        g = imag.get(arm)
        c = None if g is None else g["A3"].get(K3_L2_K15)
        out[arm] = None if c is None else {"skill": c.get("skill"), "ci": c.get("ci")}
    return out


def mechanism_summary(path=None):
    """card section 3 mechanism prediction (beside; decides no name): ADAM_SAT_A186.json's mechanism_prediction_beside (predictors.1 sqrt(v) RMS ratio to the own-seed control within 25 percent of sqrt(1 + (52,700 x 1.14988 x W)^2): 2.82 at x9, 1.82 at x3 sqrt(3)); None when absent"""
    path = path or ADAM_SAT_JSON or (OUT + "/beside/ADAM_SAT_A186.json")
    if not os.path.exists(path):
        return None
    m = (J(path).get("mechanism_prediction_beside") or {})
    arms = m.get("arms") or {}
    out = {}
    for a in RUNLIST:
        e = arms.get("A186_" + a)
        out[a] = None if e is None else {"ratio_predictors1": e.get("ratio_predictors1"), "predicted": e.get("predicted"), "within_25pct": e.get("within_25pct"), "own_seed_control": e.get("control_is_own_seed")}
    out["all_met"] = None if any(out[a] is None or out[a]["within_25pct"] is None for a in RUNLIST) else all(out[a]["within_25pct"] for a in RUNLIST)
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
    wf = pj.get("w_factor")
    for a in RUNLIST:
        c, dose = C_[a], DOSE_OF[a]
        c["probe_file_sha_equals_PROBES_A186"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
        c["probe_sha_is_03c9abe3"] = str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX)
        c["probes_json_W_not_placeholder"] = "@@" not in ws[a] and _isnum(_f(ws[a]))
        c["probes_json_W_rule_name"] = pj.get("w_rule") == W_RULE_NAME
        c["probes_json_W_parent"] = bool(pj.get("w_parent_add184") == PARENT_W)
        c["probes_json_W_factor"] = bool(isinstance(wf, dict) and set(wf) == set(FACTORS) and all(_isnum(wf[k]) and abs(wf[k] / FACTORS[k] - 1.0) <= 1e-5 for k in FACTORS))
        c["probes_json_W_equals_dose_card_literal"] = bool(ws[a] == W_CARD[dose])
        c["probes_json_W_equals_factor_x_parent_rounded"] = bool(ws[a] == f"{FACTORS[dose] * float(pj.get('w_parent_add184') or 0):.6g}")
        c["probes_json_W_is_not_ADD184_or_ADD185"] = bool(ws[a] not in (PARENT_W, ADD185_W))
        c["probe_meta_base_sha256_equals_RH_s0"] = bool(lp is not None and lp["meta"].get("base_sha256") == B.RH_SHA)
        c["probe_b_zero_and_form_u_response_direction"] = bool(lp is not None and float(lp["b"]) == 0.0 and lp["meta"].get("probe_form") == "u_response_direction")
        c["probe_norm_equals_build_record"] = bool(lp is not None and u is not None and abs(float(lp["w"].double().norm()) - float(u["norm_w_probe180_U2"])) <= 1e-4 * float(u["norm_w_probe180_U2"]))
        c["probe_sha_equals_ADD180_build_record"] = bool(u is not None and u.get("probe_sha256") == pj["probes"].get(a))
    for d, (a, b) in C.ARMS.items():
        for x in (a, b):
            C_[x]["probes_json_W_one_string_per_dose"] = bool(ws[a] == ws[b])
    for a in RUNLIST:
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


def _diff_only(a, b, flags):
    """argv a and b differ at exactly the value tokens of `flags`"""
    if a is None or b is None:
        return {"pass": None}
    if len(a) != len(b):
        return {"pass": False, "note": "argv length differs"}
    if any(f not in a or f not in b for f in flags):
        return {"pass": False, "note": "a flag is missing"}
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    allowed = sorted(a.index(f) + 1 for f in flags)
    return {"pass": bool(diff == allowed), "differing_indices": diff, "allowed": allowed}


def argv_controls(runs_dir):
    """card section 6 controls on the BOX-2 argv (argv.json, else a RUN_RECORD argv list): per dose the seed twin differs in --seed (0 / 100) and the run dir only; the two doses at seed 0 differ in --w-act-cons (4.34961e-05 / 2.51125e-05) and the run dir only;
    beside, each seed-0 arm against ADD185's pulled V2DB_s0 (--w-act-cons and the run dir only). pass None while a file is absent (the chain's own render control is then the record)."""
    ar = {r: _argv_of(runs_dir, "A186_" + r) for r in RUNLIST}
    out = {}
    for d, (a, b) in C.ARMS.items():
        r = _diff_only(ar[a], ar[b], ["--seed", "--out"])
        if r["pass"]:
            r["pass"] = bool(ar[a][ar[a].index("--seed") + 1] == "0" and ar[b][ar[b].index("--seed") + 1] == "100")
        out["seed_pair_" + d] = r
    st = _diff_only(ar["V2F_s0"], ar["V2E_s0"], ["--w-act-cons", "--out"])
    if st["pass"]:
        st["pass"] = bool(ar["V2E_s0"][ar["V2E_s0"].index("--w-act-cons") + 1] == W_CARD["E"] and ar["V2F_s0"][ar["V2F_s0"].index("--w-act-cons") + 1] == W_CARD["F"])
    out["dose_step"] = st
    ps = [out["seed_pair_E"]["pass"], out["seed_pair_F"]["pass"], out["dose_step"]["pass"]]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    par = _argv_of(runs_dir, "A185B2_V2DB_s0")
    out["vs_ADD185_V2DB_s0_beside"] = {a: _diff_only(ar[a], par, ["--w-act-cons", "--out"]) for a in ("V2E_s0", "V2F_s0")}
    if out["pass"] is None:
        out["note"] = "an argv file is absent: the chain's render control is the record"
    return out


def run_controls(runs_dir, exp):
    C_, ws = {}, {}
    for r in RUNLIST:
        d = f"{runs_dir}/A186_{r}"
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
            e["w_act_cons_equals_dose_factor_x_W_V"] = bool(_isnum(lv.get("w_act_cons")) and abs(float(lv["w_act_cons"]) / float(W_CARD[DOSE_OF[r]]) - 1.0) <= W_TOL)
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
    """the two seeds of one dose carry ONE W (built W of the seed-0 arm over that of the seed-100 arm is 1, relative 1e-9); pass None while a selfcheck is absent"""
    out = {"built_W": ws}
    ps = []
    for d, (a, b) in C.ARMS.items():
        if ws.get(a) is None or ws.get(b) is None:
            out[d] = None
            ps.append(None)
            continue
        ok = bool(_isnum(ws[a]) and _isnum(ws[b]) and ws[a] > 0 and ws[b] > 0 and abs(ws[a] / ws[b] - 1.0) < 1e-9)
        out[d] = ok
        ps.append(ok)
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    return out


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A186_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A186_{r}/imag/RESULT_IMAG_s{SEED('A186_' + r)}.json"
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


def imag_path(r, out_dir=None, a185=None):
    """where the imag result of run r lives: the four new runs under OUT (A186_), ADD185's controls and V2DB_s0 under A185 (A185B2_, read only)"""
    out_dir, a185 = out_dir or OUT, a185 or A185
    if r in RUNLIST:
        return f"{out_dir}/anticopy/A186_{r}/imag/RESULT_IMAG_s{SEED('A186_' + r)}.json"
    return f"{a185}/anticopy/A185B2_{r}/imag/RESULT_IMAG_s{SEED('A185B2_' + r)}.json"


def ceiling_path(r, out_dir=None, a185=None):
    out_dir, a185 = out_dir or OUT, a185 or A185
    if r in RUNLIST:
        return f"{out_dir}/ceiling/A186_{r}/READER_CEILING_L2.json"
    if r in CONTROLS:
        return f"{a185}/ceiling/A185B2_{r}/READER_CEILING_L2.json"
    return f"{out_dir}/ceiling/A157_{r}/READER_CEILING_L2.json"                       # the POD controls' reader ceilings: computed by this card's reads driver


def load_ceilings(out_dir=None, a185=None):
    """c* (lead_gap, level 2): each new run on its OWN extraction, the two ADD185 controls from ADD185's ceilings, the POD C0R0_s0 and C0R0b_s0 (reader controls 0.169 / 0.170); None when absent"""
    return {k: (J(ceiling_path(k, out_dir, a185))["lead_gap"]["reader_ceiling_slope"] if os.path.exists(ceiling_path(k, out_dir, a185)) else None) for k in RUNLIST + CONTROLS + ["C0R0_s0", "C0R0b_s0"]}


def ceiling_control(ceilings, a179_dir=None):
    """c* of the reused POD C0R0_s0 (the reader control) at L2 k5 reproduces ADD179's banked 0.169 (1e-9) and rounds to the card value"""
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


def c0r0b_ceiling_control(ceilings):
    """the POD C0R0b_s0's L2 k5 c* (reader control 0.170) must reproduce ADD184's value to 1e-9 (None while absent)"""
    c = ceilings.get("C0R0b_s0")
    return {"c_star_L2_k5": c, "reference_value_ADD184": CEIL_C0R0B_L2_REF, "pass": (None if c is None else bool(_isnum(c) and abs(c - CEIL_C0R0B_L2_REF) <= 1e-9))}


def reuse_controls(imag):
    """the two reader controls of ADD186 (card section 4): ADD185's floor pair reproduces 0.26269572813650954 and ADD185's V2DB_s0 slope 0.04937208485189093, each to 1e-9, computed from the REUSED files this card reads.
    Also: the two reused controls' reads exist. pass None while an input is absent, False on a mismatch (a swapped or wrong control file moves them)."""
    hi, lo, v = S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0")), S_OF(imag.get("V2DB_s0"))
    fp = None if hi is None or lo is None else abs(hi - lo)
    out = {"floor_pair": {"value": fp, "reference": C.FLOOR_PAIR_REPRODUCE, "pass": None if fp is None else bool(abs(fp - C.FLOOR_PAIR_REPRODUCE) <= 1e-9)},
           "ADD185_V2DB_s0_slope": {"value": v, "reference": C.V2DB_SLOPE_REPRODUCE, "pass": None if v is None else bool(abs(v - C.V2DB_SLOPE_REPRODUCE) <= 1e-9)}}
    ps = [out["floor_pair"]["pass"], out["ADD185_V2DB_s0_slope"]["pass"]]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    return out


def gather_imag(out_dir=None, a185=None):
    imag = {}
    for r in RUNLIST + CONTROLS + ["V2DB_s0"]:
        p = imag_path(r, out_dir, a185)
        imag[r] = J(p) if os.path.exists(p) else None
    return imag


def arm_controls_ok(arm, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c, reuse_c):
    vals = [build_c[arm]["PASS"], run_c[arm]["PASS"] if run_c[arm].get("present") else None, rd_c["r1_copylast_exact_zero_per_arm"][arm], rd_c["r2_c9_zero_offset_all_zero_per_arm"][arm],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["pass"], floor_c[2]["pass"], neg3_c["pass"], wr_c.get(DOSE_OF[arm]), reuse_c["pass"]] + ([False] if argv_c["pass"] is False else [])
    if CTL[arm] == "C0R0Bb_s0":
        vals.append(c0b_c["pass"])
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def _log_rows(path):
    return [json.loads(ln) for ln in io.open(path, encoding="utf-8") if ln.strip()] if os.path.exists(path) else None


def train_split(runs_dir):
    """card section 3 train-log read (beside): first- and last-sixth mean act_cons_par and act_cons_perp of the four new runs and, as the card's reference, ADD185's V2DB_s0 (last-sixth act_cons_par 1.796); the prediction is that act_cons_par falls with the dose, below V2DB_s0's"""
    out = {}
    for lab, name in (("A186_V2E_s0", "V2E_s0"), ("A186_V2Eb_s0", "V2Eb_s0"), ("A186_V2F_s0", "V2F_s0"), ("A186_V2Fb_s0", "V2Fb_s0"), ("A185B2_V2DB_s0", "V2DB_s0")):
        rows = _log_rows(f"{runs_dir}/{lab}/train_log.jsonl")
        if not rows:
            out[name] = None
            continue
        out[name] = {"act_cons_par": C.sixths([x["act_cons_par"] for x in rows if x.get("act_cons_par") is not None]), "act_cons_perp": C.sixths([x["act_cons_perp"] for x in rows if x.get("act_cons_perp") is not None])}
    ref = (out.get("V2DB_s0") or {}).get("act_cons_par") or {}
    out["par_last_sixth_below_V2DB_s0_beside"] = {a: (None if not (out.get(a) or {}).get("act_cons_par", {}).get("read") or not ref.get("read") else bool(out[a]["act_cons_par"]["last_sixth"] < ref["last_sixth"])) for a in RUNLIST}
    return out


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    pf = f"{OUT}/fam/read/acfam_a186/READ_ACFAM.json"
    fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw2_a186/RESULT_HEADWAY.json"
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
    reuse_c = reuse_controls(imag)
    ok = {a: arm_controls_ok(a, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c, reuse_c) for a in RUNLIST}
    mech = mechanism_summary()
    cb = imag.get("C0R0Bb_s0")
    ctl_b2 = None if cb is None else cb["A3"].get(K3_L2_K15, {}).get("ci")
    split = train_split(RUNS)
    floors = dict(floors or {})
    floors[2] = C.bar4_floor(S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0")))          # max(0.257, |floor pair|); the pod floor stays a CONTROL (floor_c) only
    res = decide(imag, ceilings, fam, ok, floors, neg3, hw, mech, split, ctl_b2)
    res.update({"card": "PREREG_V8F_PROOF_ADD186 (frozen) + the readers of ADD185 with AM2 / AM3", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2; headway T1-kin",
                "base": "RH_s0 (one base); box 2: fine-tune seeds 0 (V2E_s0, V2F_s0; control C0R0B_s0) and 100 (V2Eb_s0, V2Fb_s0; control C0R0Bb_s0); controls reused from ADD185, same machine, tree and environment",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "C0R0b_s0_ceiling": c0b_c, "floor_source": floor_c, "neg3_source": neg3_c, "W_equal_per_dose": wr_c, "argv": argv_c, "reuse": reuse_c, "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "headway_file": ph if hw else None, "families_file": pf if fam else None,
                "W_rule": W_RULE_NAME + " (card section 2): E = 9 x 4.8329e-06 = 4.34961e-05, F = 3 sqrt(3) x 4.8329e-06 = 2.51125e-05", "W": {d: float(W_CARD[d]) for d in W_CARD}, "W_V_ADD184": float(PARENT_W),
                "machine_stamp": "box 2 (RTX 4060 8 GB), one machine for the four new runs and the two reused ADD185 controls",
                "limits": "One base, two fine-tune seeds, one machine. The controls are shared by both doses, so the two doses' shifts are not independent. A CARRY is single-base, counted as one of two looks, and PENDING until the RH_s1 / RH_s2 note reads."})
    io.open(f"{OUT}/RESULT_A186.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD186 ACTCONS-V2EF verdict (box-2 arms; generated by assemble_a186.py)", "", "Card-level name: **%s** %s" % (res["card_name"], res["card_name_why"]), "Detail: %s" % json.dumps(res["card_name_detail"], default=str), ""]
    for d in C.DOSES:
        r = res["doses"][d]
        L += ["## Dose %s (%s, W %s): **%s** %s" % (d, C.FACTOR_TEXT[d], W_CARD[d], r["name"], r.get("why") or ""), ""]
        for a in C.ARMS[d]:
            b = res["bars"][a]
            L += ["### %s (level 2, vector target, cell %s, control %s): %s, controls ALL_PASS %s" % (a, b["cell"], b["control"], res["names"][a], ok[a]), ""]
            L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
            L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b.get("bar1"), default=str), "Bar 4 (X - own control vs floor): %s" % json.dumps(b["bar4"], default=str), "Flags beside: %s" % json.dumps(b["flags_beside"]), ""]
    hs = res["headway_beside"]
    L += ["## Beside (decide no name)", "* headway / time-gap (two seeds, LONGITUDINAL distance keeping): %s" % hs["status"] + ("" if hs["pairs"] is None else " " + json.dumps(hs["pairs"], default=str)),
          "* mechanism prediction: %s" % json.dumps(res["mechanism_prediction_beside"], default=str), "* shift over the own control: %s; required for s / c* 0.5: %s" % (json.dumps(res["shift_over_own_control_beside"]), json.dumps(res["required_shift_for_s_over_cstar_0p5_beside"])),
          "* train-log act_cons_par last sixth below ADD185's V2DB_s0: %s" % json.dumps((split or {}).get("par_last_sixth_below_V2DB_s0_beside")), "* A3 L2 k15 lead_gap: %s" % json.dumps(res["A3_L2_k15_lead_gap_beside"], default=str),
          "* bar 4 floor rule: %s" % json.dumps(res["bar4_floor_rule"]), "",
          "Tier stamps: A3/A4 T0; families and headway T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level per pair (read_acfam_a186.py); "
          "headway paired window differences, two-level bootstrap seeds then episodes (headway_read_r2.py, arm seeds {0, 100} against control seeds {0, 100}, spread from the two controls). STRATEGIC family: as ADD185 (read_acfam_a186.py). " + res["limits"]]
    io.open(f"{OUT}/VERDICT_A186.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A186.json", res["card_name"], {d: res["doses"][d]["name"] for d in C.DOSES}, "headway:", hs["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
