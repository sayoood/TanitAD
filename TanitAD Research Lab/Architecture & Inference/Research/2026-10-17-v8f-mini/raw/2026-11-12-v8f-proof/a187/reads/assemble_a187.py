#!/usr/bin/env python3
r"""assemble_a187.py -- ADD187 assembler: card PREREG_V8F_PROOF_ADD187 (frozen) read through ADD186's frozen readers, cells, bars 1-5, floor rule and cost rule (the card wins over any code that disagrees).
Derived from assemble_a186.py (the installed copy); assemble_a180.py is imported as a module for the shared helpers (strip, maxrel, sha_file, a4_label, worse_than_copy_cells, load_floors, load_neg3, the K_* cell keys).
The pure naming rules live in card_a187.py (imported by path): the seven names V2F3-INVALID / COST-REPL / LEVEL / CARRY / OVER / LOW / MIXED, first matching, three-valued.
Three arms, each read against its OWN-seed control (a pod control is never one):
  V2F_s0  (fine-tune seed 0,   ADD186, pseudo seed 9052) vs C0R0B_s0  (ADD185, 9047)      V2Fb_s0 (seed 100, ADD186, 9053) vs C0R0Bb_s0 (ADD185, 9048)      V2Fc_s0 (seed 200, THIS card, 9054) vs C0R0Bc_s0 (THIS card, 9055).
Finished parent files are read, never written: ADD186 under $A187_A186_DIR (default C:/Users/Admin/v8proof_reads_a186; imag, ceilings, RESULT_A186.json for the parents' control verdicts and for x9's failing cells), ADD185 under $A187_A185_DIR.
NO ADD157 extraction is used (those files are gone): the pod controls' ceilings are the finished READER_CEILING_L2.json files of ADD186's folder.
Bar 4 floor = max(0.26270, the largest |A4 L2 k5 difference| among the three control pairs); the cost floor of a family cell is the largest |D| among the three control pairs on that cell (read_acfam_a187.py).
Beside (decides no name; card section 4): all family cells pooled over the three pairs with the per-seed D, the three control pairs' goal-position differences, A3 L2 k15 speed and lead_gap skill per arm against its own control, the three-seed headway read (printed as read ONLY when its controls.ALL_PASS is true).
Writes OUT/RESULT_A187.json and OUT/VERDICT_A187.md. Output dir: $A187_READ_DIR (default C:/Users/Admin/v8proof_reads_a187)."""
import importlib.util, io, json, math, os, sys

sys.dont_write_bytecode = True
V = os.environ.get("A187_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = _load("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py")
_CARD = os.environ.get("A187_CARD_PY") or (HERE + "/card_a187.py" if os.path.exists(HERE + "/card_a187.py") else V + "/a187/reads/card_a187.py")
C = _load("card_a187", _CARD)

OUT = os.environ.get("A187_READ_DIR", "C:/Users/Admin/v8proof_reads_a187")
A186 = os.environ.get("A187_A186_DIR", "C:/Users/Admin/v8proof_reads_a186")                  # ADD186's finished reads: read only
A185 = os.environ.get("A187_A185_DIR", "C:/Users/Admin/v8proof_reads_a185b2")                # ADD185's finished reads (controls C0R0B_s0 / C0R0Bb_s0, V2DB_s0): read only
REUSED = os.environ.get("A187_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")              # ADD157's finished RESULT_A157.json (floors); no extraction is read from it
A179 = os.environ.get("A187_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
RUNS = os.environ.get("A187_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("A187_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("A187_PROBES_JSON", V + "/a187/code/PROBES_A187.json")
ARMS = list(C.ARMS)                                                    # V2F_s0, V2Fb_s0, V2Fc_s0
PARENT_ARMS = ["V2F_s0", "V2Fb_s0"]                                    # ADD186's arms (finished)
NEW_ARM, NEW_CTL = "V2Fc_s0", "C0R0Bc_s0"                              # this card's two runs
CONTROLS = ["C0R0B_s0", "C0R0Bb_s0", "C0R0Bc_s0"]
CTL = dict(C.CONTROL_OF)
PAIR = {"V2F_s0": "V2F-C0R0B", "V2Fb_s0": "V2Fb-C0R0Bb", "V2Fc_s0": "V2Fc-C0R0Bc"}          # family pair of each arm (read_acfam_a187.py)
CTL_PAIRS = ["CTL C0R0Bb-C0R0B", "CTL C0R0Bc-C0R0B", "CTL C0R0Bc-C0R0Bb"]
LABEL = {"V2F_s0": "A186_V2F_s0", "V2Fb_s0": "A186_V2Fb_s0", "V2Fc_s0": "A187_V2Fc_s0", "C0R0Bc_s0": "A187_C0R0Bc_s0", "C0R0B_s0": "A185B2_C0R0B_s0", "C0R0Bb_s0": "A185B2_C0R0Bb_s0", "V2DB_s0": "A185B2_V2DB_s0"}
PSEUDO_SEED = {"A186_V2F_s0": 9052, "A186_V2Fb_s0": 9053, "A187_V2Fc_s0": 9054, "A187_C0R0Bc_s0": 9055, "A185B2_C0R0B_s0": 9047, "A185B2_C0R0Bb_s0": 9048, "A185B2_V2DB_s0": 9042, "A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}
SEED = lambda label: PSEUDO_SEED[label]                               # noqa: E731
W_PARENT = "4.8329e-06"                                               # ADD184's W_V
W_CARD = "2.51125e-05"                                                # 3 sqrt(3) x W_PARENT, 6 significant figures (card section 1)
assert f"{3.0 * math.sqrt(3.0) * float(W_PARENT):.6g}" == W_CARD
W_RULE_NAME = "x9_and_3sqrt3_of_add184"
ADD185_W = "1.44987e-05"
W_TOL = 1e-4
W_NORM = 12.408699989318848                                           # |w| of PROBE180_U2_RH_s0.pt
PROBE_SHA_PREFIX = "03c9abe3"
K2 = B.K_A4_L2
K3_L1, K3_L2 = B.K_A3_L1GAP, B.K_A3_L2GAP
K3_L2_K15_GAP, K3_L2_K15_SPEED = "L2|k15|lead_gap", "L2|k15|speed"
RATIO_BAND = B.RATIO_BAND
CEIL_C0R0B_L2_REF = 0.17027958614785915      # RESULT_A184.json controls/C0R0b_s0_ceiling
CEIL_CARD_L2 = B.CEIL_CARD[2]
J = B.J
SEED_OF = C.FINETUNE_SEED


def S_OF(R, k=K2):
    return None if R is None else R["A4"][k]["slope"]


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _dir_of(r):
    """the folder that holds run r's finished reads: ADD186 (V2F_s0, V2Fb_s0), this card (V2Fc_s0, C0R0Bc_s0), ADD185 (C0R0B_s0, C0R0Bb_s0, V2DB_s0)"""
    lab = LABEL[r]
    return A186 if lab.startswith("A186_") else (OUT if lab.startswith("A187_") else A185)


def imag_path(r):
    lab = LABEL[r]
    return f"{_dir_of(r)}/anticopy/{lab}/imag/RESULT_IMAG_s{SEED(lab)}.json"


def ceiling_path(r):
    if r in ("C0R0_s0", "C0R0b_s0"):
        return f"{A186}/ceiling/A157_{r}/READER_CEILING_L2.json"                    # the POD controls' finished ceilings, ADD186's folder
    return f"{_dir_of(r)}/ceiling/{LABEL[r]}/READER_CEILING_L2.json"


# ---------------------------------------------------------------- decision (pure)
def bars_of(arm, imag, ceil, fam, floor, neg3):
    """bars 1-5 of one arm against its OWN-seed control; returns (detail dict, bars {"b1".."b5"}, s, ratio, lb_pos)"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    have = g is not None and ref is not None
    d = {"control": CTL[arm], "family_pair": PAIR[arm], "finetune_seed": SEED_OF[arm], "complete_inputs": have, "level": 2, "cell": K2}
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
        d["bar2"] = {"pass": None, "failing_cells": None}
    d4 = None if s_x is None or s_c is None else s_x - s_c
    b["b4"] = None if d4 is None or floor is None else bool(d4 > floor)
    d["bar4"] = {"diff_X_minus_control": d4, "floor": floor, "pass": b["b4"]}
    pr = (((fam or {}).get("bar3") or {}).get("ADD187") or {}).get("pairs", {}).get(PAIR[arm])
    st = None if pr is None else pr["bar3"]
    b["b3"] = False if st == "FAIL" else (True if st == "PASS" else None)
    d["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": b["b3"]}
    drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
    b["b5"] = None if drop is None else bool(drop > B.NEG3_FLOOR_BAR5)
    d["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": B.NEG3_FLOOR_BAR5, "pass": b["b5"]}
    return d, b, s_x, ratio, lb_pos


def cells_of_arm(fam, arm):
    """the card-name input of one arm: {"complete": bool, "worse": [cells separated worse in the arm's own-seed pair]}; complete = all four families of the pair were read (read_acfam_a187.py)"""
    pr = (((fam or {}).get("bar3") or {}).get("ADD187") or {}).get("pairs", {}).get(PAIR[arm])
    if not pr:
        return {"complete": False, "worse": []}
    cells = (((fam or {}).get("pairs") or {}).get(PAIR[arm]) or {}).get("cells") or {}
    worse = sorted(k for k, c in cells.items() if c.get("separated_worse")) or list(pr.get("separated_worse_cells") or [])
    return {"complete": bool(pr.get("complete")), "worse": worse}


def headway_status(hw):
    """the three-seed headway read, carried BESIDE (decides no name): 'read' ONLY when controls.ALL_PASS is True; else 'NOT READ (control failed: <name>)' naming the first failing control; a file without a controls block, or without ALL_PASS, is NOT READ too."""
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


def x9_of(r186):
    """ADD186's x9 outcome for the LEVEL lever of rows 6 and 7: {"b2": [V2E_s0, V2Eb_s0], "failing_cells": {arm: [...]}} from RESULT_A186.json; None while the file is absent"""
    if not isinstance(r186, dict) or not isinstance(r186.get("bars"), dict):
        return None
    out = {"b2": [], "failing_cells": {}}
    for a in ("V2E_s0", "V2Eb_s0"):
        b2 = ((r186["bars"].get(a) or {}).get("bar2") or {})
        out["b2"].append(b2.get("pass"))
        out["failing_cells"][a] = b2.get("failing_cells")
    return out


def decide(imag, ceil, fam, controls_ok, floor, neg3, r186=None, hw=None, pooled=None, ctl_b2=None):
    """pure: per-arm bars, the card name (card_a187.card_name) and the beside items. controls_ok: {arm: True / False / None}; floor: the bar 4 floor (None while a control slope is unread)."""
    out = {"bars": {}, "floor": floor}
    arms_in, cells_in = {}, {}
    for arm in ARMS:
        d, b, s_x, ratio, lb_pos = bars_of(arm, imag, ceil, fam, floor, neg3)
        d["flags_beside"] = {"wrong_sign": bool(s_x is not None and s_x < 0), "over_1p5": bool(ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]), "s_over_cstar": ratio}
        out["bars"][arm] = d
        arms_in[arm] = {"bars": b, "controls_ok": (controls_ok or {}).get(arm), "ratio": ratio, "s": s_x}
        cells_in[arm] = cells_of_arm(fam, arm)
    own_failing = {a: out["bars"][a]["bar2"].get("failing_cells") for a in ARMS}
    name, why, detail = C.card_name(arms_in, cells_in, own_failing, x9_of(r186))
    out["card_name"], out["card_name_why"], out["card_name_detail"] = name, why, detail
    out["arm_inputs"] = {a: {"bars": arms_in[a]["bars"], "controls_ok": arms_in[a]["controls_ok"], "ratio": arms_in[a]["ratio"], "cells": cells_in[a]} for a in ARMS}
    out["pending"] = name.startswith("PENDING")
    out["family_cells_beside"] = family_beside(fam)
    out["single_seed_costs_beside"] = single_costs_beside(fam, cells_in)
    out["pooled_family_cells_beside"] = pooled_beside(pooled)
    out["control_pairs_goal_position_beside"] = goal_position_beside(fam)
    out["A3_L2_k15_skill_beside"] = a3_k15_beside(imag)
    out["c0r0bc_s0_bar2_state_beside"] = {"A3_L2_k15_lead_gap_ci_copy_minus_imag": ctl_b2, "worse_than_copy": C.c0r0b_bar2_state(ctl_b2)}
    out["shift_over_own_control_beside"] = {a: shift_of(imag, a) for a in ARMS}
    out["required_shift_for_s_over_cstar_0p5_beside"] = {a: C.required_shift((ceil or {}).get(a), S_OF(imag.get(CTL[a]))) for a in ARMS}
    out["headway_beside"] = headway_status(hw)
    slopes = {c: S_OF(imag.get(c)) for c in CONTROLS}
    out["bar4_floor_rule"] = {"rule": "max(0.26270, the largest |A4 L2 k5 slope difference| among the three control pairs), ADD185's C0R0B_s0 / C0R0Bb_s0 and this card's C0R0Bc_s0", "card_constant": C.FLOOR_BAR4_CARD,
                              "control_slopes": slopes, "floor_used": floor, "floor_pair_reproduce_value": C.FLOOR_PAIR_REPRODUCE}
    return out


def family_beside(fam):
    """each arm's family cells beside the cost floor (the largest |D| among the three control pairs): every cell with the floor's |D| and whether |D| is within it; a floor cell that was not read counts as OUTSIDE"""
    out = {}
    fl = ((fam or {}).get("floor") or {}).get("cells") or {}
    for arm in ARMS:
        cells = (((fam or {}).get("pairs") or {}).get(PAIR[arm]) or {}).get("cells")
        if cells is None:
            out[arm] = None
            continue
        rows = []
        for k, c in cells.items():
            f = fl.get(k)
            fd = None if f is None else f.get("max_abs_D", abs(f["D"]) if f.get("D") is not None else None)
            within = None if fd is None or c.get("D") is None else bool(abs(c["D"]) <= fd)
            rows.append({"cell": k, "D": c.get("D"), "interval": c.get("interval"), "separated_worse": bool(c.get("separated_worse")), "floor_max_abs_D": fd, "abs_D_within_floor": bool(within), "floor_cell_read": f is not None})
        out[arm] = {"n_cells": len(rows), "separated_worse": [r for r in rows if r["separated_worse"]], "n_abs_D_within_floor": sum(1 for r in rows if r["abs_D_within_floor"]),
                    "control_pairs_read": ((fam or {}).get("floor") or {}).get("control_pairs_read"), "floor_complete": ((fam or {}).get("floor") or {}).get("complete")}
    return out


def single_costs_beside(fam, cells_in):
    """card section 3 closing sentence: every single-seed cost is listed beside a CARRY. Per arm: the cells separated worse in that pair only, with D and the floor's |D|"""
    sc = C.single_costs(cells_in)
    fl = ((fam or {}).get("floor") or {}).get("cells") or {}
    out = {}
    for a in ARMS:
        cells = (((fam or {}).get("pairs") or {}).get(PAIR[a]) or {}).get("cells") or {}
        out[a] = [{"cell": k, "D": (cells.get(k) or {}).get("D"), "interval": (cells.get(k) or {}).get("interval"), "floor_max_abs_D": (fl.get(k) or {}).get("max_abs_D")} for k in sc[a]]
    return out


def pooled_beside(pooled):
    """card section 4: all family cells pooled over the three pairs (paired episode-cluster bootstrap B 2,000) with the per-seed D of each; the status when the pooled read was not made"""
    if not pooled:
        return {"status": "NOT READ (no pooled block in READ_ACFAM.json)", "cells": None}
    return {"status": pooled.get("status"), "reason": pooled.get("reason"), "n_cells": pooled.get("n_cells"), "n_separated_worse": pooled.get("n_separated_worse"), "family_status": pooled.get("family_status"), "seed_meaning": pooled.get("seed_meaning"),
            "estimators": pooled.get("estimators"), "note": pooled.get("note"),
            "cells": {k: {"D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "separated_worse": c.get("separated_worse"), "module_verdict": c.get("module_verdict")} for k, c in (pooled.get("cells") or {}).items()}}


def goal_position_beside(fam):
    """card section 4: the three control pairs' goal-position (STRATEGIC pos) differences, so the strategic seed noise is read from three controls"""
    out = {}
    for nm in CTL_PAIRS:
        cells = (((fam or {}).get("pairs") or {}).get(nm) or {}).get("cells")
        if cells is None:
            out[nm] = None
            continue
        out[nm] = {k: {"D": c.get("D"), "interval": c.get("interval")} for k, c in cells.items() if k.startswith("STRATEGIC:pos_")}
    return out


def shift_of(imag, arm):
    """the arm's A4 L2 k5 slope minus its OWN-seed control's"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    return None if g is None or ref is None else S_OF(g) - S_OF(ref)


def a3_k15_beside(imag):
    """card section 4: A3 L2 k15 speed and lead_gap skill per arm against its own control (skill, interval of copy minus imagined, and the arm's skill minus its control's)"""
    out = {}
    for arm in ARMS:
        g, ref = imag.get(arm), imag.get(CTL[arm])
        row = {"control": CTL[arm]}
        for nm, k in (("lead_gap", K3_L2_K15_GAP), ("speed", K3_L2_K15_SPEED)):
            a = None if g is None else g["A3"].get(k)
            r = None if ref is None else ref["A3"].get(k)
            row[nm] = {"arm_skill": None if a is None else a.get("skill"), "arm_ci": None if a is None else a.get("ci"), "control_skill": None if r is None else r.get("skill"), "control_ci": None if r is None else r.get("ci"),
                       "skill_minus_control": None if a is None or r is None else a.get("skill") - r.get("skill")}
        out[arm] = row
    return out


# ---------------------------------------------------------------- controls
def load_probe(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def build_controls(probe_dir=None, probes_json=None):
    """the build controls of the NEW arm V2Fc_s0 (probe file, W literal, PROBES_A187.json). ADD186's two arms carry their own verdicts in RESULT_A186.json."""
    probe_dir = probe_dir or PROBE_DIR
    probes_json = probes_json or PROBES_JSON
    pj = J(probes_json)
    pf = f"{probe_dir}/PROBE180_U2_RH_s0.pt"
    exist = os.path.exists(pf)
    lp = load_probe(pf) if exist else None
    up = f"{probe_dir}/U2PROBE180_s0.json"
    u = J(up) if os.path.exists(up) else None
    a = NEW_ARM
    w = str(pj.get("w", {}).get(a))
    wf = pj.get("w_factor")
    c = {}
    c["probe_file_sha_equals_PROBES_A187"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
    c["probe_sha_is_03c9abe3"] = str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX)
    c["probes_json_W_not_placeholder"] = "@@" not in w and _isnum(_f(w))
    c["probes_json_W_equals_card_literal"] = bool(w == W_CARD)
    c["probes_json_W_equals_factor_x_parent_rounded"] = bool(w == f"{3.0 * math.sqrt(3.0) * float(pj.get('w_parent_add184') or 0):.6g}")
    c["probes_json_W_parent"] = bool(pj.get("w_parent_add184") == W_PARENT)
    c["probes_json_W_is_not_ADD184_or_ADD185"] = bool(w not in (W_PARENT, ADD185_W))
    c["probes_json_W_factor_F"] = bool(isinstance(wf, dict) and _isnum(wf.get("F")) and abs(wf["F"] / (3.0 * math.sqrt(3.0)) - 1.0) <= 1e-5)
    c["probe_meta_base_sha256_equals_RH_s0"] = bool(lp is not None and lp["meta"].get("base_sha256") == B.RH_SHA)
    c["probe_b_zero_and_form_u_response_direction"] = bool(lp is not None and float(lp["b"]) == 0.0 and lp["meta"].get("probe_form") == "u_response_direction")
    c["probe_norm_equals_build_record"] = bool(lp is not None and u is not None and abs(float(lp["w"].double().norm()) - float(u["norm_w_probe180_U2"])) <= 1e-4 * float(u["norm_w_probe180_U2"]))
    c["probe_sha_equals_ADD180_build_record"] = bool(u is not None and u.get("probe_sha256") == pj["probes"].get(a))
    c["PASS"] = all(v is True for k, v in c.items() if k != "PASS")
    return c, {"sha": pj["probes"].get(a), "W": _f(w)}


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
    """card section 5 argv difference audit on the BOX-2 argv (argv.json, else a RUN_RECORD argv list): each new run differs from its parent in --seed (200) and the run dir (--out) and NOTHING else:
    V2Fc_s0 against ADD186's V2F_s0 and V2Fb_s0, C0R0Bc_s0 against ADD185's C0R0B_s0 and C0R0Bb_s0. pass None while a file is absent (the chain's own render control is then the record)."""
    av = {r: _argv_of(runs_dir, LABEL[r]) for r in ("V2F_s0", "V2Fb_s0", "V2Fc_s0", "C0R0B_s0", "C0R0Bb_s0", "C0R0Bc_s0")}
    out = {}
    for new, olds in (("V2Fc_s0", ("V2F_s0", "V2Fb_s0")), ("C0R0Bc_s0", ("C0R0B_s0", "C0R0Bb_s0"))):
        for old in olds:
            r = _diff_only(av[new], av[old], ["--seed", "--out"])
            out[f"{new}_vs_{old}"] = r
        if av[new] is not None and "--seed" in av[new]:
            out[f"{new}_vs_{olds[0]}"]["seed_value"] = av[new][av[new].index("--seed") + 1]
            if out[f"{new}_vs_{olds[0]}"]["pass"]:
                out[f"{new}_vs_{olds[0]}"]["pass"] = bool(av[new][av[new].index("--seed") + 1] == "200")
    ps = [v["pass"] for v in out.values()]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    if out["pass"] is None:
        out["note"] = "an argv file is absent: the chain's render control is the record"
    return out


def _bound(new_dir, par_dir):
    """the new run's PASS.json binds the same tree and cache as its parent's: tree_manifest_sha256, tree_key_shas, cache_manifest_sha256 equal (None while a file is absent)"""
    pn, pp = f"{new_dir}/PASS.json", f"{par_dir}/PASS.json"
    if not (os.path.exists(pn) and os.path.exists(pp)):
        return None
    a, b = J(pn), J(pp)
    return bool(all(a.get(k) is not None and a.get(k) == b.get(k) for k in ("tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256")))


def run_controls(runs_dir, exp):
    """the trainer records of the NEW arm V2Fc_s0 (as ADD186's list, W of the card) and of the NEW control C0R0Bc_s0 (record, no act_cons lever, same init, tree and cache as ADD185's C0R0B_s0)"""
    out = {}
    r = NEW_ARM
    d = f"{runs_dir}/{LABEL[r]}"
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
        e["PASS_binds_tree_and_cache_equal_to_ADD186_V2F_s0"] = _bound(d, f"{runs_dir}/{LABEL['V2F_s0']}")
        e["init_step0_equals_RH"] = bool(ini["sha256"] == B.RH_SHA and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
        e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
        rows = [json.loads(ln) for ln in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if ln.strip()]
        want_sha, want_w = exp.get("sha"), exp.get("W")
        e["w_act_cons_equals_PROBES_W"] = bool(_isnum(want_w) and lv.get("w_act_cons") == want_w)
        e["w_act_cons_equals_card_table"] = bool(_isnum(lv.get("w_act_cons")) and abs(float(lv["w_act_cons"]) / float(W_CARD) - 1.0) <= W_TOL)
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
        vals = [v for k, v in e.items() if k not in ("present", "PASS")]
        e["PASS"] = False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)
    out[r] = e
    r = NEW_CTL
    d = f"{runs_dir}/{LABEL[r]}"
    e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json"))}
    if e["present"]:
        sc = J(f"{d}/selfcheck.json")
        lv = sc.get("levers") or {}
        ini = lv.get("init_ckpt") or {}
        pas = J(f"{d}/PASS.json")
        rr = J(f"{d}/RUN_RECORD.json")
        e["selfcheck_declared_vs_built_PASS"] = sc.get("declared_vs_built") == "PASS" and (sc.get("live") or {}).get("pass") is True
        e["PASS_json_pass"] = pas.get("PASS") is True and pas.get("run") == r
        e["run_record_argv_equals_PASS"] = rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r
        e["PASS_binds_tree_and_cache_equal_to_ADD185_C0R0B_s0"] = _bound(d, f"{runs_dir}/{LABEL['C0R0B_s0']}")
        e["init_step0_equals_RH"] = bool(ini.get("sha256") == B.RH_SHA and ini.get("n_mismatch_after_load") == 0 and ini.get("applied") is True)
        e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
        e["no_act_cons_lever_is_zero_or_absent"] = bool(lv.get("w_act_cons", 0.0) in (0, 0.0, None))
        vals = [v for k, v in e.items() if k not in ("present", "PASS")]
        e["PASS"] = False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)
    out[r] = e
    return out


def reader_controls(out_dir=None, a186=None):
    """r1 (copy-last exact zero) and c9 (zero offset) of the two NEW runs, under OUT; r3 (RH_s0 re-read, ADD186's finished file) against ADD155"""
    out_dir, a186 = out_dir or OUT, a186 or A186
    R = {}
    r1, c9 = {}, {}
    for r in (NEW_ARM, NEW_CTL):
        lab = LABEL[r]
        p = f"{out_dir}/anticopy_r1/{lab}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = imag_path(r)
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_run"] = r1
    R["r2_c9_zero_offset_all_zero_per_run"] = c9
    p3 = f"{a186}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = B.maxrel(B.strip(J(p3)), B.strip(J(ADD155)))
        R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result (ADD186's folder) or ADD155 reference absent"}
    return R


def load_ceilings():
    """c* (lead_gap, level 2): V2F_s0 / V2Fb_s0 from ADD186's ceilings, V2Fc_s0 and C0R0Bc_s0 from this card's, C0R0B_s0 / C0R0Bb_s0 from ADD185's, the POD C0R0_s0 and C0R0b_s0 (reader controls 0.169 / 0.170) from ADD186's folder; None when absent"""
    return {k: (J(ceiling_path(k))["lead_gap"]["reader_ceiling_slope"] if os.path.exists(ceiling_path(k)) else None) for k in ARMS + CONTROLS + ["C0R0_s0", "C0R0b_s0"]}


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
    """the two reader controls of ADD186 (card ADD187 section 5): ADD185's floor pair reproduces 0.26269572813650954 and ADD185's V2DB_s0 slope 0.04937208485189093, each to 1e-9, from the REUSED files this card reads.
    pass None while an input is absent, False on a mismatch (a swapped or wrong control file moves them)."""
    hi, lo, v = S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0")), S_OF(imag.get("V2DB_s0"))
    fp = None if hi is None or lo is None else abs(hi - lo)
    out = {"floor_pair": {"value": fp, "reference": C.FLOOR_PAIR_REPRODUCE, "pass": None if fp is None else bool(abs(fp - C.FLOOR_PAIR_REPRODUCE) <= 1e-9)},
           "ADD185_V2DB_s0_slope": {"value": v, "reference": C.V2DB_SLOPE_REPRODUCE, "pass": None if v is None else bool(abs(v - C.V2DB_SLOPE_REPRODUCE) <= 1e-9)}}
    ps = [out["floor_pair"]["pass"], out["ADD185_V2DB_s0_slope"]["pass"]]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    return out


def gather_imag():
    imag = {}
    for r in ARMS + ["C0R0B_s0", "C0R0Bb_s0", "C0R0Bc_s0", "V2DB_s0"]:
        p = imag_path(r)
        imag[r] = J(p) if os.path.exists(p) else None
    return imag


def parent_controls_ok(r186):
    """ADD186's control verdict of its two arms (RESULT_A186.json controls.ALL_PASS_per_arm): True / False, None while the file or the key is absent"""
    m = (((r186 or {}).get("controls") or {}).get("ALL_PASS_per_arm") or {}) if isinstance(r186, dict) else {}
    return {a: (m.get(a) if isinstance(m.get(a), bool) else None) for a in PARENT_ARMS}


def new_arm_controls_ok(build_c, run_c, rd_c, ceil_c, c0b_c, floor_c, neg3_c, argv_c, reuse_c, ceilings):
    """the three-valued control verdict of the pair of the NEW arm: its build and trainer record, its control's trainer record, the readers on both new runs (r1, c9, c* of each), r3, the pod c* controls, the floors, NEG3, the argv audit, the reproductions"""
    vals = [build_c.get("PASS"), run_c[NEW_ARM].get("PASS") if run_c[NEW_ARM].get("present") else None, run_c[NEW_CTL].get("PASS") if run_c[NEW_CTL].get("present") else None,
            rd_c["r1_copylast_exact_zero_per_run"][NEW_ARM], rd_c["r1_copylast_exact_zero_per_run"][NEW_CTL], rd_c["r2_c9_zero_offset_all_zero_per_run"][NEW_ARM], rd_c["r2_c9_zero_offset_all_zero_per_run"][NEW_CTL],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["pass"], c0b_c["pass"], floor_c[2]["pass"], neg3_c["pass"], argv_c["pass"], reuse_c["pass"],
            None if ceilings.get(NEW_CTL) is None else True]
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    pf = f"{OUT}/fam/read/acfam_a187/READ_ACFAM.json"
    fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw3_a187/RESULT_HEADWAY.json"
    hw = J(ph) if os.path.exists(ph) else None
    p186 = f"{A186}/RESULT_A186.json"
    r186 = J(p186) if os.path.exists(p186) else None
    floors, floor_c = B.load_floors(REUSED)
    neg3, neg3_c = B.load_neg3(A179, REUSED)
    try:
        build_c, exp = build_controls()
    except Exception as ex:                                              # a build input that cannot be read is a failed control, never a silent pass
        build_c, exp = {"PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:300])}, {}
    run_c = run_controls(RUNS, exp) if exp else {NEW_ARM: {"present": False}, NEW_CTL: {"present": False}}
    rd_c = reader_controls()
    ceil_c = ceiling_control(ceilings)
    c0b_c = c0r0b_ceiling_control(ceilings)
    argv_c = argv_controls(RUNS)
    reuse_c = reuse_controls(imag)
    ok = dict(parent_controls_ok(r186))
    ok[NEW_ARM] = new_arm_controls_ok(build_c, run_c, rd_c, ceil_c, c0b_c, floor_c, neg3_c, argv_c, reuse_c, ceilings)
    cb = imag.get("C0R0Bc_s0")
    ctl_b2 = None if cb is None else cb["A3"].get(K3_L2_K15_GAP, {}).get("ci")
    slopes = {c: S_OF(imag.get(c)) for c in CONTROLS}
    floor = C.bar4_floor(slopes)          # max(0.26270, the largest |difference| among the three control pairs); the pod floor stays a CONTROL (floor_c) only
    pooled = (fam or {}).get("pooled")
    res = decide(imag, ceilings, fam, ok, floor, neg3, r186, hw, pooled, ctl_b2)
    res.update({"card": "PREREG_V8F_PROOF_ADD187 (frozen) + the readers of ADD186 / ADD185 with AM2 / AM3", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2; headway T1-kin",
                "base": "RH_s0 (one base); box 2: fine-tune seeds 0 (V2F_s0, control C0R0B_s0), 100 (V2Fb_s0, C0R0Bb_s0) and 200 (V2Fc_s0, C0R0Bc_s0); same machine, tree and environment",
                "controls": {"build_V2Fc_s0": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "C0R0b_s0_ceiling": c0b_c, "floor_source": floor_c, "neg3_source": neg3_c, "argv": argv_c, "reuse": reuse_c, "ADD186_arms_ALL_PASS": parent_controls_ok(r186),
                             "ADD186_result_file": p186 if r186 else None, "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "headway_file": ph if hw else None, "families_file": pf if fam else None, "W": float(W_CARD), "W_V_ADD184": float(W_PARENT),
                "machine_stamp": "box 2 (RTX 4060 8 GB), one machine for the three arms and the three controls",
                "limits": "One base, three fine-tune seeds, one machine. A CARRY is single-base and one of two doses looked at: it stays PENDING until the RH_s1 / RH_s2 note reads, and every single-seed cost is listed beside it. The pooled interval answers 'another draw of episodes', not 'another training run'."})
    io.open(f"{OUT}/RESULT_A187.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = verdict_lines(res, ok, fam)
    io.open(f"{OUT}/VERDICT_A187.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A187.json", res["card_name"], "headway:", res["headway_beside"]["status"])
    return 0


def verdict_lines(res, ok, fam):
    det = res["card_name_detail"]
    L = ["# ADD187 V2F3 verdict (third fine-tune seed of the x3 sqrt(3) dose, box 2; generated by assemble_a187.py)", "",
         "Card name: **%s** %s" % (res["card_name"], res["card_name_why"]), "Row %s; committed next lever: %s" % (det.get("row"), det.get("next_lever")), "Resolved lever: %s" % det.get("next_lever_resolved"), "Row states (True / False / None): %s" % json.dumps(det.get("rows_state")),
         "Tallies: %s" % json.dumps(det.get("tallies"), default=str), ""]
    if res["card_name_detail"].get("row") == 4:
        L += ["**A CARRY here is single-base and one of two doses looked at. It stays PENDING until the RH_s1 / RH_s2 note reads, and every single-seed cost is listed beside it (below).**", ""]
    for a in ARMS:
        b = res["bars"][a]
        L += ["## %s (fine-tune seed %s, level 2, vector target, cell %s, control %s): controls ALL_PASS %s" % (a, b["finetune_seed"], b["cell"], b["control"], ok.get(a)), ""]
        L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
        L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b.get("bar1"), default=str), "Bar 2 failing cells: %s" % json.dumps((b.get("bar2") or {}).get("failing_cells")), "Bar 4 (X - own control vs floor): %s" % json.dumps(b["bar4"], default=str),
              "Flags beside: %s" % json.dumps(b["flags_beside"]), ""]
    L += ["## Every cell separated worse than its own-seed control (the four families, STRATEGIC included; the cost floor is the largest |D| among the three control pairs)", ""]
    fb = res["family_cells_beside"]
    for a in ARMS:
        x = fb.get(a)
        if x is None:
            L.append("* %s (%s): NOT READ (no pair block in READ_ACFAM.json)" % (a, PAIR[a]))
            continue
        L.append("* %s (%s): %d of %d cells separated worse; control pairs read %s, floor complete %s" % (a, PAIR[a], len(x["separated_worse"]), x["n_cells"], x.get("control_pairs_read"), x.get("floor_complete")))
        for r in x["separated_worse"]:
            L.append("    - %s D %s interval %s; floor |D| %s; inside floor %s" % (r["cell"], r["D"], r["interval"], r["floor_max_abs_D"], r["abs_D_within_floor"]))
    bp = ((fam or {}).get("bar3") or {}).get("ADD187", {}).get("pairs", {})
    L += ["", "Family status per pair (READ / NOT-READ): " + json.dumps({PAIR[a]: (bp.get(PAIR[a]) or {}).get("family_status") for a in ARMS}), ""]
    L += ["## Beside (decide no name)", "* single-seed costs per arm (cells separated worse in that pair only): %s" % json.dumps(res["single_seed_costs_beside"], default=str),
          "* pooled family cells (three pairs, paired episode-cluster bootstrap B 2,000): %s" % json.dumps({k: v for k, v in res["pooled_family_cells_beside"].items() if k != "cells"}, default=str)]
    pc = res["pooled_family_cells_beside"].get("cells") or {}
    for k, c in pc.items():
        L.append("    - %s D %s interval %s per seed %s%s" % (k, c.get("D"), c.get("interval"), c.get("per_seed"), " (separated worse)" if c.get("separated_worse") else ""))
    L += ["* control pairs, goal-position differences (strategic seed noise): %s" % json.dumps(res["control_pairs_goal_position_beside"], default=str),
          "* A3 L2 k15 speed and lead_gap skill per arm against its own control: %s" % json.dumps(res["A3_L2_k15_skill_beside"], default=str),
          "* distance keeping (LONGITUDINAL headway / time-gap, three seeds): %s" % res["headway_beside"]["status"] + ("" if res["headway_beside"]["pairs"] is None else " " + json.dumps(res["headway_beside"]["pairs"], default=str)),
          "* shift over the own control: %s; required for s / c* 0.5: %s" % (json.dumps(res["shift_over_own_control_beside"]), json.dumps(res["required_shift_for_s_over_cstar_0p5_beside"])),
          "* bar 4 floor rule: %s" % json.dumps(res["bar4_floor_rule"]), "",
          "Tier stamps: A3/A4 T0; families and headway T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level per own-seed pair (read_acfam_a187.py); "
          "pooled cells: the same engines on three pairs; headway paired window differences, two-level bootstrap seeds then episodes (headway_read_r2.py, arm seeds {0, 100, 200} against control seeds {0, 100, 200}, spread from the three controls). " + res["limits"]]
    return L


if __name__ == "__main__":
    sys.exit(main())
