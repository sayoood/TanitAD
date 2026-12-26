#!/usr/bin/env python3
r"""assemble_a184.py -- ADD184 (ACTCONS-V2) assembler, card PREREG_V8F_PROOF_ADD184 sections 5 and 6. Derived from assemble_a182.py (not edited; assemble_a180.py is imported as a module for the shared helpers
strip, maxrel, sha_file, a3_label, a4_label, worse_than_copy_cells, load_floors, load_neg3, the K_* cell keys). The pure naming rules live in card_a184.py (imported by path, never copied here).
Two arms, BOTH level 2 (cell L2 k5), the VECTOR target, ONE W (W_V, rule rho): V2T_s0 (fine-tune seed 0, pseudo seed 9040) and V2Tb_s0 (fine-tune seed 100, pseudo seed 9041).
Each arm is read against its OWN-seed control: V2T_s0 - C0R0_s0 (family pair V2T-C0R0) and V2Tb_s0 - C0R0b_s0 (family pair V2Tb-C0R0b). Floor pair beside: C0R0b_s0 - C0R0_s0.
Coordinator decisions applied: Q3 rule = rho (W_V = 4.8329e-06 = 5.55723e-06 / median rho of RHO_A184.json); a slope whose lower bound is <= 0 FAILS bar 1 (FAIL-RESPONSE, -WRONG-SIGN when s < 0)
instead of UNCLASSIFIED; a floor cell that the floor pair did not read counts as OUTSIDE the floor; a replicated cost = the same cell separated worse in BOTH pairs.
Inputs (OUT = $A184_READ_DIR or C:/Users/Admin/v8proof_reads_a184): anticopy/A184_<RUN>/imag/RESULT_IMAG_s<P>.json, anticopy_r1/A184_<RUN>/R1_RESULT.json, anticopy/r3/imag/RESULT_IMAG_s9008.json,
  ceiling/A184_<RUN>/READER_CEILING_L2.json, ceiling/A157_C0R0_s0/ and ceiling/A157_C0R0b_s0/READER_CEILING_L2.json, fam/read/acfam_a184/READ_ACFAM.json, fam/read/hw_a184/RESULT_HEADWAY.json (beside),
  beside/OWN_PROBE_READ_A184.json, beside/ADAM_SAT_A184.json (beside); REUSED (ADD157) anticopy/A157_C0R0_s0|C0R0b_s0/imag; A179 (NEG3_s0); trainer: RUNS/A184_<RUN>/{selfcheck,PASS,RUN_RECORD}.json, train_log.jsonl;
  build: actcons180/probe/PROBE180_U2_RH_s0.pt, U2PROBE180_s0.json, a184/code/PROBES_ADD184.json, RHO_A184.json.
Bars (card section 5): 1 response (A4 L2 k5 lead-gap slope lower bound > 0 AND s / c* in [0.5, 1.5]); 2 level kept (no lead_gap / speed A3 cell at levels 1, 2 WORSE-THAN-COPY, and A3 lead_gap skill at L1 k10 and L2 k5 not
separated worse than the OWN-seed control's); 3 cost (no family cell separated worse than the own-seed control); 4 floor (s_X - s_control > 0.257); 5 regression (NEG3_s0 below C0R0_s0 by more than 0.257, reused for both arms).
Writes OUT/RESULT_A184.json and OUT/VERDICT_A184.md."""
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
_CARD = os.environ.get("A184_CARD_PY") or (HERE + "/card_a184.py" if os.path.exists(HERE + "/card_a184.py") else V + "/a184/reads/card_a184.py")
C = _load("card_a184", _CARD)

OUT = os.environ.get("A184_READ_DIR", "C:/Users/Admin/v8proof_reads_a184")
REUSED = os.environ.get("A184_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")
A179 = os.environ.get("A184_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
A182D = os.environ.get("A184_A182_DIR", "C:/Users/Admin/v8proof_reads_a182")
RUNS = os.environ.get("A184_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("A184_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("A184_PROBES_JSON", V + "/a184/code/PROBES_ADD184.json")
RHO_JSON = os.environ.get("A184_RHO_JSON", V + "/a184/code/RHO_A184.json")
ADAM_SAT_JSON = os.environ.get("A184_ADAM_SAT_JSON", "")            # default OUT/beside/ADAM_SAT_A184.json
RUNLIST = ["V2T_s0", "V2Tb_s0"]
CTL = {"V2T_s0": "C0R0_s0", "V2Tb_s0": "C0R0b_s0"}                    # own-seed control of each arm
PAIR = {"V2T_s0": "V2T-C0R0", "V2Tb_s0": "V2Tb-C0R0b"}               # family pair of each arm
PSEUDO_SEED = {"A184_V2T_s0": 9040, "A184_V2Tb_s0": 9041, "A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}
SEED = lambda label: PSEUDO_SEED[label]                               # noqa: E731
U2D30_W = 5.55723e-06
W_V_RULE_RHO = 4.8329e-06                                             # coordinator Q3 decision: rule rho
W_TOL = 1e-4
W_NORM = 12.408699989318848                                           # |w| of PROBE180_U2_RH_s0.pt (as a184_chain.py)
PROBE_SHA_PREFIX = "03c9abe3"
K2 = B.K_A4_L2
K3_L1, K3_L2 = B.K_A3_L1GAP, B.K_A3_L2GAP
K3_L2_K15 = "L2|k15|lead_gap"
RATIO_BAND = B.RATIO_BAND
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
    pr = (((fam or {}).get("bar3") or {}).get("ADD184") or {}).get("pairs", {}).get(PAIR[arm])
    st = None if pr is None else pr["bar3"]
    b["b3"] = False if st == "FAIL" else (True if st == "PASS" else None)
    d["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": b["b3"]}
    drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
    b["b5"] = None if drop is None else bool(drop > B.NEG3_FLOOR_BAR5)
    d["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": B.NEG3_FLOOR_BAR5, "pass": b["b5"]}
    return d, b, s_x, ratio, lb_pos


def decide(imag, ceil, fam, controls_ok, floors, neg3, own=None, hw=None, mech=None, orth=None, ctl_b2=None):
    """pure: per-arm bars and names, the replicated-cost rule and the card name through card_a184. controls_ok: {arm: True/False/None}; floors {2: floor}."""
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
        card, why, detail = C.card_name(arms_in, cells, floor_cells)
    out["card_name"], out["card_name_why"], out["card_name_detail"] = card, why, detail
    out["pending_any_arm"] = pend_any
    out["family_cells_beside"] = family_beside(fam)
    out["c0r0b_s0_bar2_state_beside"] = {"A3_L2_k15_lead_gap_ci_copy_minus_imag": ctl_b2, "worse_than_copy": C.c0r0b_bar2_state(ctl_b2)}
    ot = (own or {}).get("V2T_s0")
    out["co_movement_beside"] = C.comovement(arms_in["V2T_s0"]["ratio"], None if not ot else ot.get("slope"))
    out["orthogonal_fall_beside"] = orth if orth is not None else "NOT READ"
    out["mechanism_prediction_beside"] = mech if mech is not None else "NOT READ (beside/ADAM_SAT_A184.json absent)"
    out["headway_beside"] = ("read" if hw else "not read")
    out["V2T_vs_U2D30_beside"] = vs_u2d30(imag)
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


def vs_u2d30(imag):
    """beside: U2D30_s0 (ADD182) minus V2T_s0 on the A4 and A3 cells (same seed, W-matched step: the target form's own effect); None when either file is absent. Family cells are not paired here."""
    a, u = imag.get("V2T_s0"), imag.get("U2D30_s0")
    if a is None or u is None:
        return None
    r = {"A4": {}, "A3": {}}
    for k in a["A4"]:
        if k in u["A4"]:
            r["A4"][k] = {"U2D30_s0_minus_V2T_s0_slope": u["A4"][k]["slope"] - a["A4"][k]["slope"]}
    for k in a["A3"]:
        if k in u["A3"] and "skill" in a["A3"][k] and "skill" in u["A3"][k]:
            r["A3"][k] = {"U2D30_s0_minus_V2T_s0_skill": u["A3"][k]["skill"] - a["A3"][k]["skill"]}
    return r


def mechanism_summary(path=None):
    """card section 2.1 mechanism prediction (beside; decides no name): ADAM_SAT_A184.json's mechanism_prediction_beside (within 25 percent of sqrt(1 + (52,700 W_V rho)^2), own-seed control); None when absent"""
    path = path or ADAM_SAT_JSON or (OUT + "/beside/ADAM_SAT_A184.json")
    if not os.path.exists(path):
        return None
    m = (J(path).get("mechanism_prediction_beside") or {})
    arms = m.get("arms") or {}
    out = {}
    for a in RUNLIST:
        e = arms.get("A184_" + a)
        out[a] = None if e is None else {"ratio_predictors1": e.get("ratio_predictors1"), "predicted": e.get("predicted"), "within_25pct": e.get("within_25pct"), "own_seed_control": e.get("control_is_own_seed"),
                                         "implied_coefficient": e.get("implied_coefficient"), "coefficient_in_band": e.get("coefficient_in_band")}
    out["all_met"] = None if any(out[a] is None or out[a]["within_25pct"] is None for a in RUNLIST) else all(out[a]["within_25pct"] for a in RUNLIST)
    out["rho"] = m.get("rho")
    return out


# ---------------------------------------------------------------- controls
def w_rule_value(rho_path=None):
    """the W the rule `rho` gives, as the chain renders it: f'{5.55723e-06 / median_rho:.6g}'; (None, None) when RHO_A184.json is absent"""
    p = rho_path or RHO_JSON
    if not os.path.exists(p):
        return None, None
    r = J(p)
    med = r.get("median_rho")
    if not _isnum(med) or med <= 0:
        return None, r
    return f"{U2D30_W / med:.6g}", r


def load_probe(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def build_controls(probe_dir=None, probes_json=None, rho_json=None):
    probe_dir = probe_dir or PROBE_DIR
    probes_json = probes_json or PROBES_JSON
    pj = J(probes_json)
    pf = f"{probe_dir}/PROBE180_U2_RH_s0.pt"
    exist = os.path.exists(pf)
    lp = load_probe(pf) if exist else None
    up = f"{probe_dir}/U2PROBE180_s0.json"
    u = J(up) if os.path.exists(up) else None
    wstr, rho = w_rule_value(rho_json)
    rho_p = rho_json or RHO_JSON
    ws = {a: str(pj.get("w", {}).get(a)) for a in RUNLIST}
    C_ = {a: {} for a in RUNLIST}
    for a in RUNLIST:
        c = C_[a]
        c["probe_file_sha_equals_PROBES_ADD184"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
        c["probe_sha_is_03c9abe3"] = str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX)
        c["probes_json_level_2"] = pj.get("level", {}).get(a) == 2
        c["probes_json_target_vector"] = pj.get("target", {}).get(a) == "vector"
        c["probes_json_W_not_placeholder"] = "@@" not in ws[a] and _isnum(_f(ws[a]))
        c["probes_json_W_rule_is_rho"] = pj.get("w_rule") == "rho"
        c["probes_json_W_equals_rule_rho"] = bool(wstr is not None and ws[a] == wstr)
        c["probes_json_W_is_W_V_4p8329e-06"] = bool(_isnum(_f(ws[a])) and abs(_f(ws[a]) / W_V_RULE_RHO - 1.0) <= W_TOL)
        c["rho_json_sha_equals_probes_json"] = bool(os.path.exists(rho_p) and B.sha_file(rho_p) == pj.get("rho_json_sha256"))
        c["rho_gate_pass_and_in_0p25_4"] = bool(rho is not None and rho.get("gate_pass") is True and _isnum(rho.get("median_rho")) and 0.25 <= rho["median_rho"] <= 4.0)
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


def argv_controls(runs_dir):
    """card section 6: V2T_s0 and V2Tb_s0 argv differ in --seed and the run dir only. Read from the two RUN_RECORD.json files when both carry an argv list; pass None when they do not (the chain's own
    render control a184_chain.card_diff_problems is then the record: nothing is invented here)."""
    av = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A184_{r}/RUN_RECORD.json"
        rr = J(p) if os.path.exists(p) else {}
        av[r] = rr.get("argv") if isinstance(rr.get("argv"), list) else None
    a, b = av["V2T_s0"], av["V2Tb_s0"]
    if a is None or b is None:
        return {"pass": None, "note": "RUN_RECORD.json carries no argv list: the chain's render control is the record"}
    if len(a) != len(b):
        return {"pass": False, "note": "argv length differs"}
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    allowed = sorted([a.index("--seed") + 1, a.index("--out") + 1]) if "--seed" in a and "--out" in a else None
    ok = bool(allowed is not None and diff == allowed and b[b.index("--seed") + 1] == "100" and a[a.index("--seed") + 1] == "0")
    return {"pass": ok, "differing_indices": diff, "allowed": allowed}


def run_controls(runs_dir, exp):
    C_, ws = {}, {}
    for r in RUNLIST:
        d = f"{runs_dir}/A184_{r}"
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
            e["w_act_cons_equals_W_V_rule"] = bool(_isnum(lv.get("w_act_cons")) and abs(float(lv["w_act_cons"]) / W_V_RULE_RHO - 1.0) <= W_TOL)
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
    """V2T_s0 and V2Tb_s0 carry ONE W (built W of V2T_s0 over that of V2Tb_s0 is 1, relative 1e-9); pass None while a selfcheck is absent"""
    if any(ws.get(r) is None for r in RUNLIST):
        return {"built_W": ws, "pass": None, "note": "selfcheck absent for a run"}
    a, b = ws[RUNLIST[0]], ws[RUNLIST[1]]
    return {"built_W": ws, "pass": bool(_isnum(a) and _isnum(b) and a > 0 and b > 0 and abs(a / b - 1.0) < 1e-9)}


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A184_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A184_{r}/imag/RESULT_IMAG_s{SEED('A184_' + r)}.json"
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
    """c* (lead_gap, level 2): the two arms, C0R0_s0 and C0R0b_s0 (its L2 ceiling is computed by this card's reads); None when absent"""
    out_dir = out_dir or OUT
    spec = {"V2T_s0": f"{out_dir}/ceiling/A184_V2T_s0/READER_CEILING_L2.json", "V2Tb_s0": f"{out_dir}/ceiling/A184_V2Tb_s0/READER_CEILING_L2.json",
            "C0R0_s0": f"{out_dir}/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", "C0R0b_s0": f"{out_dir}/ceiling/A157_C0R0b_s0/READER_CEILING_L2.json"}
    return {k: (J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None) for k, p in spec.items()}


def ceiling_control(ceilings, a179_dir=None):
    """section 6: c* of the reused C0R0_s0 at L2 k5 reproduces ADD179's banked 0.169 (1e-9) and rounds to the card value"""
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
    """C0R0b_s0's L2 k5 c* is computed in this card's reads: it must exist and be finite (None while absent). The L1 k10 reproduction of the banked 0.153 is beside only: checked when a reproduced
    READER_CEILING_L1.json sits next to the L2 one, else reported 'not read' (the reads driver computes level 2 only)."""
    out_dir = out_dir or OUT
    c = ceilings.get("C0R0b_s0")
    res = {"c_star_L2_k5": c, "pass": (None if c is None else bool(_isnum(c)))}
    p = f"{out_dir}/ceiling/A157_C0R0b_s0/READER_CEILING_L1.json"
    if os.path.exists(p):
        v = J(p)["lead_gap"]["reader_ceiling_slope"]
        res["L1_k10_reproduction_beside"] = {"value": v, "banked": CEIL_C0R0B_L1_BANKED, "reproduces": bool(round(v, 3) == CEIL_C0R0B_L1_BANKED)}
    else:
        res["L1_k10_reproduction_beside"] = "NOT READ (the ADD184 reads driver computes level 2 only)"
    return res


def gather_imag(out_dir=None, reused_dir=None, a182_dir=None):
    out_dir = out_dir or OUT
    reused_dir = reused_dir or REUSED
    a182_dir = a182_dir or A182D
    imag = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A184_{r}/imag/RESULT_IMAG_s{SEED('A184_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    for lab, sd in (("C0R0_s0", 9019), ("C0R0b_s0", 9027)):
        p = f"{reused_dir}/anticopy/A157_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    p = f"{a182_dir}/anticopy/A182_U2D30_s0/imag/RESULT_IMAG_s9039.json"
    imag["U2D30_s0"] = J(p) if os.path.exists(p) else None
    return imag


def own_probe_summary(path=None):
    path = path or f"{OUT}/beside/OWN_PROBE_READ_A184.json"
    if not os.path.exists(path):
        return None, "NOT READ (see driver.log)"
    d = J(path)
    arms = d.get("arms", {})
    own = {}
    for a in RUNLIST + ["C0R0_s0"]:
        e = arms.get(f"{a}|U2")
        if e:
            own[a] = {"slope": e["own_probe_slope"], "ci": e["ci"], "on_target": bool(e["ci"][0] <= 1.0 <= e["ci"][1]), "g_b_slope": (arms.get(f"{a}|g_b") or {}).get("own_probe_slope")}
    return own, d


def arm_controls_ok(arm, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c):
    vals = [build_c[arm]["PASS"], run_c[arm]["PASS"] if run_c[arm].get("present") else None, rd_c["r1_copylast_exact_zero_per_arm"][arm], rd_c["r2_c9_zero_offset_all_zero_per_arm"][arm],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["pass"], floor_c[2]["pass"], neg3_c["pass"], wr_c["pass"]] + ([False] if argv_c["pass"] is False else [])          # the argv diff decides only when RUN_RECORD carries argv (else the chain's render control stands, reported beside)
    if arm == "V2Tb_s0":
        vals.append(c0b_c["pass"])
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A184_{r}/train_log.jsonl"
        if os.path.exists(p):
            rows = [json.loads(ln) for ln in io.open(p, encoding="utf-8") if ln.strip()]
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "perp_series": [x.get("act_cons_perp") for x in rows if x.get("act_cons_perp") is not None]}
    return T


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    pf = f"{OUT}/fam/read/acfam_a184/READ_ACFAM.json"
    fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_a184/RESULT_HEADWAY.json"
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
    ok = {a: arm_controls_ok(a, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c, c0b_c, argv_c) for a in RUNLIST}
    own, own_raw = own_probe_summary()
    mech = mechanism_summary()
    traj = trajectory(RUNS)
    ps = (traj.get("V2T_s0") or {}).get("perp_series")
    orth = C.orth_fall(ps) if ps else None
    cb = imag.get("C0R0b_s0")
    ctl_b2 = None if cb is None else cb["A3"].get(K3_L2_K15, {}).get("ci")
    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech, orth, ctl_b2)
    for r in traj.values():
        r.pop("perp_series", None)
    res.update({"card": "PREREG_V8F_PROOF_ADD184 (draft)", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2", "base": "RH_s0 (one base); fine-tune seeds 0 (V2T_s0) and 100 (V2Tb_s0)",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "C0R0b_s0_ceiling": c0b_c, "floor_source": floor_c, "neg3_source": neg3_c, "W_equal_both_arms": wr_c, "argv_V2T_vs_V2Tb": argv_c, "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "term_train_log_trajectory_beside": traj, "own_u_probe_beside": own, "own_probe_readings_beside": own_raw,
                "headway_file": ph if hw else None, "families_file": pf if fam else None, "W_rule": "rho (coordinator Q3 decision)", "W_V": W_V_RULE_RHO})
    io.open(f"{OUT}/RESULT_A184.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD184 ACTCONS-V2 verdict (generated by assemble_a184.py)", "", "Card-level name: **%s** %s" % (res["card_name"], res["card_name_why"]), "Detail: %s" % json.dumps(res["card_name_detail"], default=str), ""]
    for a in RUNLIST:
        b = res["bars"][a]
        L += ["## %s (level 2, vector target, W_V %.5e, cell %s, control %s)" % (a, W_V_RULE_RHO, b["cell"], b["control"]), "Name: **%s**" % res["names"][a], "Controls ALL_PASS: %s" % ok[a], ""]
        L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
        L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b.get("bar1"), default=str), "Bar 4 (X - own control vs floor): %s" % json.dumps(b["bar4"], default=str), "Flags beside: %s" % json.dumps(b["flags_beside"]),
              "Own u-probe: %s" % json.dumps((own or {}).get(a), default=str), ""]
    L += ["## Beside (decide no name)", "* co-movement: %s" % res["co_movement_beside"], "* orthogonal-part fall: %s" % json.dumps(res["orthogonal_fall_beside"], default=str),
          "* mechanism prediction: %s" % json.dumps(res["mechanism_prediction_beside"], default=str), "* C0R0b_s0 bar-2 state: %s" % json.dumps(res["c0r0b_s0_bar2_state_beside"], default=str),
          "* V2T_s0 vs U2D30_s0: %s" % ("read" if res["V2T_vs_U2D30_beside"] else "not read"), "* headway: %s" % res["headway_beside"], "",
          "Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level per pair "
          "(read_acfam_a184.py). One base: a CARRY is single-base and PENDING until RH_s1 / RH_s2 read."]
    io.open(f"{OUT}/VERDICT_A184.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A184.json", res["card_name"], res["names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
