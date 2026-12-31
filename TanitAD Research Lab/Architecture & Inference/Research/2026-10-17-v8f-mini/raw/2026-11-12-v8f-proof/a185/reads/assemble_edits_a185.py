"""hand edits of assemble_a185.py (post-rename vocabulary: the generic rename V2T -> V2D, A184 -> A185, ... already ran). Imported by make_reads_a185.py. ADD184's own arms are written here in their own names
(V2T_s0 / V2Tb_s0, labels A184_*, pseudo seeds 9040 / 9041) because nothing renames text written after the rename."""

DOC = '''#!/usr/bin/env python3
r"""assemble_a185.py -- ADD185 (ACTCONS-V2D) assembler, card DRAFT_PREREG_V8F_PROOF_ADD185 sections 5 and 6 (the frozen card carries the same text). Derived from assemble_a184.py (not edited; assemble_a180.py is imported as a module
for the shared helpers strip, maxrel, sha_file, a3_label, a4_label, worse_than_copy_cells, load_floors, load_neg3, the K_* cell keys). The pure naming rules live in card_a185.py (imported by path, never copied here).
Two arms, BOTH level 2 (cell L2 k5), the VECTOR target, ONE W = 3 x ADD184's W_V = 1.44987e-05 (rule x3_of_add184): V2D_s0 (fine-tune seed 0, pseudo seed 9042) and V2Db_s0 (fine-tune seed 100, pseudo seed 9043).
Each arm is read against its OWN-seed control: V2D_s0 - C0R0_s0 (family pair V2D-C0R0) and V2Db_s0 - C0R0b_s0 (family pair V2Db-C0R0b). Floor pair beside: C0R0b_s0 - C0R0_s0.
Inputs (OUT = $A185_READ_DIR or C:/Users/Admin/v8proof_reads_a185): anticopy/A185_<RUN>/imag/RESULT_IMAG_s<P>.json, anticopy_r1/A185_<RUN>/R1_RESULT.json, anticopy/r3/imag/RESULT_IMAG_s9008.json,
  ceiling/A185_<RUN>/READER_CEILING_L2.json, ceiling/A157_C0R0_s0/ and ceiling/A157_C0R0b_s0/READER_CEILING_L2.json, fam/read/acfam_a185/READ_ACFAM.json, fam/read/hw_a185/RESULT_HEADWAY.json (beside),
  beside/OWN_PROBE_READ_A185.json, beside/ADAM_SAT_A185.json (beside); REUSED (ADD157) anticopy/A157_C0R0_s0|C0R0b_s0/imag; A179 (NEG3_s0); COMPARATORS (beside, never re-read): ADD184's V2T_s0 / V2Tb_s0 imag (9040 / 9041)
  and train logs (C:/Users/Admin/v8proof_runs/A184_<RUN>/train_log.jsonl), ADD182's U2D10_s0 / U2D30_s0 imag (9038 / 9039); trainer: RUNS/A185_<RUN>/{selfcheck,PASS,RUN_RECORD,argv}.json, train_log.jsonl;
  build: actcons180/probe/PROBE180_U2_RH_s0.pt, U2PROBE180_s0.json, a185/code/PROBES_ADD185.json.
Bars (card section 5, exactly ADD184's): 1 response (A4 L2 k5 lead-gap slope lower bound > 0 AND s / c* in [0.5, 1.5]); 2 level kept (no lead_gap / speed A3 cell at levels 1, 2 WORSE-THAN-COPY, and A3 lead_gap skill at L1 k10 and L2 k5 not
separated worse than the OWN-seed control's); 3 cost (no family cell separated worse than the own-seed control); 4 floor (s_X - s_control > 0.257); 5 regression (NEG3_s0 below C0R0_s0 by more than 0.257, reused for both arms).
Card rows (first matching): INVALID, STILL-SHORT (A4 shift of V2D_s0 over V2T_s0 <= 0.10, or last-sixth act_cons_par not below V2T_s0's), CARRY, FAIL-COST-REPL, FAIL-COST-FLOOR, FAIL-LEVEL, LOW, OVER, UNREPLICATED.
Writes OUT/RESULT_A185.json and OUT/VERDICT_A185.md."""
'''

CONSTS = '''PARENT_W = "4.8329e-06"                                               # ADD184's W_V (V2T_s0 / V2Tb_s0)
FACTOR = 3                                                            # the card's single step
W_V3 = "1.44987e-05"                                                  # f"{FACTOR * float(PARENT_W):.6g}"
assert f"{FACTOR * float(PARENT_W):.6g}" == W_V3
W_V3_F = float(W_V3)
PARENT_W_F = float(PARENT_W)
'''

BUILD = '''def build_controls(probe_dir=None, probes_json=None):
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
        c["probe_file_sha_equals_PROBES_ADD185"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
        c["probe_sha_is_03c9abe3"] = str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX)
        c["probes_json_level_2"] = pj.get("level", {}).get(a) == 2
        c["probes_json_target_vector"] = pj.get("target", {}).get(a) == "vector"
        c["probes_json_W_not_placeholder"] = "@@" not in ws[a] and _isnum(_f(ws[a]))
        c["probes_json_W_rule_is_x3_of_add184"] = pj.get("w_rule") == "x3_of_add184"
        c["probes_json_W_parent_and_factor"] = bool(pj.get("w_parent_add184") == PARENT_W and pj.get("w_factor") == FACTOR and not isinstance(pj.get("w_factor"), bool))
        c["probes_json_W_equals_3x_parent_rounded"] = bool(ws[a] == W_V3 == f"{FACTOR * float(pj.get('w_parent_add184') or 0):.6g}")
        c["probes_json_W_is_not_the_parents"] = bool(ws[a] != PARENT_W)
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


'''

ARGV = '''def _argv_of(runs_dir, label):
    p = f"{runs_dir}/{label}/argv.json"
    if os.path.exists(p):
        a = J(p).get("argv")
        if isinstance(a, list):
            return a
    p = f"{runs_dir}/{label}/RUN_RECORD.json"
    rr = J(p) if os.path.exists(p) else {}
    return rr.get("argv") if isinstance(rr.get("argv"), list) else None


def argv_controls(runs_dir):
    """card section 6 card controls, read from the pulled argv files (argv.json, else a RUN_RECORD argv list): V2D_s0 and V2Db_s0 differ in --seed (0 / 100) and the run dir only; V2D_s0 and ADD184's V2T_s0 differ in --w-act-cons
    (4.8329e-06 -> 1.44987e-05) and the run dir only (same length). pass None while a file is absent (the chain's own render control, a185_chain.card_diff_problems, is then the record: nothing is invented here)."""
    a, b = _argv_of(runs_dir, "A185_V2D_s0"), _argv_of(runs_dir, "A185_V2Db_s0")
    t = _argv_of(runs_dir, "A184_V2T_s0")
    out = {"seed_pair": {"pass": None}, "vs_ADD184_V2T_s0": {"pass": None}}
    if a is not None and b is not None:
        if len(a) != len(b):
            out["seed_pair"] = {"pass": False, "note": "argv length differs"}
        else:
            diff = [i for i in range(len(a)) if a[i] != b[i]]
            allowed = sorted([a.index("--seed") + 1, a.index("--out") + 1]) if "--seed" in a and "--out" in a else None
            out["seed_pair"] = {"pass": bool(allowed is not None and diff == allowed and b[b.index("--seed") + 1] == "100" and a[a.index("--seed") + 1] == "0"), "differing_indices": diff, "allowed": allowed}
    if a is not None and t is not None:
        if len(a) != len(t) or "--w-act-cons" not in a or "--out" not in a or "--w-act-cons" not in t:
            out["vs_ADD184_V2T_s0"] = {"pass": False, "note": "argv length differs or a flag is missing"}
        else:
            diff = [i for i in range(len(a)) if a[i] != t[i]]
            allowed = sorted([a.index("--w-act-cons") + 1, a.index("--out") + 1])
            out["vs_ADD184_V2T_s0"] = {"pass": bool(diff == allowed and t[t.index("--w-act-cons") + 1] == PARENT_W and a[a.index("--w-act-cons") + 1] == W_V3), "differing_indices": diff, "allowed": allowed}
    ps = [out["seed_pair"]["pass"], out["vs_ADD184_V2T_s0"]["pass"]]
    out["pass"] = False if any(p is False for p in ps) else (None if any(p is None for p in ps) else True)
    if out["pass"] is None:
        out["note"] = "an argv file is absent: the chain's render control is the record"
    return out


'''

PARENTS = '''def shift_of(imag, arm):
    """the arm's A4 L2 k5 slope minus its OWN-seed control's (card: V2D_s0 >= 1.051 and V2Db_s0 >= 1.307 reach s / c* 0.5)"""
    g, ref = imag.get(arm), imag.get(CTL[arm])
    return None if g is None or ref is None else S_OF(g) - S_OF(ref)


def shift_over_v2t(imag):
    """STILL-SHORT's first clause: A4 L2 k5 slope of V2D_s0 minus that of ADD184's V2T_s0 (None while either is unread)"""
    a, t = imag.get("V2D_s0"), imag.get("V2T_s0")
    return None if a is None or t is None else S_OF(a) - S_OF(t)


def vs_parents(imag):
    """beside: V2D_s0 minus ADD184's V2T_s0 (the dose's own effect) and minus ADD182's U2D10_s0 (the target form's own effect at the same RMS-matched step), V2Db_s0 minus ADD184's V2Tb_s0, on every A4 slope and A3 skill cell;
    None when either file is absent. Family cells of these pairs are read by read_acfam_a185.py (beside pairs)."""
    out = {}
    for arm, par in (("V2D_s0", "V2T_s0"), ("V2Db_s0", "V2Tb_s0"), ("V2D_s0", "U2D10_s0")):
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
    """beside: the A3 L2 k15 lead_gap cell (skill and interval of copy minus imagined as read) of both arms beside C0R0_s0, C0R0b_s0, ADD184's V2T_s0 and ADD182's U2D30_s0 (card: -15.9, -38.5 [-99.9, +18.7], -81.4 [-156.0, -12.9])"""
    out = {}
    for arm in RUNLIST + ["C0R0_s0", "C0R0b_s0", "V2T_s0", "V2Tb_s0", "U2D30_s0", "U2D10_s0"]:
        g = imag.get(arm)
        c = None if g is None else g["A3"].get(K3_L2_K15)
        out[arm] = None if c is None else {"skill": c.get("skill"), "ci": c.get("ci")}
    return out


'''

GATHER = '''def gather_imag(out_dir=None, reused_dir=None, a182_dir=None, a184_dir=None):
    out_dir = out_dir or OUT
    reused_dir = reused_dir or REUSED
    a182_dir = a182_dir or A182D
    a184_dir = a184_dir or A184D
    imag = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A185_{r}/imag/RESULT_IMAG_s{SEED('A185_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    for lab, sd in (("C0R0_s0", 9019), ("C0R0b_s0", 9027)):
        p = f"{reused_dir}/anticopy/A157_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    for lab, sd, d in (("V2T_s0", 9040, a184_dir), ("V2Tb_s0", 9041, a184_dir)):                     # ADD184's arms (banked reads, never re-read)
        p = f"{d}/anticopy/A184_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    for lab, sd in (("U2D10_s0", 9038), ("U2D30_s0", 9039)):                                          # ADD182's arms (banked reads, never re-read)
        p = f"{a182_dir}/anticopy/A182_{lab}/imag/RESULT_IMAG_s{sd}.json"
        imag[lab] = J(p) if os.path.exists(p) else None
    return imag


'''

TRAJ = '''def _log_rows(path):
    return [json.loads(ln) for ln in io.open(path, encoding="utf-8") if ln.strip()] if os.path.exists(path) else None


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        rows = _log_rows(f"{runs_dir}/A185_{r}/train_log.jsonl")
        if rows:
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "perp_series": [x.get("act_cons_perp") for x in rows if x.get("act_cons_perp") is not None],
                    "par_series": [x.get("act_cons_par") for x in rows if x.get("act_cons_par") is not None]}
    return T


def train_split(runs_dir):
    """card section 2 train-log split (beside; its par clause is also STILL-SHORT's second clause): first- and last-sixth mean act_cons_par and act_cons_perp of V2D_s0, V2Db_s0 and ADD184's banked V2T_s0, V2Tb_s0 logs
    (same data order and offsets on the seed-0 pair: V2D_s0 and V2T_s0 share seed 0). Also the check of ADD184's values against the card's (3.10 / 6.97)."""
    out = {}
    for lab, name in (("A185_V2D_s0", "V2D_s0"), ("A185_V2Db_s0", "V2Db_s0"), ("A184_V2T_s0", "V2T_s0"), ("A184_V2Tb_s0", "V2Tb_s0")):
        rows = _log_rows(f"{runs_dir}/{lab}/train_log.jsonl")
        if not rows:
            out[name] = None
            continue
        out[name] = {"act_cons_par": C.sixths([x["act_cons_par"] for x in rows if x.get("act_cons_par") is not None]), "act_cons_perp": C.sixths([x["act_cons_perp"] for x in rows if x.get("act_cons_perp") is not None])}
    v2t = out.get("V2T_s0")
    if v2t and v2t["act_cons_par"]["read"] and v2t["act_cons_perp"]["read"]:
        out["card_values_of_V2T_s0_check"] = {"par_last_sixth_card": C.V2T_PAR_LAST_CARD, "par_last_sixth_log": v2t["act_cons_par"]["last_sixth"], "perp_last_sixth_card": C.V2T_PERP_LAST_CARD,
                                              "perp_last_sixth_log": v2t["act_cons_perp"]["last_sixth"], "agree_2dp_or_2pct": bool(abs(v2t["act_cons_par"]["last_sixth"] / C.V2T_PAR_LAST_CARD - 1.0) <= 0.02 and abs(v2t["act_cons_perp"]["last_sixth"] / C.V2T_PERP_LAST_CARD - 1.0) <= 0.02)}
    return out


def last_sixth(split, name, key):
    e = (split or {}).get(name)
    return None if not e or not e[key]["read"] else e[key]["last_sixth"]


'''

MAIN_EXTRA = '''    split = train_split(RUNS)
    extra = {"shift_v2d_over_v2t": shift_over_v2t(imag), "par_last_v2d": last_sixth(split, "V2D_s0", "act_cons_par"), "par_last_v2t": last_sixth(split, "V2T_s0", "act_cons_par")}
    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech, orth, ctl_b2, extra, split)'''

BESIDE = '''    out["V2D_s0_minus_ADD184_and_ADD182_beside"] = vs_parents(imag)
    out["shift_over_own_control_beside"] = {a: shift_of(imag, a) for a in RUNLIST}
    out["required_shift_for_s_over_cstar_0p5_beside"] = {a: C.required_shift((ceil or {}).get(a), S_OF(imag.get(CTL[a]))) for a in RUNLIST}
    out["seed100_baseline_first"] = C.seed100_baseline_first(arms_in[RUNLIST[0]], arms_in[RUNLIST[1]], out["shift_over_own_control_beside"][RUNLIST[0]], out["shift_over_own_control_beside"][RUNLIST[1]])
    out["still_short_inputs"] = extra
    out["train_log_split_beside"] = split
    out["mechanism_train_log_prediction_beside"] = C.mechanism_split(last_sixth(split, "V2D_s0", "act_cons_par"), last_sixth(split, "V2D_s0", "act_cons_perp"), last_sixth(split, "V2T_s0", "act_cons_par"), last_sixth(split, "V2T_s0", "act_cons_perp"))
    out["A3_L2_k15_lead_gap_beside"] = a3_k15_beside(imag)
    return out'''


def apply(e):
    e.cut('#!/usr/bin/env python3\nr"""assemble_a185.py', "import importlib.util, io, json, math, os, sys", DOC)
    e.cut('RHO_JSON = os.environ.get("A185_RHO_JSON"', "ADAM_SAT_JSON = ", 'A184D = os.environ.get("A185_A184_DIR", "C:/Users/Admin/v8proof_reads_a184")\n')
    e.cut("PSEUDO_SEED = {", "SEED = lambda label", 'PSEUDO_SEED = {"A185_V2D_s0": 9042, "A185_V2Db_s0": 9043, "A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027, "A184_V2T_s0": 9040, "A184_V2Tb_s0": 9041, "A182_U2D10_s0": 9038, "A182_U2D30_s0": 9039}\n')
    e.cut("U2D30_W = 5.55723e-06", "W_TOL = 1e-4", CONSTS)
    e.t = e.t.replace("W_V_RULE_RHO", "W_V3_F")
    e.rep("w_act_cons_equals_W_V_rule", "w_act_cons_equals_3x_W_V")
    e.rep("def decide(imag, ceil, fam, controls_ok, floors, neg3, own=None, hw=None, mech=None, orth=None, ctl_b2=None):", "def decide(imag, ceil, fam, controls_ok, floors, neg3, own=None, hw=None, mech=None, orth=None, ctl_b2=None, extra=None, split=None):")
    e.rep("card, why, detail = C.card_name(arms_in, cells, floor_cells)", "card, why, detail = C.card_name(arms_in, cells, floor_cells, extra)")
    e.rep('    out["V2D_vs_U2D30_beside"] = vs_u2d30(imag)\n    return out', BESIDE)
    e.cut("def vs_u2d30(imag):", "def mechanism_summary(", PARENTS)
    e.cut("def w_rule_value(", "def load_probe(path):", "")
    e.cut("def build_controls(", "def argv_controls(", BUILD)
    e.cut("def argv_controls(runs_dir):", "def run_controls(", ARGV)
    e.cut("def gather_imag(", "def own_probe_summary(", GATHER)
    e.cut("def trajectory(runs_dir):", "def main(argv=None):", TRAJ)
    e.rep("    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech, orth, ctl_b2)", MAIN_EXTRA)
    e.rep('        r.pop("perp_series", None)', '        r.pop("perp_series", None)\n        r.pop("par_series", None)')
    e.rep('"W_rule": "rho (coordinator Q3 decision)", "W_V": W_V3_F})', '"W_rule": "x3_of_add184 (card section 2): W = 3 x 4.8329e-06 = 1.44987e-05", "W_V": W_V3_F, "W_V_ADD184": PARENT_W_F})')
    e.rep('"card": "PREREG_V8F_PROOF_ADD185 (draft)"', '"card": "PREREG_V8F_PROOF_ADD185"')
    e.rep('"# ADD185 ACTCONS-V2 verdict (generated by assemble_a185.py)", "",', '"# ADD185 ACTCONS-V2D verdict (generated by assemble_a185.py)", "",')
    e.rep('"argv_V2D_vs_V2Db": argv_c', '"argv_V2D_vs_V2Db_and_vs_ADD184_V2T": argv_c')
    e.rep('"* V2D_s0 vs U2D30_s0: %s" % ("read" if res["V2D_vs_U2D30_beside"] else "not read"), "* headway: %s" % res["headway_beside"], "",',
          '"* shift over the own control: %s; required for s / c* 0.5: %s" % (json.dumps(res["shift_over_own_control_beside"]), json.dumps(res["required_shift_for_s_over_cstar_0p5_beside"])),\n'
          '          "* STILL-SHORT inputs: %s" % json.dumps(res["still_short_inputs"]), "* train-log split vs V2T_s0: %s" % json.dumps(res["mechanism_train_log_prediction_beside"]),\n'
          '          "* A3 L2 k15 lead_gap: %s" % json.dumps(res["A3_L2_k15_lead_gap_beside"], default=str),\n'
          '          "* V2D_s0 minus V2T_s0 / U2D10_s0 (A4, A3): %s" % ("read" if any(res["V2D_s0_minus_ADD184_and_ADD182_beside"].values()) else "not read"), "* headway: %s" % res["headway_beside"], "",')
    e.rep('    L += ["## Beside (decide no name)", "* co-movement: %s" % res["co_movement_beside"],',
          '    if res.get("seed100_baseline_first"):\n        L.insert(2, "**SEED-100 BASELINE (card section 5, said first): V2Db_s0 fails bar 1 only, with a shift over its own control >= V2D_s0\'s; the seed-100 control starts lower (C0R0b_s0 -1.223 against C0R0_s0 -0.966). The card name does not change.**")\n'
          '    L += ["## Beside (decide no name)", "* co-movement: %s" % res["co_movement_beside"],')
    # the argv control now carries two sub-controls; arm_controls_ok reads argv_c["pass"]
