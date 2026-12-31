"""hand edits of assemble_b2.py: applied by make_reads_b2.py to the TEXT of a185/reads/assemble_a185.py (not edited). Every edit asserts its count. Box-2 arms keep the card's per-arm names and rows; what changes (PREREG_V8F_PROOF_ADD185_AM2 section 3):
the five runs and their labels, the controls come from box 2, the bar-4 floor rule, STILL-SHORT against V2TB_s0, the machine check (beside), and the machine-stamped output files."""

DOC = '''#!/usr/bin/env python3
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
'''

HEAD = '''_CARD = os.environ.get("B2_CARD_PY") or (HERE + "/card_b2.py" if os.path.exists(HERE + "/card_b2.py") else V + "/a185/b2port/reads/card_b2.py")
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
'''

MACH = '''def machine_check_read(imag, fam):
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


'''
# note: PROBES_B2PORT.json carries no per-arm "level" / "target" keys (ADD185's PROBES_ADD185.json did): those two facts are read from each run's own selfcheck (built_record_level2_k5, levers_act_cons_target_vector), as before.

ARGV = '''def _argv_of(runs_dir, label):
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


'''

PARENTS = '''def shift_of(imag, arm):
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


'''

BESIDE = '''    out["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"] = vs_parents(imag)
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
    return out'''

GATHER = '''def gather_imag(out_dir=None, reused_dir=None, a182_dir=None, a184_dir=None):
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


'''

TRAJ = '''def _log_rows(path):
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


'''

MAIN_EXTRA = '''    split = train_split(RUNS)
    extra = {"shift_v2db_over_v2tb": shift_over_v2tb(imag), "par_last_v2db": last_sixth(split, "V2DB_s0", "act_cons_par"), "par_last_v2tb": last_sixth(split, "V2TB_s0", "act_cons_par")}
    floors = dict(floors or {})
    floors[2] = C.bar4_floor(S_OF(imag.get("C0R0Bb_s0")), S_OF(imag.get("C0R0B_s0")))          # AM2: max(0.257, |box-2 floor pair|); the pod floor stays a CONTROL (floor_c) only
    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech, orth, ctl_b2, extra, split)'''


def apply(e):
    e.cut('#!/usr/bin/env python3\nr"""assemble_a185.py', "import importlib.util, io, json, math, os, sys", DOC)
    e.cut('_CARD = os.environ.get("A185_CARD_PY")', 'PARENT_W = "4.8329e-06"', HEAD)
    # ---- decide: machine check + floor rule live in BESIDE; names of the beside keys
    e.rep('    ot = (own or {}).get("V2D_s0")', '    ot = (own or {}).get("V2DB_s0")')
    e.rep('co_movement_beside"] = C.comovement(arms_in["V2D_s0"]["ratio"]', 'co_movement_beside"] = C.comovement(arms_in["V2DB_s0"]["ratio"]')
    e.cut('    out["V2D_s0_minus_ADD184_and_ADD182_beside"] = vs_parents(imag)', "\n\ndef family_beside(", BESIDE + "\n")
    e.cut("def shift_of(imag, arm):", "def mechanism_summary(", PARENTS)
    e.rep("def family_beside(fam):", MACH.rstrip("\n") + "\n\n\ndef family_beside(fam):")
    e.rep('e = arms.get("A185_" + a)', 'e = arms.get("A185B2_" + a)')
    e.rep("ADAM_SAT_A185.json", "ADAM_SAT_A185B2.json", 3)
    e.rep("(within 25 percent of sqrt(1 + (52,700 W_V rho)^2), own-seed control)", "(within 25 percent of sqrt(1 + (52,700 W_V rho)^2), own-seed BOX-2 control)")
    # ---- controls
    e.cut("def build_controls(", "def _argv_of(", BUILD)
    e.cut("def _argv_of(runs_dir, label):", "def run_controls(", ARGV)
    e.rep('        d = f"{runs_dir}/A185_{r}"\n        e = {"present"', '        d = f"{runs_dir}/A185B2_{r}"\n        e = {"present"')
    e.rep('p = f"{out_dir}/anticopy_r1/A185_{r}/R1_RESULT.json"', 'p = f"{out_dir}/anticopy_r1/A185B2_{r}/R1_RESULT.json"')
    e.rep("p = f\"{out_dir}/anticopy/A185_{r}/imag/RESULT_IMAG_s{SEED('A185_' + r)}.json\"\n        c9[r]", "p = f\"{out_dir}/anticopy/A185B2_{r}/imag/RESULT_IMAG_s{SEED('A185B2_' + r)}.json\"\n        c9[r]")
    e.cut("def load_ceilings(", "def ceiling_control(", '''def load_ceilings(out_dir=None):
    """c* (lead_gap, level 2): each box-2 run on its OWN extraction; the POD C0R0_s0 and C0R0b_s0 (reader controls: 0.169 / 0.170; the L2 ceiling of C0R0b_s0 is computed by this card's reads); None when absent"""
    out_dir = out_dir or OUT
    spec = {r: f"{out_dir}/ceiling/A185B2_{r}/READER_CEILING_L2.json" for r in BOX2}
    spec.update({"C0R0_s0": f"{out_dir}/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", "C0R0b_s0": f"{out_dir}/ceiling/A157_C0R0b_s0/READER_CEILING_L2.json"})
    return {k: (J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None) for k, p in spec.items()}


''')
    e.rep('"""section 6: c* of the reused C0R0_s0 at L2 k5 reproduces ADD179\'s banked 0.169 (1e-9) and rounds to the card value"""', '"""section 6: c* of the reused POD C0R0_s0 (the reader control, unchanged by AM2) at L2 k5 reproduces ADD179\'s banked 0.169 (1e-9) and rounds to the card value"""')
    e.rep('"""C0R0b_s0\'s L2 k5 c* is computed in this card\'s reads:', '"""the POD C0R0b_s0\'s L2 k5 c* (reader control, AM2 unchanged: 0.170) is computed in this card\'s reads:')
    e.rep("NOT READ (the ADD185 reads driver computes level 2 only)", "NOT READ (the ADD185 AM2 reads driver computes level 2 only)")
    e.cut("def gather_imag(", "def own_probe_summary(", GATHER)
    e.rep('path = path or f"{OUT}/beside/OWN_PROBE_READ_A185.json"', 'path = path or f"{OUT}/beside/OWN_PROBE_READ_A185B2.json"')
    e.rep('for a in RUNLIST + ["C0R0_s0"]:\n        e = arms.get(f"{a}|U2")', 'for a in RUNLIST + ["C0R0B_s0", "C0R0_s0"]:\n        e = arms.get(f"{a}|U2")')
    e.rep('    if arm == "V2Db_s0":\n        vals.append(c0b_c["pass"])', '    if arm == "V2DBb_s0":\n        vals.append(c0b_c["pass"])')
    e.cut("def _log_rows(path):", "def main(argv=None):", TRAJ)
    # ---- main
    e.rep('pf = f"{OUT}/fam/read/acfam_a185/READ_ACFAM.json"', 'pf = f"{OUT}/fam/read/acfam_b2/READ_ACFAM.json"')
    e.rep('ph = f"{OUT}/fam/read/hw_a185/RESULT_HEADWAY.json"', 'ph = f"{OUT}/fam/read/hw_b2/RESULT_HEADWAY.json"')
    e.rep('    argv_c = argv_controls(RUNS)\n', '    argv_c = argv_controls(RUNS)\n    rec_b = box2_record_beside(RUNS)\n')
    e.rep('cb = imag.get("C0R0b_s0")', 'cb = imag.get("C0R0Bb_s0")')
    e.rep("ps = (traj.get(\"V2D_s0\") or {}).get(\"perp_series\")", "ps = (traj.get(\"V2DB_s0\") or {}).get(\"perp_series\")")
    e.cut("    split = train_split(RUNS)\n    extra = {", "    for r in traj.values():", MAIN_EXTRA + "\n")
    e.rep('res.update({"card": "PREREG_V8F_PROOF_ADD185", "tier"', 'res.update({"card": "PREREG_V8F_PROOF_ADD185 + PREREG_V8F_PROOF_ADD185_AM2 (box-2 arms)", "box2_training_records_beside": rec_b, "tier"')
    e.rep('"base": "RH_s0 (one base); fine-tune seeds 0 (V2D_s0) and 100 (V2Db_s0)"', '"base": "RH_s0 (one base); box 2: fine-tune seeds 0 (V2DB_s0, C0R0B_s0, V2TB_s0) and 100 (V2DBb_s0, C0R0Bb_s0)"')
    e.rep('"argv_V2D_vs_V2Db_and_vs_ADD184_V2T": argv_c', '"argv_V2DB_vs_V2DBb_and_vs_V2TB": argv_c')
    e.rep('"W_V": W_V3_F, "W_V_ADD184": PARENT_W_F})', '"W_V": W_V3_F, "W_V_ADD184": PARENT_W_F, "machine_stamp": "box 2 (RTX 4060 8 GB), one machine for all five runs; pod arms are banked comparators of the machine check only"})')
    e.rep('f"{OUT}/RESULT_A185.json", "w"', 'f"{OUT}/RESULT_A185B2.json", "w"')
    e.rep('f"{OUT}/VERDICT_A185.md", "w"', 'f"{OUT}/VERDICT_A185B2.md", "w"')
    e.rep('print("WROTE", f"{OUT}/RESULT_A185.json"', 'print("WROTE", f"{OUT}/RESULT_A185B2.json"')
    e.rep('"# ADD185 ACTCONS-V2D verdict (generated by assemble_a185.py)", "",', '"# ADD185 AM2 ACTCONS-V2D verdict (box-2 arms; generated by assemble_b2.py)", "",')
    e.rep('"* V2D_s0 minus V2T_s0 / U2D10_s0 (A4, A3): %s" % ("read" if any(res["V2D_s0_minus_ADD184_and_ADD182_beside"].values()) else "not read")',
          '"* V2DB_s0 minus V2TB_s0 / ADD182 U2D10_s0 (A4, A3): %s" % ("read" if any(res["V2DB_s0_minus_V2TB_and_ADD182_U2D10_beside"].values()) else "not read"), "* bar 4 floor rule: %s" % json.dumps(res["bar4_floor_rule"]), "* machine check: %s" % res["machine_check_beside"]["statement"]')
    e.rep('"* shift over the own control: %s; required for s / c* 0.5: %s"', '"* shift over the own box-2 control: %s; required for s / c* 0.5: %s"')
    e.rep('"* train-log split vs V2T_s0: %s"', '"* train-log split vs V2TB_s0: %s"')
    e.cut('    if res.get("seed100_baseline_first"):\n        L.insert(2,', '    L += ["## Beside (decide no name)"', '''    if res.get("seed100_baseline_first"):
        sc = {a: S_OF(imag.get(CTL[a])) for a in RUNLIST}
        L.insert(2, "**SEED-100 BASELINE (card section 5, said first): V2DBb_s0 fails bar 1 only, with a shift over its own control >= V2DB_s0's; the seed-100 control starts lower or higher (box 2: C0R0Bb_s0 %s against C0R0B_s0 %s on A4 L2 k5). The card name does not change.**" % (sc["V2DBb_s0"], sc["V2DB_s0"]))
    L.insert(2, "**" + res["machine_check_beside"]["statement"] + "**")          # AM2: the machine check is said FIRST (beside; it decides no name)
''')
    e.rep('"Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators:', '"Machine: box 2 for all five runs (AM2). Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators:')
    e.rep('"(read_acfam_a185.py). One base:', '"(read_acfam_b2.py). One base:')
    e.rep('def main(argv=None):\n    imag = gather_imag()', 'def main(argv=None):\n    imag = gather_imag()')
