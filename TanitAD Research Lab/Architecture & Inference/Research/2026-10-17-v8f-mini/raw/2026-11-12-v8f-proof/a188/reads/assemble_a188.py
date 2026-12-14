#!/usr/bin/env python3
r"""assemble_a188.py -- ADD188 assembler: card PREREG_V8F_PROOF_ADD188 (frozen; the card wins over any code that disagrees). The pure naming rules live in card_a188.py: R1-INVALID / COST / CARRY / SPLIT / NO-GAIN, first matching, three-valued.
Bars 1, 2, 3 and 5 are the PAIRED per-anchor clip-cluster bootstrap of perclip_a188.py (one weight matrix, B 2,000, the same resamples for both arms and both pairs); bar 4 is read_acfam_a188.py (four families, 13 cells, paired episode-cluster bootstrap B 2,000).
Two arms, each against its OWN-seed control (a pod control is never one):
  C0R1Bb_s0 (fine-tune seed 100, A188, pseudo seed 9056) vs C0R0Bb_s0 (ADD185, 9048)      C0R1Bc_s0 (seed 200, A188, 9057) vs C0R0Bc_s0 (ADD187's run, 9055).
Bar 5: V2Eb_s0 (ADD186) minus C0R0Bb_s0 on the 6 s cell reads separated below 0. Controls: build and trainer records (built rollout lengths equal (10, 7, 3) on the arms and (1, 1, 1) on the controls, no act-cons key), argv difference audit, tree and cache binding, reader reproduction of every banked A3 skill
(PERCLIP json of every arm, control and parent), r1 copy-last exactly 0, c9 zero offset, r3 against ADD155. The A4 lead_gap cell is printed, labelled CONFOUNDED, and decides nothing (card section 1 and 3).
Beside (decide no name): every A3 cell at L2 and L3, the six pairs of section 1 and this card in one table, headway (two seeds, quoted only if its controls pass), wall time per step, single-seed family costs against the control pairs' largest |D|.
Writes OUT/RESULT_A188.json and OUT/VERDICT_A188.md. Output dir: $A188_READ_DIR (default C:/Users/Admin/v8proof_reads_a188)."""
import glob, importlib.util, io, json, math, os, sys

V = os.environ.get("A188_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _sib(n):
    return HERE + "/" + n if os.path.exists(HERE + "/" + n) else V + "/anticopy/read2/" + n


C = _load("card_a188", os.environ.get("A188_CARD_PY") or _sib("card_a188.py"))
P = _load("perclip_a188", os.environ.get("A188_PERCLIP_PY") or _sib("perclip_a188.py"))
OUT = os.environ.get("A188_READ_DIR", "C:/Users/Admin/v8proof_reads_a188")
A185 = os.environ.get("A188_A185_DIR", "C:/Users/Admin/v8proof_reads_a185b2")                 # ADD185's finished reads: read only
A186 = os.environ.get("A188_A186_DIR", "C:/Users/Admin/v8proof_reads_a186")                   # ADD186's finished reads: read only
A157 = os.environ.get("A188_A157_DIR", "C:/Users/Admin/v8proof_reads_a157")
A156 = os.environ.get("A188_A156_DIR", "C:/Users/Admin/v8proof_reads")                        # ADD156 reads (CTL, RKHI, RKLO)
RUNS = os.environ.get("A188_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PAIRS = list(C.PAIRS)                                                  # C0R1Bb_s0, C0R1Bc_s0
CTL = dict(C.CONTROL_OF)
FAMPAIR = {"C0R1Bb_s0": "C0R1Bb-C0R0Bb", "C0R1Bc_s0": "C0R1Bc-C0R0Bc"}          # family pair of each arm (read_acfam_a188.py)
CTL_PAIRS = ["CTL C0R0Bb-C0R0B", "CTL C0R0Bc-C0R0B", "CTL C0R0Bc-C0R0Bb"]
FOLDER = {"C0R1Bb_s0": "A188_C0R1Bb_s0", "C0R1Bc_s0": "A188_C0R1Bc_s0", "C0R0Bc_s0": "A187_C0R0Bc_s0", "C0R0Bb_s0": "A185B2_C0R0Bb_s0", "C0R0B_s0": "A185B2_C0R0B_s0", "V2Eb_s0": "A186_V2Eb_s0"}
PSEUDO_SEED = {"A188_C0R1Bb_s0": 9056, "A188_C0R1Bc_s0": 9057, "A187_C0R0Bc_s0": 9055, "A185B2_C0R0Bb_s0": 9048, "A185B2_C0R0B_s0": 9047, "A186_V2Eb_s0": 9051}
NEW_RUNS = ["C0R0Bc_s0", "C0R1Bb_s0", "C0R1Bc_s0"]
TAIL = ["--wm-rollout-k", "10", "7", "3"]
SEED_VALUE = {"C0R1Bb_s0": "100", "C0R1Bc_s0": "200"}


def rh_sha():
    sys.path.insert(0, V + "/anticopy/read2")
    return _load("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py").RH_SHA


def J(p):
    return json.load(io.open(p, encoding="utf-8"))


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def three(vals):
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def _dir_of(r):
    return OUT if FOLDER[r].startswith(("A187_", "A188_")) else (A185 if FOLDER[r].startswith("A185B2_") else A186)


def imag_path(r):
    return f"{_dir_of(r)}/anticopy/{FOLDER[r]}/imag/RESULT_IMAG_s{PSEUDO_SEED[FOLDER[r]]}.json"


def perclip_path(r, ext):
    return f"{OUT}/perclip/PERCLIP_{r}.{ext}"


# ---------------------------------------------------------------- controls
def _argv_of(label):
    for p in (f"{RUNS}/{label}/argv.json", f"{RUNS}/{label}/RUN_RECORD.json"):
        if os.path.exists(p):
            a = J(p).get("argv")
            if isinstance(a, list):
                return a
    return None


def argv_audit(new, old, seed_value, tail=TAIL):
    """card section 7: the arm's argv equals its control's argv in every token except the value after --out, and carries the tail --wm-rollout-k 10 7 3 appended (where ADD157's C0R1_s0 argv has it); the seed value equals the arm's fine-tune seed.
    pass None while an argv is absent"""
    if new is None or old is None:
        return {"pass": None}
    n = len(tail)
    if len(new) != len(old) + n or new[-n:] != tail:
        return {"pass": False, "note": "argv length or tail differs", "len_new": len(new), "len_old": len(old)}
    if "--out" not in old or "--seed" not in old:
        return {"pass": False, "note": "--out or --seed missing"}
    diff = [i for i in range(len(old)) if new[i] != old[i]]
    allowed = [old.index("--out") + 1]
    ok = diff == allowed and new[old.index("--seed") + 1] == seed_value and "--wm-rollout-k" not in old
    return {"pass": bool(ok), "differing_indices": diff, "allowed": allowed, "seed_value": new[old.index("--seed") + 1], "tail": new[-n:]}


def _bound(new_dir, par_dir):
    pn, pp = f"{new_dir}/PASS.json", f"{par_dir}/PASS.json"
    if not (os.path.exists(pn) and os.path.exists(pp)):
        return None
    a, b = J(pn), J(pp)
    return bool(all(a.get(k) is not None and a.get(k) == b.get(k) for k in ("tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256")))


def act_cons_keys(o):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if str(k).startswith(("act_cons", "w_act_cons", "probe_base")):
                out.append(k)
            out += act_cons_keys(v)
    elif isinstance(o, list):
        for v in o:
            out += act_cons_keys(v)
    return out


def run_controls(runs_dir, r, rh_sha=None):
    """the trainer record of one new run: selfcheck declared-vs-built PASS, G-LIVE terms finite, PASS.json and RUN_RECORD agree, tree and cache equal to the parent's, step 0 = RH_s0, dagger off, built rollout lengths (10, 7, 3) on an arm and (1, 1, 1) / absent on the control,
    no act-cons key at any depth of the selfcheck and no act_cons key in a logged row"""
    d = f"{runs_dir}/{FOLDER[r]}"
    e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json", "train_log.jsonl"))}
    if not e["present"]:
        return e
    sc, pas, rr = J(f"{d}/selfcheck.json"), J(f"{d}/PASS.json"), J(f"{d}/RUN_RECORD.json")
    lv = sc.get("levers") or {}
    live = sc.get("live") or {}
    terms = live.get("terms") or {}
    ic = (sc.get("info") or {}).get("init_ckpt") or lv.get("init_ckpt") or {}
    arm = r in CTL
    e["selfcheck_declared_vs_built_PASS"] = bool(sc.get("declared_vs_built") == "PASS" and live.get("pass") is True)
    e["glive_terms_finite"] = bool(terms) and all(_isnum(v) for v in terms.values()) and not live.get("missing_terms") and not live.get("unexpected_terms")
    e["PASS_json_pass"] = bool(pas.get("PASS") is True and pas.get("run") == r)
    e["run_record_argv_equals_PASS"] = bool(rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r)
    par = "C0R0Bb_s0" if r == "C0R1Bb_s0" else "C0R0B_s0" if r == "C0R0Bc_s0" else "C0R0Bc_s0"
    e["PASS_binds_tree_and_cache_equal_to_parent_" + par] = _bound(d, f"{runs_dir}/{FOLDER[par]}")
    e["init_step0_applied_no_mismatch"] = bool(ic.get("applied") is True and ic.get("n_mismatch_after_load") == 0 and (rh_sha is None or ic.get("sha256") == rh_sha))
    e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
    ak = act_cons_keys(sc)
    rows = [json.loads(ln) for ln in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if ln.strip()]
    e["no_act_cons_key_in_selfcheck"] = not ak
    e["no_act_cons_key_in_logged_rows"] = bool(rows) and not any(str(k).startswith("act_cons") for x in rows for k in x)
    wl = lv.get("wm_ladder_readback") or {}
    k = (wl.get("built") or {}).get("k")
    if arm:
        e["built_rollout_lengths_equal_10_7_3"] = bool(k == [10, 7, 3] and (wl.get("declared") or {}).get("wm_rollout_k") == [10, 7, 3])
        pj = perclip_path(r, "json")
        e["checkpoint_cfg_rollout_lengths_equal_10_7_3"] = (J(pj).get("built_wm_rollout_k") == [10, 7, 3]) if os.path.exists(pj) else None
    else:
        e["built_rollout_lengths_are_1_1_1_or_absent"] = bool(k is None or k == [1, 1, 1])
        pj = perclip_path(r, "json")
        e["checkpoint_cfg_rollout_lengths_equal_1_1_1"] = (J(pj).get("built_wm_rollout_k") == [1, 1, 1]) if os.path.exists(pj) else None
    e["PASS"] = three([v for kk, v in e.items() if kk not in ("present", "PASS")])
    return e


def reproduction_controls():
    """every arm, control and parent read per anchor reproduces its banked (or this run's own) RESULT_IMAG to 1e-6: A3 skills speed and lead_gap at L2 k5 / k15, intervals, A4 L2 k5 slopes"""
    out = {}
    for r in ("C0R1Bb_s0", "C0R1Bc_s0", "C0R0Bc_s0", "C0R0Bb_s0", "V2Eb_s0"):
        p = perclip_path(r, "json")
        out[r] = (J(p).get("reproduces_1e-6") if os.path.exists(p) else None)
    return out


def reader_controls():
    R = {"r1_copylast_exact_zero_per_run": {}, "c9_zero_offset_all_zero_per_run": {}}
    for r in NEW_RUNS:
        p = f"{OUT}/anticopy_r1/{FOLDER[r]}/R1_RESULT.json"
        R["r1_copylast_exact_zero_per_run"][r] = J(p)["pass"] if os.path.exists(p) else None
        p = imag_path(r)
        R["c9_zero_offset_all_zero_per_run"][r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    p3 = f"{A186}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        sys.path.insert(0, V + "/anticopy/read2")
        B = _load("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py")
        m = B.maxrel(B.strip(J(p3)), B.strip(J(ADD155)))
        R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result (ADD186's folder) or ADD155 reference absent"}
    return R


def controls_of(arm, rc, run_c, argv_c, repro, rd):
    """the three-valued control verdict of the pair of one arm"""
    ctl = CTL[arm]
    ctl_rec = (run_c[ctl].get("PASS") if run_c[ctl].get("present") else None) if ctl in run_c else True          # ADD185's control carries its own record (its card read it)
    vals = [run_c[arm].get("PASS") if run_c[arm].get("present") else None, ctl_rec,
            argv_c[arm]["pass"], repro.get(arm), repro.get(ctl), rd["r1_copylast_exact_zero_per_run"].get(arm), rd["c9_zero_offset_all_zero_per_run"].get(arm), rd["r3_RH_s0_reread_vs_ADD155"]["pass"]]
    if ctl in NEW_RUNS:
        vals += [rd["r1_copylast_exact_zero_per_run"].get(ctl), rd["c9_zero_offset_all_zero_per_run"].get(ctl)]
    return three(vals)


# ---------------------------------------------------------------- reads
def cells_of_arm(fam, arm):
    """bar 4 input of one arm: {"complete", "worse": [cells separated worse in its own-seed pair]}; complete = all four families of the pair were read"""
    pr = (((fam or {}).get("bar3") or {}).get("ADD188") or {}).get("pairs", {}).get(FAMPAIR[arm])
    if not pr:
        return {"complete": False, "worse": []}
    cells = (((fam or {}).get("pairs") or {}).get(FAMPAIR[arm]) or {}).get("cells") or {}
    worse = sorted(k for k, c in cells.items() if c.get("separated_worse")) or list(pr.get("separated_worse_cells") or [])
    return {"complete": bool(pr.get("complete")), "worse": worse}


def load_perclip():
    out = {}
    for r in ("C0R1Bb_s0", "C0R1Bc_s0", "C0R0Bc_s0", "C0R0Bb_s0", "V2Eb_s0"):
        p = perclip_path(r, "npz")
        out[r] = P.load(p) if os.path.exists(p) else None
    return out


def paired_reads(pc, W):
    """bars 1, 2, 3 on the two pairs and bar 5; every value None while an input is absent"""
    rows, bars, b5 = {}, None, None
    for a in PAIRS:
        if pc.get(a) is not None and pc.get(CTL[a]) is not None:
            rows[a] = P.read_pair(pc[a], pc[CTL[a]], W)
    if len(rows) == 2:
        bars = P.bars(rows)
    r5 = None
    if pc.get("V2Eb_s0") is not None and pc.get("C0R0Bb_s0") is not None:
        r5 = P.read_pair(pc["V2Eb_s0"], pc["C0R0Bb_s0"], W)
        b5 = P.bar5(r5)
    return rows, bars, b5, r5


def decide(rows, bars, b5, controls_ok, fam):
    """pure: card name from the reads"""
    inp = {"controls_ok": controls_ok, "bar5": None if b5 is None else b5["pass"],
           "bars": {"b" + k[-1]: (None if bars is None else bars[k]["pass"]) for k in ("bar1", "bar2", "bar3")},
           "d6": {a: (rows[a]["A3|speed|k15"]["D"] if a in rows else None) for a in PAIRS}, "cells": {a: cells_of_arm(fam, a) for a in PAIRS}}
    name, why, det = C.card_name(inp)
    return inp, name, why, det


def family_beside(fam):
    out = {}
    fl = ((fam or {}).get("floor") or {}).get("cells") or {}
    for a in PAIRS:
        cells = (((fam or {}).get("pairs") or {}).get(FAMPAIR[a]) or {}).get("cells")
        if cells is None:
            out[a] = None
            continue
        rows = []
        for k, c in cells.items():
            f = fl.get(k)
            fd = None if f is None else f.get("max_abs_D", abs(f["D"]) if f.get("D") is not None else None)
            within = None if fd is None or c.get("D") is None else bool(abs(c["D"]) <= fd)
            rows.append({"cell": k, "D": c.get("D"), "interval": c.get("interval"), "separated_worse": bool(c.get("separated_worse")), "floor_max_abs_D": fd, "abs_D_within_floor": bool(within), "floor_cell_read": f is not None})
        out[a] = {"n_cells": len(rows), "separated_worse": [r for r in rows if r["separated_worse"]], "n_abs_D_within_floor": sum(1 for r in rows if r["abs_D_within_floor"]),
                  "control_pairs_read": ((fam or {}).get("floor") or {}).get("control_pairs_read"), "floor_complete": ((fam or {}).get("floor") or {}).get("complete")}
    return out


def single_costs_beside(fam, cells_in):
    sc = C.single_costs(cells_in)
    fl = ((fam or {}).get("floor") or {}).get("cells") or {}
    out = {}
    for a in PAIRS:
        cells = (((fam or {}).get("pairs") or {}).get(FAMPAIR[a]) or {}).get("cells") or {}
        out[a] = [{"cell": k, "D": (cells.get(k) or {}).get("D"), "interval": (cells.get(k) or {}).get("interval"), "floor_max_abs_D": (fl.get(k) or {}).get("max_abs_D")} for k in sc[a]]
    return out


def headway_status(hw):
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
        pairs[nm] = {"seeds_read": p.get("seeds_read"), "n_cells": len(cells), "verdict_counts": lab}
    return {"status": "read", "pairs": pairs}


def a3_cells_beside():
    """every A3 cell at L2 and L3 (speed, lead_gap, nearest-agent position, closing speed): skill per run and the arm minus its own control, from each run's imag file"""
    out = {}
    for a in PAIRS:
        g, ref = (J(imag_path(a)) if os.path.exists(imag_path(a)) else None), (J(imag_path(CTL[a])) if os.path.exists(imag_path(CTL[a])) else None)
        if g is None or ref is None:
            out[a] = None
            continue
        rows = {}
        for k, v in g["A3"].items():
            if k.startswith(("L2|", "L3|")) and "skill" in v and "skill" in (ref["A3"].get(k) or {}):
                rows[k] = {"arm_skill": v["skill"], "control_skill": ref["A3"][k]["skill"], "skill_minus_control": v["skill"] - ref["A3"][k]["skill"], "arm_ci": v.get("ci"), "n": v.get("n")}
        out[a] = rows
    return out


def a4_lead_gap_beside(rows):
    """A4 L2 k5 lead_gap slope per pair: printed, labelled CONFOUNDED with ego speed (row 280), decides nothing"""
    return {a: {"label": "CONFOUNDED (ego speed moves the gap reader 1.41 m per m/s; row 280); decides nothing", "arm": rows[a]["A4|lead_gap"]["arm"], "control": rows[a]["A4|lead_gap"]["control"], "D": rows[a]["A4|lead_gap"]["D"], "interval": rows[a]["A4|lead_gap"]["interval"]} for a in rows}


def six_pairs_table():
    """card section 5: the pairs of section 1 (ADD156, ADD157) and this card in one table: A3 skill difference at 2 s (L2 k5), 6 s (L2 k15), 12 s (L3 k15) and the A4 speed slope of the pair"""
    def imag(label, root):
        g = sorted(glob.glob(f"{root}/anticopy/{label}/imag/RESULT_IMAG_s*.json"))
        return J(g[0]) if g else None
    spec = [("RKHI_s0-CTL_s0", ("RKHI_s0", A156), ("CTL_s0", A156)), ("RKHI_s1-CTL_s1", ("RKHI_s1", A156), ("CTL_s1", A156)), ("C0R1_s0-C0R0_s0", ("A157_C0R1_s0", A157), ("A157_C0R0_s0", A157)),
            ("C0R1_s1-C0R0_s1", ("A157_C0R1_s1", A157), ("A157_C0R0_s1", A157)), ("RKLO_s0-CTL_s0", ("RKLO_s0", A156), ("CTL_s0", A156)), ("RKLO_s1-CTL_s1", ("RKLO_s1", A156), ("CTL_s1", A156))]
    rows = {}
    for nm, (la, ra), (lc, rc) in spec:
        a, c = imag(la, ra), imag(lc, rc)
        rows[nm] = None if a is None or c is None else _pair_row(a, c)
    for arm in PAIRS:
        a = J(imag_path(arm)) if os.path.exists(imag_path(arm)) else None
        c = J(imag_path(CTL[arm])) if os.path.exists(imag_path(CTL[arm])) else None
        rows["%s-%s (this card)" % (arm, CTL[arm])] = None if a is None or c is None else _pair_row(a, c)
    return rows


def _pair_row(a, c):
    f = lambda R, k: R["A3"][k]["skill"]
    return {"D_2s_L2k5": f(a, "L2|k5|speed") - f(c, "L2|k5|speed"), "D_6s_L2k15": f(a, "L2|k15|speed") - f(c, "L2|k15|speed"), "D_12s_L3k15": f(a, "L3|k15|speed") - f(c, "L3|k15|speed"),
            "A4_speed_slope_2s": [c["A4"]["L2|k5|lon|speed"]["slope"], a["A4"]["L2|k5|lon|speed"]["slope"]]}


def wall_time_beside():
    out = {}
    for r in NEW_RUNS:
        p = f"{RUNS}/{FOLDER[r]}/summary.json"
        if os.path.exists(p):
            s = J(p)
            out[r] = {"seconds": s.get("seconds"), "steps": s.get("steps"), "s_per_step": (s["seconds"] / s["steps"]) if s.get("seconds") and s.get("steps") else None}
        else:
            out[r] = None
    for r, lab in (("C0R0Bb_s0", "A185B2_C0R0Bb_s0"),):
        p = f"{RUNS}/{lab}/summary.json"
        if os.path.exists(p):
            s = J(p)
            out[r] = {"seconds": s.get("seconds"), "steps": s.get("steps"), "s_per_step": (s["seconds"] / s["steps"]) if s.get("seconds") and s.get("steps") else None}
    for arm in PAIRS:
        a, c = out.get(arm), out.get(CTL[arm])
        out[arm + "_ratio_to_control"] = None if not a or not c or not a.get("s_per_step") or not c.get("s_per_step") else a["s_per_step"] / c["s_per_step"]
    return out


def main(argv=None):
    pc = load_perclip()
    W = P.weights(141)
    fam_p = f"{OUT}/fam/read/acfam_a188/READ_ACFAM.json"
    fam = J(fam_p) if os.path.exists(fam_p) else None
    hw_p = f"{OUT}/fam/read/hw2_a188/RESULT_HEADWAY.json"
    hw = J(hw_p) if os.path.exists(hw_p) else None
    rows, bars, b5, r5 = paired_reads(pc, W)
    rh = rh_sha()
    run_c = {r: run_controls(RUNS, r, rh) for r in NEW_RUNS}
    argv_c = {a: argv_audit(_argv_of(FOLDER[a]), _argv_of(FOLDER[CTL[a]]), SEED_VALUE[a]) for a in PAIRS}
    repro = reproduction_controls()
    rd = reader_controls()
    ok = {a: controls_of(a, None, run_c, argv_c, repro, rd) for a in PAIRS}
    inp, name, why, det = decide(rows, bars, b5, ok, fam)
    cells_in = inp["cells"]
    res = {"card": "PREREG_V8F_PROOF_ADD188 (frozen)", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2; headway T1-kin", "card_name": name, "card_name_why": why, "card_name_detail": det,
           "pending": name.startswith("PENDING"), "inputs": inp, "estimator": "paired per-anchor clip-cluster bootstrap over the 141 eval clips, B 2,000, one weight matrix for every arm and pair, interval = percentiles 2.5 / 97.5 (perclip_a188.py); families paired episode-cluster bootstrap B 2,000 (read_acfam_a188.py)",
           "bars": ({"bar1": bars["bar1"], "bar2": bars["bar2"], "bar3": bars["bar3"]} if bars else None), "bar4_family_cost": {a: cells_of_arm(fam, a) for a in PAIRS}, "bar5": b5,
           "pair_rows": {a: P.strip_boot(rows[a]) for a in rows}, "bar5_rows": None if r5 is None else P.strip_boot(r5),
           "controls": {"run": run_c, "argv_audit": argv_c, "reader_reproduction_1e-6": repro, "reader": rd, "ALL_PASS_per_arm": ok},
           "family_cells_beside": family_beside(fam), "single_seed_costs_beside": single_costs_beside(fam, cells_in), "A3_cells_L2_L3_beside": a3_cells_beside(), "A4_lead_gap_confounded_beside": a4_lead_gap_beside(rows),
           "six_pairs_and_this_card_beside": six_pairs_table(), "headway_beside": headway_status(hw), "wall_time_per_step_beside": wall_time_beside(),
           "families_file": fam_p if fam else None, "headway_file": hw_p if hw else None, "machine_stamp": "box 2 (RTX 4060 8 GB), one machine for the two arms and the control C0R0Bc_s0; C0R0Bb_s0 from ADD185 on the same machine",
           "limits": "One base (RH_s0), two unseen fine-tune seeds, one machine. A gain says the world model predicts the car's own speed better over 6 s; it does not say the car drives better and says nothing about the lead vehicle. "
                     "The paired clip-cluster interval answers 'another draw of episodes', not 'another training run' (H-ESTIM-SEED-1): the seed floor is read from the control pairs' differences listed beside."}
    io.open(f"{OUT}/RESULT_A188.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    io.open(f"{OUT}/VERDICT_A188.md", "w", encoding="utf-8", newline="\n").write("\n".join(verdict_lines(res)) + "\n")
    print("WROTE", f"{OUT}/RESULT_A188.json", res["card_name"], "headway:", res["headway_beside"]["status"])
    return 0


def verdict_lines(res):
    det = res["card_name_detail"]
    L = ["# ADD188 R1 verdict (longer training rollout --wm-rollout-k 10 7 3 on unseen fine-tune seeds 100 and 200, box 2; generated by assemble_a188.py)", "",
         "Card name: **%s** %s" % (res["card_name"], res["card_name_why"]), "Row %s; committed next lever: %s" % (det.get("row"), det.get("next_lever")), "Row states (True / False / None): %s" % json.dumps(det.get("rows_state")), ""]
    b = res.get("bars")
    if b:
        L += ["## Bars (T0, paired per-anchor clip-cluster bootstrap, B 2,000)", "* bar 1 (D6 at 6 s, L2 k15 speed skill, arm minus own-seed control): %s; %s" % (b["bar1"]["pass"], json.dumps({k: b["bar1"][k] for k in ("D6", "D6_interval", "mean_D6", "mean_interval")})),
              "* bar 2 (no loss at 2 s): %s; %s" % (b["bar2"]["pass"], json.dumps({k: b["bar2"][k] for k in ("D2", "interval", "separated_below")})),
              "* bar 3 (A4 L2 k5 speed slope kept): %s; %s" % (b["bar3"]["pass"], json.dumps({k: b["bar3"][k] for k in ("D_slope", "interval", "separated_below", "arm_control_slopes")}))]
    else:
        L += ["## Bars: NOT READ (a per-anchor file is absent)"]
    L += ["* bar 4 (cost, four families, 13 cells): %s" % json.dumps(res["bar4_family_cost"]), "* bar 5 (V2Eb_s0 - C0R0Bb_s0 on the 6 s cell, must be separated below 0): %s" % json.dumps(res["bar5"]), "",
          "Controls ALL_PASS per arm: %s" % json.dumps(res["controls"]["ALL_PASS_per_arm"]), "Reader reproduction (1e-6): %s" % json.dumps(res["controls"]["reader_reproduction_1e-6"]), "Argv audit: %s" % json.dumps(res["controls"]["argv_audit"]), ""]
    L += ["## Every family cell separated worse than its own-seed control (cost floor = the largest |D| among the three control pairs)", ""]
    for a, x in res["family_cells_beside"].items():
        if x is None:
            L.append("* %s: NOT READ (no pair block in READ_ACFAM.json)" % a)
            continue
        L.append("* %s: %d of %d cells separated worse; control pairs read %s, floor complete %s" % (a, len(x["separated_worse"]), x["n_cells"], x.get("control_pairs_read"), x.get("floor_complete")))
        for r in x["separated_worse"]:
            L.append("    - %s D %s interval %s; floor |D| %s; inside floor %s" % (r["cell"], r["D"], r["interval"], r["floor_max_abs_D"], r["abs_D_within_floor"]))
    L += ["", "## Beside (decide no name)", "* single-seed family costs: %s" % json.dumps(res["single_seed_costs_beside"], default=str), "* A4 lead_gap (CONFOUNDED with ego speed): %s" % json.dumps(res["A4_lead_gap_confounded_beside"], default=str),
          "* six pairs of section 1 and this card: %s" % json.dumps(res["six_pairs_and_this_card_beside"], default=str), "* A3 cells at L2 and L3: %s" % json.dumps(res["A3_cells_L2_L3_beside"], default=str)[:6000],
          "* headway (two seeds): %s" % res["headway_beside"]["status"] + ("" if res["headway_beside"]["pairs"] is None else " " + json.dumps(res["headway_beside"]["pairs"], default=str)), "* wall time per step: %s" % json.dumps(res["wall_time_per_step_beside"]), "",
          "Tier stamps: A3/A4 T0; families and headway T1-kin/hb0.2. " + res["limits"]]
    return L


if __name__ == "__main__":
    sys.exit(main())
