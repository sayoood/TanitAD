#!/usr/bin/env python3
r"""assemble_a179.py -- ADD179 (ACTCONS-CAL) assembler, card PREREG_V8F_PROOF_ADD179.md sections 5 and 6, written before any read exists; NOT run on real data by its author.
Derived from assemble_a157.py (unedited). Inputs (READ_DIR = $A179_READ_DIR or C:/Users/Admin/v8proof_reads_a179; REUSED = $A179_REUSED_DIR or C:/Users/Admin/v8proof_reads_a157):
  anticopy/A179_<RUN>/imag/RESULT_IMAG_s<P>.json      A2/A3/A4 of ADD155 on each new arm (T0), pseudo seeds 9029..9033 (ac_reads_driver_a179.py); RUN in C1P_s0, NEG3_s0, C1P_s1, C0R0_s2, C1P_s2
  REUSED/anticopy/A157_C0R0_s<b>/imag/RESULT_IMAG_s<P>.json   C0R0_s0 (9019) and C0R0_s1 (9023) of ADD157 (reused, not re-read)
  anticopy_r1/A179_<RUN>/R1_RESULT.json               control r1 (copy-last) on each new arm
  anticopy/r3/imag/RESULT_IMAG_s9008.json             control r3: RH_s0 re-read vs ADD155's RESULT_IMAG_s0.json (rel 1e-9; same read as ADD157's r3)
  ceiling/<label>/READER_CEILING.json                 reader ceiling c*_X (reader_ceiling_a179.py) of each new arm's own extraction and of the reused C0R0_s0 / C0R0_s1 extractions
  REUSED/RESULT_A157.json  floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0  the bar 4 / bar 5 floor 0.257 (|C0R0b - C0R0| at RH_s0), cross-checked against the two A157 imag files
  fam/read/acfam_a179/READ_ACFAM.json                 the four families (read_acfam_a179.py: bar 3 pair C1P-C0R0 pooled over the bases; floor and NEG3 pairs beside)   [PENDING while absent]
  fam/read/hw_a179/RESULT_HEADWAY.json                headway / time-gap (beside, decides nothing)                                                                     [optional]
  build: F:/TanitAD-scratch/v8proof/actcons179/probe/{CALIB179.json, PROBES.sha256, PROBE179_*.pt} and next_arms/a179code/PROBES_ADD179.json
  trainer: C:/Users/Admin/v8proof_runs/A179_<RUN>/{selfcheck.json, PASS.json, RUN_RECORD.json, train_log.jsonl}
Bars (card section 5; X = C1P, C0R0 = C0R0 of the same base):
  1 response   at EACH of the three bases the A4 L2 k5 lead-gap slope s_X has clip-bootstrap lower bound > 0 AND s_X / c*_X lies in [0.5, 1.5] (c*_X: the arm's own extraction)
  2 level kept no L2 lead_gap / speed A3 cell reads WORSE-THAN-COPY (ADD155 label over the three bases) AND the A3 L2|k5 lead_gap skill of X is not separated worse than C0R0's at each base
               (X's copy-minus-imag interval lies entirely below C0R0's: the frozen output holds per-cell intervals only; instrument decision of ADD157, kept)
  3 cost       no cell of the four families separated worse than C0R0 (read_acfam_a179.py: pooled paired interval, entirely on the worse side)
  4 floor      s_X - s_C0R0 at RH_s0 exceeds the floor (0.257, ADD157's reads)
  5 regression NEG3_s0's A4 slope lies BELOW C0R0_s0's by more than the floor
Names, first failing in card order: INVALID (bar 5 or any control of section 6), FAIL-COST (3), FAIL-LEVEL (2), FAIL-RESPONSE (1 or 4; suffix -2OF3 when bar 1 holds at exactly two bases); PASS = ACTCONS-CAL-PASS. Prefix ACTCONS-CAL-.
A name is written only when no EARLIER check is pending; if one is, the first failing check so far is shown as information inside a PENDING line. Beside, deciding nothing: the uncalibrated ADD155 band label on s_X, the term's train-log trajectory, the calibrated probe's own eval reading (NOT COMPUTED), the NEG3 own-probe reading (NOT COMPUTED), the A4 L1 slopes.
Writes READ_DIR/RESULT_A179.json and VERDICT_A179.md."""
import hashlib, io, json, math, os, sys
import numpy as np

V = "F:/TanitAD-scratch/v8proof"
OUT = os.environ.get("A179_READ_DIR", "C:/Users/Admin/v8proof_reads_a179")
REUSED = os.environ.get("A179_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")
RUNS = os.environ.get("A179_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
CALIB = os.environ.get("A179_PROBE_DIR", V + "/actcons179/probe")
PROBES_JSON = os.environ.get("A179_PROBES_JSON", V + "/next_arms/a179code/PROBES_ADD179.json")
FLOOR_KEY = "floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0"
RUNLIST = ["C1P_s0", "NEG3_s0", "C1P_s1", "C0R0_s2", "C1P_s2"]
A157_RUNLIST = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
PSEUDO = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"] + \
         ["A157_" + r for r in A157_RUNLIST] + ["A179_" + r for r in RUNLIST]
SEED = lambda label: 9000 + PSEUDO.index(label)
REUSED_SEED = {"C0R0_s0": 9019, "C0R0_s1": 9023}
RH_SHA = {0: "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", 1: "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9", 2: "0ba5d78e766b6fd1575937bb0659757ab0b091f4c1bf54835ee81c01ba6064eb"}
CEIL_BASE_INTERVAL = {0: [0.097, 0.256], 1: [0.096, 0.261]}       # card section 1 (reader ceiling on RH_s0 / RH_s1 real 2.0 s changes); the ceiling control
K_A4_L2, K_A4_L1, K_A3_L2GAP = "L2|k5|lon|lead_gap", "L1|k10|lon|lead_gap", "L2|k5|lead_gap"
BASES = (0, 1, 2)
PFX = "ACTCONS-CAL-"
PASS_NAME = "ACTCONS-CAL-PASS"
RATIO_BAND = (0.5, 1.5)
J = lambda p: json.load(io.open(p, encoding="utf-8"))
STRIP = ("seconds", "written_utc", "seed", "ckpt_sha256", "ext_sha256", "card", "tool_sha256")


def strip(d):
    if isinstance(d, dict): return {k: strip(v) for k, v in d.items() if k not in STRIP}
    if isinstance(d, list): return [strip(x) for x in d]
    return d


def maxrel(x, y):
    if isinstance(x, dict): return max([maxrel(x[k], y[k]) for k in x] + [0.0]) if set(x) == set(y) else float("inf")
    if isinstance(x, list): return max([maxrel(a, b) for a, b in zip(x, y)] + [0.0]) if len(x) == len(y) else float("inf")
    if isinstance(x, (int, float)) and isinstance(y, (int, float)): return abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0
    return 0.0 if x == y else float("inf")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def a3_label(per):
    if any(p is None or "skill" not in p for p in per): return "n/a"
    if np.mean([p["oracle_r2"] for p in per]) < 0.10: return "UNREADABLE"
    if all(p["ci"][0] > 0 for p in per): return "IMAGINES"
    if all(p["ci"][1] < 0 for p in per): return "WORSE-THAN-COPY"
    if all(p["ci"][0] <= 0 <= p["ci"][1] for p in per): return "COPIES"
    return "SEEDS-DISAGREE"


def a4_label(per):
    if any(p is None or "slope" not in p for p in per): return "n/a"
    mean = float(np.mean([p["slope"] for p in per])); lo = [p["ci"][0] for p in per]; hi = [p["ci"][1] for p in per]
    if all(l > 0 for l in lo): return "KINEMATIC" if 0.5 <= mean <= 1.5 else ("WEAK" if mean < 0.5 else "OVERSHOOT")
    if all(h < 0 for h in hi): return "WRONG-SIGN"
    return "INERT"


def worse_than_copy_cells(R):
    """the L2 lead_gap / speed A3 cells of one arm over its bases that read WORSE-THAN-COPY (ADD155 label)"""
    keys = [k for k in R[0]["A3"] if k.startswith("L2|") and (k.endswith("|lead_gap") or k.endswith("|speed"))]
    return sorted(k for k in keys if a3_label([r["A3"].get(k) for r in R]) == "WORSE-THAN-COPY"), keys


def and3(*xs):
    """three-valued AND: False beats None beats True"""
    if any(x is False for x in xs): return False
    if any(x is None for x in xs): return None
    return True


def decide(imag, ceil, fam, controls_ok, floor, hw=None):
    """imag: {run: RESULT_IMAG dict or None} for C1P_s0..2, C0R0_s0..2, NEG3_s0; ceil: {run: c* or None} for C1P_s0..2; fam: READ_ACFAM-like dict or None; controls_ok: True / False / None;
    floor: the bar 4 / 5 floor or None. Pure; the tests drive it with planted inputs."""
    g = lambda r: imag.get(r)
    slope = lambda r, k=K_A4_L2: (None if g(r) is None else g(r)["A4"][k]["slope"])
    out = {"bars": {}, "names": {}, "floor": floor}
    b5 = None if floor is None or slope("NEG3_s0") is None or slope("C0R0_s0") is None else bool(slope("C0R0_s0") - slope("NEG3_s0") > floor)
    out["bar5"] = {"C0R0_s0_slope": slope("C0R0_s0"), "NEG3_s0_slope": slope("NEG3_s0"), "drop_C0R0_minus_NEG3": (None if b5 is None else slope("C0R0_s0") - slope("NEG3_s0")), "floor": floor, "pass": b5}
    X = "C1P"
    runs = [f"{X}_s{b}" for b in BASES]; refs = [f"C0R0_s{b}" for b in BASES]
    have = all(g(r) is not None for r in runs + refs)
    b = {"complete_inputs": have}
    # bar 1: needs the three C1P reads and the three ceilings
    per = []
    for i, r in enumerate(runs):
        c = (ceil or {}).get(r)
        if g(r) is None or c is None: per.append({"base": i, "slope": None if g(r) is None else slope(r), "ceiling": c, "pass": None}); continue
        c4 = g(r)["A4"][K_A4_L2]; ratio = c4["slope"] / c if c else float("nan")
        ok = bool(c4["ci"][0] > 0 and RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
        per.append({"base": i, "slope": c4["slope"], "ci": c4["ci"], "ceiling": c, "ratio_s_over_cstar": ratio, "lower_bound_positive": bool(c4["ci"][0] > 0), "ratio_in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]), "pass": ok})
    holds = [p["pass"] for p in per]
    bar1 = and3(*holds)
    b["bar1"] = {"per_base": per, "n_hold": sum(1 for h in holds if h is True), "n_known": sum(1 for h in holds if h is not None), "pass": bar1, "band": list(RATIO_BAND)}
    if have:
        R = [g(r) for r in runs]; Rc = [g(r) for r in refs]
        worse, keys = worse_than_copy_cells(R)
        sw = [bool(R[i]["A3"][K_A3_L2GAP]["ci"][1] < Rc[i]["A3"][K_A3_L2GAP]["ci"][0]) for i in range(3)]
        per_base_worse = [sorted(k for k in keys if a3_label([R[i]["A3"].get(k)]) == "WORSE-THAN-COPY") for i in range(3)]
        b["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_L2k5_lead_gap_skill": [r["A3"][K_A3_L2GAP]["skill"] for r in R], "C0R0_skill": [r["A3"][K_A3_L2GAP]["skill"] for r in Rc],
                     "separated_worse_than_C0R0_per_base": sw, "worse_than_copy_cells_per_base_beside": per_base_worse, "pass": (not worse) and not any(sw)}
        b["A4_uncalibrated_ADD155_label_beside"] = a4_label([r["A4"][K_A4_L2] for r in R])
        b["A4_L1_label_beside"] = a4_label([r["A4"][K_A4_L1] for r in R])
    d4 = None if slope("C1P_s0") is None or slope("C0R0_s0") is None else slope("C1P_s0") - slope("C0R0_s0")
    b["bar4"] = {"diff_X_minus_C0R0_s0": d4, "floor": floor, "pass": (None if d4 is None or floor is None else bool(d4 > floor))}
    pr = (((fam or {}).get("bar3") or {}).get("ADD179") or {}).get("pairs", {}).get("C1P-C0R0")
    st = None if pr is None else pr["bar3"]
    b["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": (False if st == "FAIL" else (True if st == "PASS" else None))}
    out["bars"][X] = b
    # name, first failing in the card's order; a name needs every EARLIER check decided
    resp = and3(b["bar1"]["pass"], b["bar4"]["pass"])
    chk = [("INVALID", and3(controls_ok, b5)), ("FAIL-COST", b["bar3"]["pass"]), ("FAIL-LEVEL", (b.get("bar2") or {}).get("pass")), ("FAIL-RESPONSE", resp)]
    name = None; pending = []; first_fail = None
    for nm, v in chk:
        if v is False:
            first_fail = nm
            if nm == "FAIL-RESPONSE":
                if bar1 is False and b["bar1"]["n_known"] == 3 and b["bar1"]["n_hold"] == 2: first_fail += "-2OF3"
                elif bar1 is None: pending.append("bar 1 (suffix rule needs the three bases)")
            break
        if v is None: pending.append(nm)
    if first_fail is None and not pending: name = PASS_NAME
    elif first_fail is not None and not pending: name = PFX + first_fail
    else:
        name = "PENDING (undecided checks: %s)" % ", ".join(pending)
        if first_fail is not None: name += "; first failing so far: %s%s" % (PFX, first_fail)
    out["names"][X] = name
    out["headway_beside"] = ("read" if hw else "not read")
    return out


# ---------------------------------------------------------------- build controls (card section 6, Build)
def build_controls(calib_dir=None, probes_json=None):
    calib_dir = calib_dir or CALIB; probes_json = probes_json or PROBES_JSON
    import torch
    C = {}
    cal = J(f"{calib_dir}/CALIB179.json"); pj = J(probes_json); files = cal["files"]
    C["calib_refusal_did_not_fire"] = all(cal["bases"][f"RH_s{b}"]["c_r"] > 0 and cal["bases"][f"RH_s{b}"]["ci"][0] > 0 for b in BASES)
    ps = {}
    for ln in io.open(f"{calib_dir}/PROBES.sha256", encoding="utf-8"):
        p = ln.split()
        if len(p) == 2: ps[p[1]] = p[0]
    names = {"s0": "PROBE179_RH_s0.pt", "s1": "PROBE179_RH_s1.pt", "s2": "PROBE179_RH_s2.pt", "s0_N3": "PROBE179_RH_s0_N3.pt"}
    C["probes_sha256_file_equals_calib"] = all(ps.get(names[k]) == files[k] for k in names)
    C["probe_files_sha_equal_calib"] = all(os.path.exists(f"{calib_dir}/{names[k]}") and sha_file(f"{calib_dir}/{names[k]}") == files[k] for k in names)
    C["probes_json_shas_equal_calib"] = all(pj["probes"].get(k) == files[k] for k in names)
    meta_ok, w_ok = True, True
    loaded = {k: torch.load(f"{calib_dir}/{names[k]}", map_location="cpu", weights_only=False) for k in names if os.path.exists(f"{calib_dir}/{names[k]}")}
    for k, base in (("s0", 0), ("s1", 1), ("s2", 2), ("s0_N3", 0)):
        if k not in loaded: meta_ok = w_ok = False; continue
        meta_ok = meta_ok and loaded[k]["meta"].get("base_sha256") == RH_SHA[base]
    for b in BASES:
        if f"s{b}" not in loaded: w_ok = False; continue
        gp = torch.load(cal["bases"][f"RH_s{b}"]["base_probe"], map_location="cpu", weights_only=False)
        cr = float(cal["bases"][f"RH_s{b}"]["c_r"])
        w_ok = w_ok and bool(torch.allclose(loaded[f"s{b}"]["w"].double(), gp["w"].double() / cr, rtol=1e-5, atol=1e-9))
        if b == 0 and "s0_N3" in loaded:
            w_ok = w_ok and bool(torch.allclose(loaded["s0_N3"]["w"].double(), -gp["w"].double() / 3.0, rtol=1e-5, atol=1e-9))
    C["probe_meta_base_sha256_equals_base_checkpoint"] = bool(meta_ok)
    C["probe_w_equals_base_w_over_c_r_and_neg3_is_minus_third"] = bool(w_ok)
    C["probes_json_W_equals_0.0001_c_r_and_neg3_0.0003"] = all(abs(float(pj["w"][f"s{b}"]) - 1e-4 * cal["bases"][f"RH_s{b}"]["c_r"]) <= 1e-9 for b in BASES) and abs(float(pj["w"]["s0_N3"]) - 3e-4) <= 1e-12
    C["PASS"] = all(v is True for k, v in C.items() if k != "PASS")
    exp = {"files": files, "W": {k: float(v) for k, v in pj["w"].items()}}
    return C, exp


# ---------------------------------------------------------------- run controls (card section 6, Trainer)
def expected_of(run, exp):
    base = int(run[-1])
    if run.startswith("NEG3"): return exp["files"]["s0_N3"], exp["W"]["s0_N3"]
    if run.startswith("C1P"): return exp["files"][f"s{base}"], exp["W"][f"s{base}"]
    return None, None


def run_controls(runs_dir, exp):
    C = {}
    for r in RUNLIST:
        c1 = r.startswith(("C1P", "NEG3")); base = int(r[-1]); d = f"{runs_dir}/A179_{r}"
        e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json", "train_log.jsonl"))}
        if e["present"]:
            sc = J(f"{d}/selfcheck.json"); lv = sc["levers"]; ini = lv["init_ckpt"]; pas = J(f"{d}/PASS.json"); rr = J(f"{d}/RUN_RECORD.json")
            terms = (sc.get("live") or {}).get("terms") or {}
            e["selfcheck_declared_vs_built_PASS"] = sc.get("declared_vs_built") == "PASS" and (sc.get("live") or {}).get("pass") is True
            e["glive_terms_finite"] = bool(terms) and all(math.isfinite(float(v)) for v in terms.values()) and not (sc["live"].get("missing_terms")) and not (sc["live"].get("unexpected_terms"))
            e["PASS_json_pass"] = pas.get("PASS") is True and pas.get("run") == r
            e["run_record_argv_equals_PASS"] = rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r
            e["init_step0_equals_RH"] = bool(ini["sha256"] == RH_SHA[base] and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
            e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
            rows = [json.loads(l) for l in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if l.strip()]
            has = [("act_cons" in x, "act_cons_n" in x) for x in rows]
            if c1:
                want_sha, want_w = expected_of(r, exp)
                e["w_act_cons_equals_CALIB_W"] = lv.get("w_act_cons") == want_w
                e["probe_sha_declared"] = lv.get("act_cons_probe_sha256") == want_sha and pas.get("probe_sha256") == want_sha
                e["logs_act_cons_finite"] = bool(rows) and all(a and b for a, b in has) and all(math.isfinite(float(x["act_cons"])) and math.isfinite(float(x["act_cons_n"])) for x in rows)
                ap = sc.get("act_cons_probe", {})
                e["selfcheck_n_valid_positive"] = bool(ap.get("n_valid", 0) > 0)
                e["grad_norms_positive_L2_predictor_macro_actembed"] = bool(ap.get("grad_norm_predictor_L2", 0) > 0 and ap.get("grad_norm_macro_L2", 0) > 0 and ap.get("grad_norm_act_embed", 0) > 0)
                e["grad_exactly_zero_elsewhere"] = ap.get("grad_abs_sum_elsewhere") == 0.0
                e["all_invalid_control_exactly_zero_no_graph"] = ap.get("control_all_invalid_term") == 0.0 and ap.get("control_all_invalid_has_graph") is False
                e["act_cons_probe_pass"] = ap.get("pass") is True
            else:
                e["no_act_cons_keys"] = (not any(a or b for a, b in has)) and "act_cons_probe" not in sc and "act_cons" not in sc and "w_act_cons" not in lv
            e["PASS"] = all(v is True for k, v in e.items() if k not in ("present", "PASS"))
        C[r] = e
    return C


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A179_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A179_{r}/imag/RESULT_IMAG_s{SEED('A179_' + r)}.json"
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_arm"] = r1
    R["r2_c9_zero_offset_all_zero_per_arm"] = c9
    p3 = f"{out_dir}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = maxrel(strip(J(p3)), strip(J(ADD155))); R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result or ADD155 reference absent"}
    return R


def load_ceilings(out_dir=None):
    """c* per label: new arms (ceiling/A179_<RUN>) and the reused controls (ceiling/A157_C0R0_s<b>); None when absent"""
    out_dir = out_dir or OUT
    c = {}
    for lab in ["A179_" + r for r in RUNLIST] + ["A157_C0R0_s0", "A157_C0R0_s1"]:
        p = f"{out_dir}/ceiling/{lab}/READER_CEILING.json"
        c[lab] = J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None
    return c


def ceiling_control(ceilings):
    """section 6: c* of each reused C0R0 extraction lies inside the base interval of section 1 (RH_s0 / RH_s1), else the bar 1 ratio is INVALID"""
    res = {}
    for b in (0, 1):
        c = ceilings.get(f"A157_C0R0_s{b}"); lo, hi = CEIL_BASE_INTERVAL[b]
        res[f"C0R0_s{b}"] = {"c_star": c, "base_interval": [lo, hi], "pass": (None if c is None else bool(lo <= c <= hi))}
    res["PASS"] = and3(res["C0R0_s0"]["pass"], res["C0R0_s1"]["pass"])
    return res


def load_floor(reused_dir=None):
    """the floor: REUSED/RESULT_A157.json key floor.A4_L2_slope_abs_C0R0b_minus_C0R0_s0, cross-checked with the two A157 imag files"""
    reused_dir = reused_dir or REUSED
    p = f"{reused_dir}/RESULT_A157.json"
    if not os.path.exists(p): return None, {"pass": None, "note": "RESULT_A157.json absent"}
    d = J(p); v = d["floor"]["A4_L2_slope_abs_C0R0b_minus_C0R0_s0"]
    a = f"{reused_dir}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json"; bb = f"{reused_dir}/anticopy/A157_C0R0b_s0/imag/RESULT_IMAG_s9027.json"
    if not (os.path.exists(a) and os.path.exists(bb)): return v, {"pass": None, "note": "A157 imag files absent for the cross-check", "floor": v, "key_path": f"{p} :: {FLOOR_KEY}"}
    rec = abs(J(bb)["A4"][K_A4_L2]["slope"] - J(a)["A4"][K_A4_L2]["slope"])
    return v, {"pass": bool(abs(rec - v) <= 1e-9), "floor": v, "recomputed_from_imag_files": rec, "key_path": f"{p} :: {FLOOR_KEY}"}


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A179_{r}/train_log.jsonl"
        if os.path.exists(p):
            rows = [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "act_cons_n_first_last": [rows[0].get("act_cons_n"), rows[-1].get("act_cons_n")]}
    return T


def all_controls(build_c, run_c, rd_c, ceil_c, floor_c):
    vals = [build_c["PASS"]] + [e["PASS"] if e["present"] else None for e in run_c.values()]
    vals += list(rd_c["r1_copylast_exact_zero_per_arm"].values()) + list(rd_c["r2_c9_zero_offset_all_zero_per_arm"].values()) + [rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["PASS"], floor_c["pass"]]
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def gather_imag(out_dir=None, reused_dir=None):
    out_dir = out_dir or OUT; reused_dir = reused_dir or REUSED
    imag = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A179_{r}/imag/RESULT_IMAG_s{SEED('A179_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    for r, P in REUSED_SEED.items():
        p = f"{reused_dir}/anticopy/A157_{r}/imag/RESULT_IMAG_s{P}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    return imag


def main(argv=None):
    imag = gather_imag()
    ceilings = load_ceilings()
    cx = {f"C1P_s{b}": ceilings.get(f"A179_C1P_s{b}") for b in BASES}
    pf = f"{OUT}/fam/read/acfam_a179/READ_ACFAM.json"; fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_a179/RESULT_HEADWAY.json"; hw = J(ph) if os.path.exists(ph) else None
    floor, floor_c = load_floor()
    try:
        build_c, exp = build_controls()
    except Exception as ex:                                              # a build input that cannot be read is a failed control, never a silent pass
        build_c, exp = {"PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:300])}, {"files": {}, "W": {}}
    run_c = run_controls(RUNS, exp) if exp["files"] else {r: {"present": False} for r in RUNLIST}
    rd_c = reader_controls(); ceil_c = ceiling_control(ceilings)
    ok = all_controls(build_c, run_c, rd_c, ceil_c, floor_c)
    res = decide(imag, cx, fam, ok, floor, hw)
    res.update({"card": "PREREG_V8F_PROOF_ADD179", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "floor_source": floor_c, "ALL_PASS": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "floor_key_path": f"{REUSED}/RESULT_A157.json :: {FLOOR_KEY}",
                "term_train_log_trajectory_beside": trajectory(RUNS), "calibrated_probe_own_eval_reading_beside": "NOT COMPUTED (listed as not done)", "neg3_own_probe_reading_beside": "NOT COMPUTED (listed as not done)",
                "headway_file": ph if hw else None, "families_file": pf if fam else None})
    io.open(f"{OUT}/RESULT_A179.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    b = res["bars"]["C1P"]
    L = ["# ADD179 ACTCONS-CAL verdict (generated by assemble_a179.py)", "", "Name: **%s**" % res["names"]["C1P"], "", "Controls ALL_PASS: %s" % ok,
         "Bar 5 (NEG3_s0 below C0R0_s0 by more than the floor %s): %s" % (floor, res["bar5"]["pass"]), ""]
    L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4")] + [""]
    L += ["Bar 1 per base (s, ci, c*, ratio): %s" % json.dumps(b["bar1"]["per_base"], default=str), "",
          "Beside (decide nothing): uncalibrated ADD155 band label on s_X: %s; A4 L1 label: %s." % (b.get("A4_uncalibrated_ADD155_label_beside"), b.get("A4_L1_label_beside")), "",
          "Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families two-level / paired episode-cluster bootstrap B 2,000 (read_acfam_a179.py)."]
    io.open(f"{OUT}/VERDICT_A179.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A179.json", res["names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
