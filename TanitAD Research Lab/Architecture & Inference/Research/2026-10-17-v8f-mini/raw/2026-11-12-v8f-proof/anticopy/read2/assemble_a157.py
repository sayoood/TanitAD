#!/usr/bin/env python3
r"""assemble_a157.py -- ADD157 (ACTCONS-RH) assembler, card PREREG_V8F_PROOF_ADD157.md section 6 (+ AM1, N1), written before any read exists; NOT run on real data by its author.
Inputs (all under READ_DIR = $A157_READ_DIR or C:/Users/Admin/v8proof_reads_a157):
  anticopy/A157_<RUN>/imag/RESULT_IMAG_s<P>.json   A2/A3/A4 of ADD155 on each arm (T0), pseudo seeds 9019..9028   (ac_reads_driver_a157.py)
  anticopy_r1/A157_<RUN>/R1_RESULT.json            control r1 (copy-last) on each arm
  anticopy/r3/imag/RESULT_IMAG_s9008.json          control r3: RH_s0 re-read, compared with ADD155's RESULT_IMAG_s0.json (rel 1e-9; float noise ~1e-13, not bit-identical)
  fam/read/acfam_a157/READ_ACFAM.json              the four families (read_acfam_a157.py: bar 3 per pair, floor, NEG pair)   [PENDING while absent]
  fam/read/hw_a157/RESULT_HEADWAY.json             headway / time-gap (beside, decides nothing)                              [optional]
  C:/Users/Admin/v8proof_runs/A157_<RUN>/{selfcheck.json,train_log.jsonl,RUN_RECORD.json}   run controls (card section 7 "Run")
Bars (card section 6; X in {C1R1, C1R0}; C0 = C0R1 resp. C0R0, both bases):
  1 response   A4 level-2 k=5 lead-gap slope KINEMATIC (ADD155 section 4 rule over the two bases: mean in [0.5, 1.5], lower bound > 0 at each base)
  2 level kept no L2 lead_gap / speed A3 cell reads WORSE-THAN-COPY, AND X's A3 L2|k5 lead_gap skill is not separated worse than C0's (per base: X's copy-minus-imag interval lies entirely below C0's -- the A3 output holds per-cell intervals, no paired difference; instrument decision)
  3 cost       no cell of the four families separated worse than its C0 arm (read_acfam_a157.py: pooled paired interval entirely on the worse side)
  4 floor      A4 L2 slope difference X - C0 at RH_s0 exceeds |C0R0b - C0R0| at RH_s0
  5 regression NEG's A4 L2 slope at RH_s0 lies BELOW C0R1's at RH_s0 by more than |C0R0b - C0R0|
Names, first failing in card order: INVALID (the card's name for the invalid read; bar 5 or any control of section 7 fails), FAIL-COST (3), FAIL-LEVEL (2), FAIL-RESPONSE (1 or 4); PASS for C1R1, PASS-NOREACH for C1R0; suffix -L1 when the A4 level-1 k=10 slope is also KINEMATIC at both bases
(applied to every name except INVALID). An input that is absent makes that check PENDING: a name is written only when no earlier check is pending, never from a partial read. Prefix ACTCONS-RH-.
Writes READ_DIR/RESULT_A157.json and VERDICT_A157.md. Interaction beside: point estimates only (the frozen readers keep per-cell intervals, no raw rows; the interval is NOT computed -- stated, not dropped)."""
import io, json, math, os, sys
import numpy as np

OUT = os.environ.get("A157_READ_DIR", "C:/Users/Admin/v8proof_reads_a157")
RUNS = os.environ.get("A157_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = "F:/TanitAD-scratch/v8proof/wua/results/RESULT_IMAG_s0.json"
RUNLIST = ["C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0"]
PSEUDO = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1"] + ["A157_" + r for r in RUNLIST]
SEED = lambda label: 9000 + PSEUDO.index(label)
RH_SHA = {0: "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", 1: "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"}
PROBE_SHA = {("C1", 0): "22defd35f030222b4fc52237ade36cda5d87ac3e70828f6633e81a239cedbfab", ("C1", 1): "8e24cf55a775aaec4f8b11d9b1c47822f4a29a8128fe8f7c0470eb1815ee53cf",
             ("NEG", 0): "6b3e63ae3717be4e015f9df2682c87a96a2bc35fd37c26ee27a5a5a7fd1aa8ac"}
K_A4_L2, K_A4_L1, K_A3_L2GAP = "L2|k5|lon|lead_gap", "L1|k10|lon|lead_gap", "L2|k5|lead_gap"
ARMS = {"C1R1": "C0R1", "C1R0": "C0R0"}              # X -> its C0 arm of the same R
NAME = {"C1R1": "ACTCONS-RH-PASS", "C1R0": "ACTCONS-RH-PASS-NOREACH"}
PFX = "ACTCONS-RH-"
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
    """the L2 lead_gap / speed A3 cells of one arm's two bases that read WORSE-THAN-COPY"""
    keys = [k for k in R[0]["A3"] if k.startswith("L2|") and (k.endswith("|lead_gap") or k.endswith("|speed"))]
    return sorted(k for k in keys if a3_label([r["A3"].get(k) for r in R]) == "WORSE-THAN-COPY"), keys


def and3(*xs):
    """three-valued AND: False beats None beats True"""
    if any(x is False for x in xs): return False
    if any(x is None for x in xs): return None
    return True


def decide(imag, fam, controls_ok, hw=None):
    """imag: {run: RESULT_IMAG dict or None}; fam: READ_ACFAM-like dict or None; controls_ok: True / False / None. Pure; the tests drive it with planted inputs."""
    g = lambda r: imag.get(r)
    slope = lambda r, k=K_A4_L2: (None if g(r) is None else g(r)["A4"][k]["slope"])
    out = {"bars": {}, "names": {}, "floor": {}}
    fl = None if slope("C0R0b_s0") is None or slope("C0R0_s0") is None else abs(slope("C0R0b_s0") - slope("C0R0_s0"))
    out["floor"] = {"A4_L2_slope_abs_C0R0b_minus_C0R0_s0": fl, "A4_L1_slope_abs_C0R0b_minus_C0R0_s0": (None if g("C0R0b_s0") is None or g("C0R0_s0") is None else abs(slope("C0R0b_s0", K_A4_L1) - slope("C0R0_s0", K_A4_L1)))}
    b5 = None if fl is None or slope("NEG_s0") is None or slope("C0R1_s0") is None else bool(slope("C0R1_s0") - slope("NEG_s0") > fl)
    out["bar5"] = {"C0R1_s0_slope": slope("C0R1_s0"), "NEG_s0_slope": slope("NEG_s0"), "drop_C0R1_minus_NEG": (None if b5 is None else slope("C0R1_s0") - slope("NEG_s0")), "floor": fl, "pass": b5}
    for X, C0 in ARMS.items():
        runs = [f"{X}_s0", f"{X}_s1"]; refs = [f"{C0}_s0", f"{C0}_s1"]
        have = all(g(r) is not None for r in runs + refs)
        b = {"complete_inputs": have}
        if have:
            R = [g(r) for r in runs]; Rc = [g(r) for r in refs]
            lab = a4_label([r["A4"][K_A4_L2] for r in R]); b["bar1"] = {"label": lab, "slopes": [r["A4"][K_A4_L2]["slope"] for r in R], "pass": lab == "KINEMATIC"}
            worse, keys = worse_than_copy_cells(R)
            sw = []
            for i in (0, 1):
                x, c = R[i]["A3"][K_A3_L2GAP], Rc[i]["A3"][K_A3_L2GAP]
                sw.append(bool(x["ci"][1] < c["ci"][0]))
            b["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_L2k5_lead_gap_skill": [r["A3"][K_A3_L2GAP]["skill"] for r in R], "C0_skill": [r["A3"][K_A3_L2GAP]["skill"] for r in Rc],
                         "separated_worse_than_C0_per_base": sw, "pass": (not worse) and not any(sw)}
            d4 = slope(runs[0]) - slope(refs[0])
            b["bar4"] = {"diff_X_minus_C0_s0": d4, "floor": fl, "pass": (None if fl is None else bool(d4 > fl))}
            b["suffix_L1"] = a4_label([r["A4"][K_A4_L1] for r in R]) == "KINEMATIC"
            b["A4_L1_label"] = a4_label([r["A4"][K_A4_L1] for r in R])
        pr = (((fam or {}).get("bar3") or {}).get("ADD157") or {}).get("pairs", {}).get(f"{X}-{C0}")
        st = None if pr is None else pr["bar3"]
        b["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": (False if st == "FAIL" else (True if st == "PASS" else None))}
        out["bars"][X] = b
        # name, first failing in the card's order
        chk = [("INVALID", and3(controls_ok, b5)), ("FAIL-COST", b["bar3"]["pass"]), ("FAIL-LEVEL", (b.get("bar2") or {}).get("pass")),
               ("FAIL-RESPONSE", and3((b.get("bar1") or {}).get("pass"), (b.get("bar4") or {}).get("pass")))]
        name = None; pending = []
        for nm, v in chk:
            if v is False: name = PFX + nm; break
            if v is None: pending.append(nm)
        if name is None and not pending: name = NAME[X]
        if name is not None and not name.endswith("INVALID") and have and b.get("suffix_L1"): name += "-L1"
        if name is None: name = "PENDING (undecided checks: %s)" % ", ".join(pending)
        elif pending and not name.startswith(PFX + "INVALID"): name += "  [a later check is still pending: %s; the name above is the first FAILING one]" % ", ".join(pending)
        out["names"][X] = name
    # interaction, beside, point estimates only
    def diffs(k, fam_key):
        try:
            v = []
            for s in (0, 1):
                f = lambda r: g(f"{r}_s{s}")["A4" if fam_key == "A4" else "A3"][k]["slope" if fam_key == "A4" else "skill"]
                v.append((f("C1R1") - f("C0R1")) - (f("C1R0") - f("C0R0")))
            return {"per_base": v, "pooled_mean": float(np.mean(v)), "interval": "NOT COMPUTED: the frozen readers keep per-cell intervals only (no raw rows); the card asks for one -- listed as not done"}
        except (TypeError, KeyError):
            return None
    out["interaction_beside"] = {"A4_L2_slope": diffs(K_A4_L2, "A4"), "A3_L2k5_lead_gap_skill": diffs(K_A3_L2GAP, "A3")}
    out["headway_beside"] = ("read" if hw else "not read")
    return out


# ---------------------------------------------------------------- controls (card section 7 "Run" and "Reader")
def run_controls(runs_dir=None):
    runs_dir = runs_dir or RUNS
    C = {}
    for r in RUNLIST:
        c1 = r.startswith("C1") or r.startswith("NEG"); base = int(r[-1]); d = f"{runs_dir}/A157_{r}"
        e = {"present": os.path.exists(f"{d}/selfcheck.json")}
        if e["present"]:
            sc = J(f"{d}/selfcheck.json"); lv = sc["levers"]; ini = lv["init_ckpt"]
            e["init_step0_equals_RH"] = bool(ini["sha256"] == RH_SHA[base] and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
            e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
            rows = [json.loads(l) for l in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if l.strip()]
            has = [("act_cons" in x, "act_cons_n" in x) for x in rows]
            if c1:
                want = PROBE_SHA[("NEG", 0)] if r.startswith("NEG") else PROBE_SHA[("C1", base)]
                e["w_act_cons_declared"] = lv.get("w_act_cons") == 0.0001
                e["probe_sha_declared"] = lv.get("act_cons_probe_sha256") == want
                e["logs_act_cons_finite"] = bool(rows) and all(a and b for a, b in has) and all(math.isfinite(float(x["act_cons"])) and math.isfinite(float(x["act_cons_n"])) for x in rows)
                ap = sc.get("act_cons_probe", {})
                e["selfcheck_n_valid_positive_and_grad_nonzero"] = bool(ap.get("n_valid", 0) > 0 and ap.get("grad_norm_predictor_L2", 0) > 0 and ap.get("pass") is True)
            else:
                e["no_act_cons_keys"] = (not any(a or b for a, b in has)) and "act_cons_probe" not in sc and "act_cons" not in sc and "w_act_cons" not in lv
            e["PASS"] = all(v is True for k, v in e.items() if k not in ("present", "PASS"))
        C[r] = e
    return C


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}
    r1 = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A157_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_arm"] = r1
    c9 = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A157_{r}/imag/RESULT_IMAG_s{SEED('A157_' + r)}.json"
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r2_c9_zero_offset_all_zero_per_arm"] = c9
    p3 = f"{out_dir}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = maxrel(strip(J(p3)), strip(J(ADD155))); R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result or ADD155 reference absent"}
    return R


def controls_ok_of(run_c, rd_c):
    vals = [e["PASS"] if e["present"] else None for e in run_c.values()]
    vals += list(rd_c["r1_copylast_exact_zero_per_arm"].values()) + list(rd_c["r2_c9_zero_offset_all_zero_per_arm"].values()) + [rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"]]
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def trajectory(runs_dir=None):
    runs_dir = runs_dir or RUNS
    T = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A157_{r}/train_log.jsonl"
        if os.path.exists(p):
            rows = [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")], "act_cons_n_first_last": [rows[0].get("act_cons_n"), rows[-1].get("act_cons_n")]}
    return T


def main(argv=None):
    imag = {}
    for r in RUNLIST:
        p = f"{OUT}/anticopy/A157_{r}/imag/RESULT_IMAG_s{SEED('A157_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    pf = f"{OUT}/fam/read/acfam_a157/READ_ACFAM.json"; fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_a157/RESULT_HEADWAY.json"; hw = J(ph) if os.path.exists(ph) else None
    run_c, rd_c = run_controls(), reader_controls()
    ok = controls_ok_of(run_c, rd_c)
    res = decide(imag, fam, ok, hw)
    res.update({"card": "PREREG_V8F_PROOF_ADD157 (+AM1, N1)", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2", "controls": {"run": run_c, "reader": rd_c, "ALL_PASS": ok},
                "term_train_log_trajectory_beside": trajectory(), "frozen_probe_own_eval_reading": "NOT COMPUTED (listed as not done)", "headway_file": ph if hw else None,
                "families_file": pf if fam else None})
    io.open(f"{OUT}/RESULT_A157.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD157 ACTCONS-RH verdict (generated by assemble_a157.py)", "", "Controls ALL_PASS: %s" % ok, "Bar 5 (NEG below C0R1 by more than the floor): %s" % res["bar5"]["pass"], ""]
    for X in ARMS:
        b = res["bars"][X]
        L += ["## %s vs %s: %s" % (X, ARMS[X], res["names"][X])] + ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4")] + [""]
    L += ["Interaction (beside, point estimates): %s" % json.dumps(res["interaction_beside"], default=str), "", "Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155; families two-level / episode-cluster bootstrap B 2,000 (read_acfam_a157.py)."]
    io.open(f"{OUT}/VERDICT_A157.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A157.json", res["names"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
