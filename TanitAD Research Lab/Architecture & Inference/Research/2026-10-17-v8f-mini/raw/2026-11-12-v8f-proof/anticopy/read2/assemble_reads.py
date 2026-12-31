#!/usr/bin/env python3
"""assemble_reads.py -- A3/A4 part of ADD156 and ADD174 (T0) from the driver's results. Rules copied from wua/wua_card.py (labels over the two bases) and the cards' bars.
Writes OUT/READ_A3A4.json and READ_A3A4.md. The four-family bars (3) need the box-2 T1-kin reads and are reported PENDING here; no final card name is written by this script.
Never edits a card. Tolerances: reproduction controls (r3) rel 1e-9; kB1 and r1 exact."""
import json, os, glob
import numpy as np
OUT = "C:/Users/Admin/v8proof_reads"; RUNS = "C:/Users/Admin/v8proof_runs"; W = "F:/TanitAD-scratch/v8proof"
ORDER = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"]
P = lambda l: 9000 + ORDER.index(l)
RH_SHA = {0: "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", 1: "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"}
J = lambda p: json.load(open(p))
def res(label, b):
    sub = "imag" if b == "plain" else f"imag_{b}/imag"
    p = f"{OUT}/anticopy/{label}/{sub}/RESULT_IMAG_s{P(label)}.json"
    return J(p) if os.path.exists(p) else None
STRIP = ("seconds", "written_utc", "seed", "ckpt_sha256", "ext_sha256", "card")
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
def arm_labels(arm, b):
    runs = [f"{arm}_s{s}" for s in (0, 1) if arm != "CTLb" or s == 0]
    R = [res(r, b) for r in runs]
    if any(r is None for r in R): return None
    o = {"runs": runs, "A3": {}, "A4": {}}
    for k in R[0]["A3"]: o["A3"][k] = {"label": a3_label([r["A3"].get(k) for r in R]), "per_base": [r["A3"].get(k) for r in R]}
    for k in R[0]["A4"]: o["A4"][k] = {"label": a4_label([r["A4"].get(k) for r in R]), "per_base": [r["A4"].get(k) for r in R]}
    o["c9"] = [r["controls"]["c9_zero_offset_maxabs"] for r in R]
    return o
def cell(label, b, fam, k):
    r = res(label, b); return None if r is None else r[fam].get(k)

out = {"tier": "T0 (world-model diagnostics on logged frames, never driving performance)", "controls": {}, "ADD156": {}, "ADD174": {}, "pending": ["four families (T1-kin/hb0.2, box 2): bar 3 of both cards"]}
C = out["controls"]
# controls
kb1 = None
if res("CTL_s0", "plain") and res("CTL_s0", "zeroinf"): kb1 = strip(res("CTL_s0", "plain")) == strip(res("CTL_s0", "zeroinf"))
C["kB1_zeroinf_equals_unbinned_bit_for_bit_CTL_s0"] = kb1
for b in ("near",):
    p = f"{OUT}/near_labels/{b}/WUA_LABELS.npz.json"; C["kB2_near_lead_gap_count"] = J(p) if os.path.exists(p) else None
r1 = {}
for b in ("plain", "near"):
    r = res("r1", b)
    if r: cells = {k: v for k, v in r["A3"].items() if "mse_copy" in v}; d = {k: v["mse_imag"] - v["mse_copy"] for k, v in cells.items()}; r1[b] = {"n_cells": len(cells), "max_abs": max(abs(x) for x in d.values()) if d else None, "pass": bool(cells) and all(x == 0.0 for x in d.values())}
C["r1_copylast"] = r1
C["r2_c9_zero_offset_all_zero"] = {l: [v for v in (res(l, "plain") or {}).get("controls", {}).get("c9_zero_offset_maxabs", {}).values()] for l in ORDER if res(l, "plain")}
r3 = res("r3", "plain"); a155 = J(f"{W}/wua/results/RESULT_IMAG_s0.json") if r3 else None
C["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": maxrel(strip(r3), strip(a155)) if r3 else None, "tolerance": 1e-9, "pass": (maxrel(strip(r3), strip(a155)) <= 1e-9) if r3 else None, "note": "float noise ~1e-13 expected (MEASURED on a pre-run copy of the ADD155 extraction); not bit-identical"}
init = {}
for r in ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"]:
    sp = f"{RUNS}/{r}/selfcheck.json"
    if os.path.exists(sp):
        i = J(sp)["levers"]["init_ckpt"]; s = int(r[-1]); init[r] = {"sha_equals_RH": i["sha256"] == RH_SHA[s], "n_mismatch_after_load": i["n_mismatch_after_load"], "applied": i["applied"], "pass": i["sha256"] == RH_SHA[s] and i["n_mismatch_after_load"] == 0 and i["applied"] is True}
C["r3_init_readback_step0_equals_RH"] = init
C["i1_local_aux"] = {r: (J(f"{OUT}/{r}/I1_LOCAL.json")["PASS"] if os.path.exists(f"{OUT}/{r}/I1_LOCAL.json") else None) for r in ("AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1")}
C["cfg_export_flag_off"] = {r: (J(f"{OUT}/exports/{r}/CFG_EXPORT.json")["PASS"] if os.path.exists(f"{OUT}/exports/{r}/CFG_EXPORT.json") else None) for r in ("CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1")}
controls_ok = (kb1 is True and r1.get("plain", {}).get("pass") and r1.get("near", {}).get("pass") and C["r3_RH_s0_reread_vs_ADD155"]["pass"] and all(v["pass"] for v in init.values()) and all(x is True for x in C["i1_local_aux"].values()))
C["ALL_PASS"] = bool(controls_ok)

L1, L2 = "L1|k10|lon|lead_gap", "L2|k5|lon|lead_gap"
def slope(label, b, k=L1):
    c = cell(label, b, "A4", k); return None if c is None else c["slope"]
def skill(label, b, k="L1|k10|lead_gap"):
    c = cell(label, b, "A3", k); return None if c is None else c["skill"]
def bars(arm, base_arm, b, add):
    X = arm_labels(arm, b); T = {"arm": arm, "bin": b}
    if X is None: return {"arm": arm, "status": "RESULTS-MISSING"}
    T["bar1_A4_kinematic"] = {k: X["A4"][k]["label"] for k in (L1, L2)}; T["bar1_pass"] = all(v == "KINEMATIC" for v in T["bar1_A4_kinematic"].values())
    gap_sp = {k: v["label"] for k, v in X["A3"].items() if k.endswith("|lead_gap") or (add == "156" and k.endswith("|speed"))}
    T["A3_lead_gap" + ("_speed" if add == "156" else "") + "_labels"] = gap_sp
    worse = [k for k, v in gap_sp.items() if v == "WORSE-THAN-COPY"]
    T["bar2_no_worse_than_copy"] = not worse; T["bar2_worse_cells"] = worse
    if add == "174":
        im = [X["A3"][k]["label"] for k in ("L1|k10|lead_gap", "L2|k5|lead_gap")]
        lc = [X["A3"][k]["label"] for k in ("L1|k10|lead_closing", "L2|k5|lead_closing")]
        T["bar2_at_least_one_IMAGINES_L1k10_L2k5"] = "IMAGINES" in im; T["bar2_lead_closing_not_UNREADABLE_at_L1k10_or_L2k5"] = any(x != "UNREADABLE" for x in lc); T["lead_closing_labels"] = lc
        T["bar2_pass"] = T["bar2_no_worse_than_copy"] and "IMAGINES" in im and any(x != "UNREADABLE" for x in lc)
    else: T["bar2_pass"] = T["bar2_no_worse_than_copy"]
    # bar 4 at RH_s0
    fl = abs(slope("CTLb_s0", b) - slope("CTL_s0", b)) if (slope("CTLb_s0", b) is not None and slope("CTL_s0", b) is not None) else None
    d4 = (slope(f"{arm}_s0", b) - slope(f"{base_arm}_s0", b)) if slope(f"{arm}_s0", b) is not None else None
    T["bar4_A4_L1_slope"] = {"diff_arm_minus_ref_s0": d4, "floor_abs_CTLb_minus_CTL": fl, "pass": (d4 is not None and fl is not None and d4 > fl)}
    if add == "174":
        s1 = (skill(f"{arm}_s0", b) - skill(f"{base_arm}_s0", b)); fs = abs(skill("CTLb_s0", b) - skill("CTL_s0", b))
        T["bar4_A3_L1k10_lead_gap_skill"] = {"diff": s1, "floor": fs, "pass": s1 > fs}
        T["bar4_pass"] = T["bar4_A4_L1_slope"]["pass"] and T["bar4_A3_L1k10_lead_gap_skill"]["pass"]
    else: T["bar4_pass"] = T["bar4_A4_L1_slope"]["pass"]
    T["bar3_families"] = "PENDING (box 2)"
    T["A3A4_status"] = "bars 1,2,4 all pass" if (T["bar1_pass"] and T["bar2_pass"] and T["bar4_pass"]) else "first failing among A3A4 bars: " + ("2 (COPY/NOTLEARNED)" if not T["bar2_pass"] else "1 or 4 (A4)")
    T["reference_arm"] = base_arm
    return T
for X in ("RKHI", "RKLO"): out["ADD156"][X] = bars(X, "CTL", "plain", "156")
out["ADD174"]["AXRK_vs_RKHI_bar4"] = bars("AXRK", "RKHI", "near", "174")
out["ADD174"]["AX1_vs_CTL_bar4"] = bars("AX1", "CTL", "near", "174")
out["ADD174"]["unbinned_beside"] = {X: bars(X, "RKHI" if X == "AXRK" else "CTL", "plain", "156") for X in ("AXRK", "AX1")}
out["noise_floor_CTLb_minus_CTL_s0"] = {"A4_L1_slope_plain": (slope("CTLb_s0", "plain") - slope("CTL_s0", "plain")) if slope("CTLb_s0", "plain") is not None else None, "A4_L1_slope_near": (slope("CTLb_s0", "near") - slope("CTL_s0", "near")) if slope("CTLb_s0", "near") is not None else None}
# beside: head's own read is not part of this script (pod export); per-cell deltas for every lever arm vs reference, s0 and s1
def deltas(arm, ref, b):
    d = {}
    for s in (0, 1):
        A, B = res(f"{arm}_s{s}", b), res(f"{ref}_s{s}", b)
        if A and B:
            d[f"s{s}"] = {"A3_skill": {k: A["A3"][k]["skill"] - B["A3"][k]["skill"] for k in A["A3"] if "skill" in A["A3"][k] and k in B["A3"] and "skill" in B["A3"][k]},
                          "A4_slope": {k: A["A4"][k]["slope"] - B["A4"][k]["slope"] for k in A["A4"] if "slope" in A["A4"][k] and k in B["A4"] and "slope" in B["A4"][k]}}
    return d
out["per_cell_deltas_beside"] = {"RKHI-CTL plain": deltas("RKHI", "CTL", "plain"), "RKLO-CTL plain": deltas("RKLO", "CTL", "plain"), "AXRK-RKHI near": deltas("AXRK", "RKHI", "near"), "AX1-CTL near": deltas("AX1", "CTL", "near")}
json.dump(out, open(f"{OUT}/READ_A3A4.json", "w"), indent=1)
md = ["# A3/A4 reads, ADD156 + ADD174 (T0; generated by assemble_reads.py)", "", f"Controls ALL_PASS: {C['ALL_PASS']}  (kB1 {kb1}; r1 {r1}; r3 {C['r3_RH_s0_reread_vs_ADD155']['pass']})", ""]
for card in ("ADD156", "ADD174"):
    for k, T in out[card].items():
        if k == "unbinned_beside": continue
        md.append(f"## {card} {k}: " + T.get("A3A4_status", T.get("status", "")))
        for kk in ("bar1_pass", "bar2_pass", "bar4_pass", "bar3_families"): md.append(f"- {kk}: {T.get(kk)}")
        md.append("")
md.append("Four families (bar 3): PENDING until the box-2 T1-kin reads; no card name is final before then.")
open(f"{OUT}/READ_A3A4.md", "w").write("\n".join(md) + "\n"); print("WROTE", f"{OUT}/READ_A3A4.json", "controls ALL_PASS", C["ALL_PASS"])
