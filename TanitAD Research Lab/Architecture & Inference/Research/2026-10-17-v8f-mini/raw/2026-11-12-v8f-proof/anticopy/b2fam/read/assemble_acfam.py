"""assemble_acfam.py -- joins bars 1,2,4 (READ_A3A4.json), bar 3 (read2/read_acfam.py output) and the headway cells into RESULT_ACFAM.json + VERDICT_ACFAM.md.
Applies the cards' bars and naming order as written; moves nothing. Tier: T1-kin/hb0.2 for families; T0 for A3/A4 (diagnostics, never driving performance)."""
import io, json, sys
R = "C:/Users/Admin/v8proof_reads"
O = "F:/TanitAD-scratch/v8proof/anticopy/b2fam/read"
a3 = json.load(io.open(R + "/READ_A3A4.json", encoding="utf-8"))
fam = json.load(io.open(R + "/fam/read/acfam/READ_ACFAM.json", encoding="utf-8"))
hw = json.load(io.open(R + "/fam/read/hw/RESULT_HEADWAY.json", encoding="utf-8"))
hwf = json.load(io.open(R + "/fam/read/hw_floor2/RESULT_HEADWAY.json", encoding="utf-8"))
ctl_ok = bool(a3["controls"].get("ALL_PASS")) and bool(fam["q3_engine"]["controls"].get("ALL_PASS")) and bool(fam["strategic_engine"]["ALL_PASS"]) and bool(hw["controls"]["ALL_PASS"])
def hwcells(tag, src=hw):
    c = src["pairs"][tag]["cells"]
    return {k: {"D": c[k]["D"], "interval": [c[k]["A_lo"], c[k]["A_hi"]], "module_verdict": c[k]["verdict"], "separated_worse_by_interval": bool(c[k]["A_lo"] > 0)} for k in "UCF"}
pairs = {"RKHI-CTL": "AC_RKHI_minus_AC_CTL", "RKLO-CTL": "AC_RKLO_minus_AC_CTL", "AXRK-CTL": "AC_AXRK_minus_AC_CTL", "AX1-CTL": "AC_AX1_minus_AC_CTL", "AXRK-RKHI": "AC_AXRK_minus_AC_RKHI"}
H = {k: hwcells(v) for k, v in pairs.items()}
H["floor CTLb-CTL"] = hwcells("AC_CTLb_minus_AC_CTL", hwf)
worse = {nm: fam["bar3"][c]["pairs"][nm]["separated_worse_cells"] for c in fam["bar3"] for nm in fam["bar3"][c]["pairs"]}
hw_worse = {k: [c for c, v in H[k].items() if v["separated_worse_by_interval"]] for k in H}
def name156(x):
    a = a3["ADD156"][x]
    b = {1: a["bar1_pass"], 2: a["bar2_pass"], 3: not worse[x + "-CTL"], 4: a["bar4_pass"]}
    if all(b.values()): return b, "ANTICOPY-PASS" if x == "RKHI" else "ANTICOPY-PASS-LO"
    nm = "COST" if not b[3] else ("COPY" if not b[2] else "A4")
    return b, "ANTICOPY-FAIL-" + nm + ("" if x == "RKHI" else " (own name for RKLO, beside)")
def name174(key, arm, ref):
    a = a3["ADD174"][key]
    b = {1: a["bar1_pass"], 2: a["bar2_pass"], 3: not worse[arm + "-CTL"], 4: a["bar4_pass"]}
    if not ctl_ok: return b, "AUXIMAG-INVALID"
    if all(b.values()): return b, "AUXIMAG-PASS" if arm == "AXRK" else "AUXIMAG-PASS-K1"
    nm = "COST" if not b[3] else ("NOTLEARNED" if not b[2] else "A4")
    return b, "AUXIMAG-FAIL-" + nm
res = {"tier": "families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0", "evidence": "MEASURED (ours)",
       "artifacts": {"bars_1_2_4": R + "/READ_A3A4.json", "families": R + "/fam/read/acfam/READ_ACFAM.json", "headway": R + "/fam/read/hw/RESULT_HEADWAY.json", "headway_floor": R + "/fam/read/hw_floor2/RESULT_HEADWAY.json", "q3": R + "/fam/read/q3/RESULT_Q3.json"},
       "controls_all_pass": ctl_ok, "floor_fix": "hw_floor rc 2: control h2 (planted 0.5 m/s advance must read WORSE on U) had spread_max NaN because --spread-seeds 0 gives one seed, so no spread; rerun with --spread-seeds 0,1 (spread arm AC_CTL, pairs seed 0 only) -> hw_floor2, all six controls PASS. Arguments only, engine unedited.",
       "separated_worse_family_cells_q3_strategic": worse, "separated_worse_headway_cells_by_interval": hw_worse, "headway": H, "cells": {nm: fam["pairs"][nm]["cells"] for nm in fam["pairs"]}, "floor_cells": fam["floor"]["cells"]}
cards = {}
for x in ("RKHI", "RKLO"):
    b, n = name156(x); cards["ADD156 " + x] = {"bars": b, "name": n}
for key, arm, ref in (("AXRK_vs_RKHI_bar4", "AXRK", "RKHI"), ("AX1_vs_CTL_bar4", "AX1", "CTL")):
    b, n = name174(key, arm, ref); cards["ADD174 " + arm] = {"bars": b, "name": n}
res["cards"] = cards
json.dump(res, io.open(O + "/RESULT_ACFAM.json", "w", encoding="utf-8", newline="\n"), indent=1)
L = ["# VERDICT_ACFAM -- ADD156 and ADD174, bars 1-4 and proposed names", "", "TIER: families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0. Evidence: MEASURED (ours). Artifacts: see RESULT_ACFAM.json.", "",
     "Controls (A3/A4, q3, strategic s1-s9, headway h1-h6): ALL PASS = %s." % ctl_ok, "", "## Proposed names", ""]
for k, v in cards.items():
    L.append("* **%s: %s**  bars 1/2/3/4 pass = %s" % (k, v["name"], [v["bars"][i] for i in (1, 2, 3, 4)]))
L += ["", "## Bar 3 (no cell separated worse than CTL; pooled paired interval, B 2,000, bases 0+1)", ""]
for nm, w in worse.items():
    L.append("* %s: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: %s" % (nm, ", ".join(w) or "none"))
L += ["", "Headway cells (U unsafe rate, C contact rate, F falls-behind rate; higher is worse), lower bound > 0 means separated worse:"]
for k, w in hw_worse.items():
    L.append("* %s: %s" % (k, ", ".join(w) or "none"))
L += ["", "Observation, beside only (the card's bar 3 reads against CTL): AXRK-RKHI headway cell C D %+.4f, interval [%+.4f, %+.4f] has its lower bound above 0; the engine reads it INSIDE-SPREAD; AXRK-CTL on the same cell is [%+.4f, %+.4f]." % (
      H["AXRK-RKHI"]["C"]["D"], *H["AXRK-RKHI"]["C"]["interval"], *H["AXRK-CTL"]["C"]["interval"]),
      "RKLO-CTL LATERAL yaw_rate_mae_degps reads BETTER (D -0.0885, [-0.1880, -0.0166]); no other cell is separated either way. Floor CTLb-CTL (seed 0) sits beside every cell in RESULT_ACFAM.json.", "",
      "## Bars 1, 2, 4 (from READ_A3A4.json, T0)", ""]
for c in ("ADD156", "ADD174"):
    for k, v in a3[c].items():
        if isinstance(v, dict) and "bar1_pass" in v:
            L.append("* %s %s (%s bin): bar1 %s, bar2 %s%s, bar4 %s" % (c, k, v["bin"], v["bar1_pass"], v["bar2_pass"], (" worse cells " + ", ".join(v["bar2_worse_cells"])) if v.get("bar2_worse_cells") else "", v["bar4_pass"]))
L += ["", "## Floor fix", "", res["floor_fix"], ""]
io.open(O + "/VERDICT_ACFAM.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print(json.dumps({k: v["name"] for k, v in cards.items()}), worse, hw_worse)
