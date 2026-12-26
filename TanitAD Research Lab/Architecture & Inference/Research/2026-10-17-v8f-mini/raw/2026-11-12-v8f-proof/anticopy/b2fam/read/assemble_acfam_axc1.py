"""assemble_acfam_axc1.py -- joins bars 1,2,4 (READ_A3A4_<ARM>.json from assemble_reads_axc1.py), bar 3 (read_acfam_axc1.py output) and the headway cells (headway_read_r2.py) for ADD177.
Derived from assemble_acfam_axrk4.py (unedited). Reports the four bars for ARM vs CTL (bar 3) and RKHI (bar 4 reference) and the contrasts ARM vs each DOSE_REF (comma list) beside. Bar 3 of ADD177 section 5 reads
"no family or headway cell of ARM - CTL separated worse": `bars[3]` therefore counts the headway cells U, C, F of ARM-CTL (lower bound > 0) with the family cells; the family-only form is kept as `bar3_families_only`.
It writes NO card name: the failing bars are listed, and the coordinator maps them to ADD177 section 5/7. Tier: T1-kin/hb0.2 for families; T0 for A3/A4 (diagnostics, never driving performance).
  python assemble_acfam_axc1.py --arm AXC1 --dose-ref AXRK4,AXRK [--read-dir C:/Users/Admin/v8proof_reads] [--a3 PATH] [--fam PATH] [--hw PATH] [--hwf PATH] [--out DIR]"""
import argparse, io, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="AXC1"); ap.add_argument("--dose-ref", default="AXRK4,AXRK"); ap.add_argument("--ref", default="RKHI"); ap.add_argument("--card", default="ADD177")
ap.add_argument("--read-dir", default="C:/Users/Admin/v8proof_reads")
ap.add_argument("--a3"); ap.add_argument("--fam"); ap.add_argument("--hw"); ap.add_argument("--hwf")
ap.add_argument("--out", default="F:/TanitAD-scratch/v8proof/anticopy/b2fam/read")
a = ap.parse_args()
ARM, DOSES, REF, R = a.arm, [x for x in a.dose_ref.split(",") if x], a.ref, a.read_dir
J = lambda p: json.load(io.open(p, encoding="utf-8"))
P_A3 = a.a3 or "%s/READ_A3A4_%s.json" % (R, ARM)
P_FAM = a.fam or "%s/fam/read/acfam_%s/READ_ACFAM.json" % (R, ARM.lower())
P_HW = a.hw or "%s/fam/read/hw_%s/RESULT_HEADWAY.json" % (R, ARM.lower())
P_HWF = a.hwf or "%s/fam/read/hw_floor2/RESULT_HEADWAY.json" % R
a3, fam, hw, hwf = J(P_A3), J(P_FAM), J(P_HW), J(P_HWF)
ctl_ok = bool(a3["controls"].get("ALL_PASS")) and bool(fam["q3_engine"]["controls"].get("ALL_PASS")) and bool(fam["strategic_engine"]["ALL_PASS"]) and bool(hw["controls"]["ALL_PASS"]) and bool(hwf["controls"]["ALL_PASS"])
def hwcells(tag, src=hw):
    c = src["pairs"][tag]["cells"]
    return {k: {"D": c[k]["D"], "interval": [c[k]["A_lo"], c[k]["A_hi"]], "module_verdict": c[k]["verdict"], "separated_worse_by_interval": bool(c[k]["A_lo"] > 0)} for k in "UCF"}
pairs = {"%s-CTL" % ARM: "AC_%s_minus_AC_CTL" % ARM, "%s-%s" % (ARM, REF): "AC_%s_minus_AC_%s" % (ARM, REF)}
for D in DOSES: pairs["%s-%s (beside)" % (ARM, D)] = "AC_%s_minus_AC_%s" % (ARM, D)
H = {k: hwcells(v) for k, v in pairs.items()}
H["floor CTLb-CTL"] = hwcells("AC_CTLb_minus_AC_CTL", hwf)
card = fam["bar3"][a.card]["pairs"]
worse = {nm: card[nm]["separated_worse_cells"] for nm in card}
bar3_status = {nm: card[nm]["bar3"] for nm in card}
hw_worse = {k: [c for c, v in H[k].items() if v["separated_worse_by_interval"]] for k in H}
A = a3["ADD174"]["%s_vs_%s_bar4" % (ARM, REF)]
b3_fam = (not worse["%s-CTL" % ARM]) if bar3_status["%s-CTL" % ARM] != "INCOMPLETE" else None
hw_named = hw_worse["%s-CTL" % ARM]
b3 = False if (worse["%s-CTL" % ARM] or hw_named) else b3_fam          # a separated-worse family OR headway cell is a definite FAIL; PASS needs the families complete
bars = {1: A.get("bar1_pass"), 2: A.get("bar2_pass"), 3: b3, 4: A.get("bar4_pass")}
failing = [i for i in (1, 2, 3, 4) if bars[i] is False]
unknown = [i for i in (1, 2, 3, 4) if bars[i] is None]
cells_dose = {D: (fam["pairs"]["%s-%s" % (ARM, D)]["cells"] if "%s-%s" % (ARM, D) in fam["pairs"] else {}) for D in DOSES}
res = {"tier": "families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0", "evidence": "MEASURED (ours)", "arm": ARM, "reference_arm": REF, "dose_ref": DOSES, "card": a.card,
       "artifacts": {"bars_1_2_4": P_A3, "families": P_FAM, "headway": P_HW, "headway_floor": P_HWF},
       "controls_all_pass": ctl_ok, "bars": bars, "bar3_families_only": b3_fam, "bar3_headway_cells_worse_named_pair": hw_named, "bars_failing": failing, "bars_unknown": unknown, "bar3_status_by_pair": bar3_status,
       "name_written": None, "note": "no card name is written here; ADD177 sections 5 and 7 map the failing bars to a name (first failing in the card order: INVALID if controls_all_pass is false, then bar 3, bar 2, bars 1 or 4)",
       "separated_worse_family_cells_q3_strategic": worse, "separated_worse_headway_cells_by_interval": hw_worse, "headway": H,
       "cells": {nm: fam["pairs"][nm]["cells"] for nm in fam["pairs"]}, "floor_cells": fam["floor"]["cells"],
       "bars_1_2_4_detail": A, "dose_contrast_A3A4_beside": a3.get("dose_contrast_beside"), "dose_contrast2_A3A4_beside": a3.get("dose_contrast2_beside"), "dose_cells_beside": cells_dose}
os.makedirs(a.out, exist_ok=True)
json.dump(res, io.open(a.out + "/RESULT_ACFAM_%s.json" % ARM, "w", encoding="utf-8", newline="\n"), indent=1)
L = ["# VERDICT_ACFAM_%s -- ADD177, bars 1-4 (no card name written here)" % ARM, "", "TIER: families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0. Evidence: MEASURED (ours). Artifacts: RESULT_ACFAM_%s.json." % ARM, "",
     "Controls (A3/A4, q3, strategic s1-s9, headway h1-h6 incl. floor): ALL PASS = %s." % ctl_ok, "",
     "Bars 1/2/3/4 pass (%s vs %s; bar 3 vs CTL) = %s ; failing %s ; unknown %s" % (ARM, REF, [bars[i] for i in (1, 2, 3, 4)], failing, unknown), "", "## Bar 3 (no family or headway cell separated worse than CTL; pooled paired interval, B 2,000, bases 0+1)", ""]
for nm, w in worse.items(): L.append("* %s [%s]: separated-worse cells: %s" % (nm, bar3_status[nm], ", ".join(w) or "none"))
L += ["", "Headway cells (U unsafe, C contact, F falls-behind rate; higher is worse), lower bound > 0 means separated worse:"]
for k, w in hw_worse.items(): L.append("* %s: %s" % (k, ", ".join(w) or "none"))
L += ["", "## Contrasts beside (%s minus %s), deciding nothing: see dose_cells_beside, dose_contrast_A3A4_beside and dose_contrast2_A3A4_beside in the JSON" % (ARM, ", ".join(DOSES)), ""]
io.open(a.out + "/VERDICT_ACFAM_%s.md" % ARM, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print(json.dumps({"bars": bars, "failing": failing, "controls": ctl_ok}), worse, hw_worse)
