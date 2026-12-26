"""summarise_headread_axc1d.py -- applies NOTE_ADD174_AM4_HEADREAD section 2 (the rule ADD177 Q7 keeps) to HEADREAD_<ARM>_s*.json, per cell. Names nothing. Blocks: ARM at context 1 (headread.py, the card's read), the DOSE_REF (default AXC1D) at context 1 beside,
and, beside and deciding nothing (ADD177 Q3), the same rule on context-3 imagined states (headread_ctx.py, --ctx3-root) for ARM, DOSE_REF and DOSE_REF2 (default AXRK4) where those files exist.
Rule (NOTE section 2, NOT the instrument's decision_input/imagines): per cell and base, skill = head R^2 on imagined states minus the copy baseline's R^2 = cells[cell].imag_minus_copy (ci);
  control (a) = cells[cell].enc_true_future.ci lower bound > 0 (head reads the gap on ENCODED true-future states); the instrument's own control-a pass flag is printed beside, not used.
  cell label per base: INSTRUMENT-LIMITED if control (a) is red at that base; else IMAGINES (skill lower bound > 0), COPIES (interval spans 0), WORSE-THAN-COPY (upper bound < 0).
  cell label overall (both bases): INSTRUMENT-LIMITED if (a) red at either base; IMAGINES if IMAGINES at both; COPIES if no base IMAGINES or WORSE; else SEEDS-DISAGREE. The raw skill label (as if control (a) were green) is kept beside.
  "another direction" condition (AM4 section 5 as made exact in the NOTE): head IMAGINES (skill lower bound > 0 at both bases) in at least one cell where control (a) is green at both bases, while the A3 ridge label in that cell is not IMAGINES
  (A3 label read from --a3 READ_A3A4_<ARM>.json, near bin, cell <L>|lead_gap). Printed as a boolean with its inputs; the branch is chosen by the coordinator.
  python summarise_headread_axc1d.py --arm AXC1D --dose-ref AXC1 --dose-ref2 AXRK4 [--root next_arms/headread/out] [--ctx3-root next_arms/headread/out_ctx3] [--a3 PATH] [--out DIR]"""
import argparse, io, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="AXC1D"); ap.add_argument("--dose-ref", default="AXC1"); ap.add_argument("--dose-ref2", default="AXRK4")
ap.add_argument("--ctx3-root", default="F:/TanitAD-scratch/v8proof/next_arms/headread/out_ctx3")
ap.add_argument("--root", default="F:/TanitAD-scratch/v8proof/next_arms/headread/out")
ap.add_argument("--a3", default=None); ap.add_argument("--out", default=None)
a = ap.parse_args()
J = lambda p: json.load(io.open(p, encoding="utf-8"))
def load(arm, root=None):
    r = {}
    for s in (0, 1):
        p = "%s/%s_s%d/HEADREAD_%s_s%d.json" % (root or a.root, arm, s, arm, s)
        if os.path.exists(p): r[s] = J(p)
    return r
def lab_skill(ci):
    lo, hi = ci
    return "IMAGINES" if lo > 0 else ("WORSE-THAN-COPY" if hi < 0 else "COPIES")
def summarise(arm, a3=None, root=None):
    R = load(arm, root)
    if set(R) != {0, 1}: return {"arm": arm, "status": "HEADREAD-MISSING", "bases_found": sorted(R)}
    cells = {}
    for k in R[0]["cells"]:
        per = {}
        for s in (0, 1):
            c = R[s]["cells"][k]; ca = c["enc_true_future"]["ci"]
            per["s%d" % s] = {"head_r2": c["imag"]["r2"], "head_r2_ci": c["imag"]["ci"], "copy_r2": c["copy_start"]["r2"], "imag_minus_copy": c["imag_minus_copy"]["delta_r2"], "imag_minus_copy_ci": c["imag_minus_copy"]["ci"],
                              "control_a_r2": c["enc_true_future"]["r2"], "control_a_ci": ca, "control_a_green": bool(ca[0] > 0), "instrument_control_a_pass_flag_beside": R[s]["controls"]["a"][k]["pass"],
                              "skill_label_if_a_green": lab_skill(c["imag_minus_copy"]["ci"])}
        raw = [per["s0"]["skill_label_if_a_green"], per["s1"]["skill_label_if_a_green"]]
        a_green = per["s0"]["control_a_green"] and per["s1"]["control_a_green"]
        raw_all = "IMAGINES" if raw == ["IMAGINES"] * 2 else ("COPIES" if all(x == "COPIES" for x in raw) else ("WORSE-THAN-COPY" if all(x == "WORSE-THAN-COPY" for x in raw) else "SEEDS-DISAGREE"))
        a3l = None
        if a3 is not None:
            try: a3l = a3["ADD174"]["%s_vs_RKHI_bar4" % arm]["A3_lead_gap_labels"]["%s|%s|lead_gap" % tuple(k.split("|"))]
            except KeyError: a3l = None
        cells[k] = {"per_base": per, "control_a_green_both_bases": a_green, "label": raw_all if a_green else "INSTRUMENT-LIMITED", "skill_label_if_a_green": raw_all, "a3_ridge_label_near": a3l,
                    "a3_ridge_skill_beside": [R[s]["beside_a3_ridge"][k]["a3_skill"] for s in (0, 1)]}
    cond = [k for k, c in cells.items() if c["label"] == "IMAGINES" and c["a3_ridge_label_near"] not in ("IMAGINES",) and c["a3_ridge_label_near"] is not None]
    return {"arm": arm, "status": "READ", "tier": "T0", "evidence": "MEASURED (ours)", "cells": cells, "another_direction_condition_met_in_cells": cond, "another_direction_condition": bool(cond),
            "a3_label_source": "given" if a3 is not None else "not given (condition needs --a3)", "instrument_controls_all_pass_beside": {"s%d" % s: R[s]["controls_all_pass"] for s in (0, 1)},
            "instrument_decision_input_imagines_beside_NOT_USED": {"s%d" % s: R[s]["decision_input"]["imagines"] for s in (0, 1)},
            "tool_sha256": [R[s]["tool_sha256"] for s in (0, 1)], "context": [R[s].get("context", 1) for s in (0, 1)], "ctx_tool_sha256": [R[s].get("ctx_tool_sha256") for s in (0, 1)]}
a3 = J(a.a3) if a.a3 and os.path.exists(a.a3) else None
out = {"rule": "NOTE_ADD174_AM4_HEADREAD section 2 (imag_minus_copy ci and control (a), not decision_input)", a.arm: summarise(a.arm, a3), a.dose_ref + " (beside)": summarise(a.dose_ref, None)}
BLOCKS = [a.arm, a.dose_ref + " (beside)"]
for nm in (a.arm, a.dose_ref, a.dose_ref2):
    k = nm + " ctx3 (beside, Q3)"; out[k] = summarise(nm, a3 if nm == a.arm else None, a.ctx3_root); BLOCKS.append(k)
od = a.out or a.root; os.makedirs(od, exist_ok=True)
json.dump(out, io.open("%s/HEADREAD_SUMMARY_%s.json" % (od, a.arm), "w", encoding="utf-8", newline="\n"), indent=1)
L = ["# HEADREAD summary %s (T0, MEASURED; applies NOTE section 2; names nothing)" % a.arm, ""]
for nm in BLOCKS:
    S = out[nm]; L.append("## " + nm + ": " + S["status"])
    if S["status"] != "READ": L.append(json.dumps(S)); continue
    L += ["| cell | label | if (a) green | s0 imag-copy [ci] | s1 imag-copy [ci] | control (a) ci s0 | s1 | A3 ridge label |", "|---|---|---|---|---|---|---|---|"]
    for k, c in S["cells"].items():
        p0, p1 = c["per_base"]["s0"], c["per_base"]["s1"]
        L.append("| %s | %s | %s | %+.3f [%+.3f, %+.3f] | %+.3f [%+.3f, %+.3f] | [%+.3f, %+.3f] | [%+.3f, %+.3f] | %s |" % (k, c["label"], c["skill_label_if_a_green"], p0["imag_minus_copy"], *p0["imag_minus_copy_ci"], p1["imag_minus_copy"], *p1["imag_minus_copy_ci"], *p0["control_a_ci"], *p1["control_a_ci"], c["a3_ridge_label_near"]))
    L += ["", "another-direction condition (IMAGINES where (a) green and A3 not IMAGINES): %s %s" % (S["another_direction_condition"], S["another_direction_condition_met_in_cells"]), ""]
io.open("%s/HEADREAD_SUMMARY_%s.md" % (od, a.arm), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print(json.dumps({nm: (out[nm]["status"], {k: c["label"] for k, c in out[nm].get("cells", {}).items()}) for nm in BLOCKS}))
