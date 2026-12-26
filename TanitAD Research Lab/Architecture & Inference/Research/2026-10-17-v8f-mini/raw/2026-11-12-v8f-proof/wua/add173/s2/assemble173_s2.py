"""assemble173_s2.py -- card ADD173 stage 2: names `B2F2-<arm>-...` from the box-2 outputs (dev box, CPU, reads small json only).

  python -I assemble173_s2.py [IN_DIR]  -> IN_DIR/RESULT_ADD173_S2.json   (default IN_DIR C:/Users/Admin/wua_work/add173/s2box2)
Inputs in IN_DIR: ARM173_MID-DEP-8x20.json, ARM173_FAR-DEP-8x20.json, REPRO173_S2.json, PULL2.json (box 2); S2_SEL.json (dev-box label build, kL2 / kO2 / kF).
Name rule = card section 4 / 6 unchanged (assemble() of train173.py), with the stage-1 controls kR and kX evaluated on ADD171's own rows (REPRO173_S2.json),
because the stage-2 row sets differ from ADD164's: kR2 (EGO ridge R^2 equals ADD164's L1 lead_gap cell < 1e-6) and kX2 (linear PCA256 + EGO read -0.1485 within 0.01).
"""
import json, os, sys
sys.dont_write_bytecode = True
IN = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Admin/wua_work/add173/s2box2"
SEL = "F:/TanitAD-scratch/v8proof/wua/add173/s2/out/S2_SEL.json"
KFD = "F:/TanitAD-scratch/v8proof/wua/add173/s2/out/KF_DIAG.json"


def main():
    sel = json.load(open(SEL)); kfd = json.load(open(KFD)); sel["kF"]["PASS_strict_float64_as_frozen_text"] = sel["kF"]["PASS"]; sel["kF"]["float32_roundtrip"] = kfd
    sel["kF"]["PASS"] = bool(kfd["max_abs_diff_after_float32_roundtrip_m"] <= 1e-6)  # stated choice (HANDOFF): the reference labels are float32-valued
    rep = json.load(open(f"{IN}/REPRO173_S2.json")); pull = json.load(open(f"{IN}/PULL2.json"))
    res = {"card": "ADD173", "stage": 2, "tier": "T0", "arms": {}, "controls": {
        "kL2": sel["kL2"], "kO2": sel["kO2"], "kF": sel["kF"], "kM2": {k: pull[k] for k in ("n", "md5_equal", "n_unique_clips", "PASS")}, "kE2": pull["kE2"], "repro": rep}}
    for arm, bin_ctl in (("MID-DEP-8x20", "kL2"), ("FAR-DEP-8x20", "kF")):
        p = f"{IN}/ARM173_{arm}.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p)); b = r["add171_run_arm"]; s6 = r["section6"]
        glob_ok = bool(sel[bin_ctl]["PASS"] and sel["kO2"]["PASS"] and pull["PASS"] and pull["kE2"]["PASS"] and rep["kR2_PASS"] and rep["kX2_PASS"] and s6["share_check"]["PASS"])
        arm_ok = bool(b["c1"]["PASS"] and b["shuffled"]["PASS"] and s6["null_B"]["PASS"])
        if not glob_ok or not arm_ok:
            name = f"B2F2-{arm}-WITHHELD"
        elif not (s6["planted_B"]["PASS"] and s6["sanity_B"]["PASS"]):
            name = f"B2F2-{arm}-INSTRUMENT-LIMITED"
        else:
            name = f"B2F2-{arm}-{b['computed_name']}"
        res["arms"][arm] = {"name": name, "computed_read": b["computed_name"], "global_ok": glob_ok, "arm_ok": arm_ok, "n": b["n"], "n_clips": b["n_clips"],
                            "seed_labels": b["seed_labels"], "ego_read_gate": b["ego_read_gate"], "perm_max": b["cells"]["perm_max"],
                            "cells": {s: b["cells"][s]["vs_ego_ridge"] for s in ("seed0", "seed1")}, "vs_ego_read": {s: b["cells"][s]["vs_ego_read"] for s in ("seed0", "seed1")},
                            "c1": b["c1"], "shuffled": b["shuffled"], "section6": s6, "beside_add171_stage1": r["cells_vs_add171_beside"],
                            "old_planted_control_beside": b["planted"], "stage2_kR_not_gating": b["kR"], "stage2_kX_not_gating": b["kX"],
                            "seconds": r["seconds"], "peak_wset_MB": r["peak_wset_MB"]}
    json.dump(res, open(f"{IN}/RESULT_ADD173_S2.json", "w"), indent=1); print(json.dumps({k: v["name"] for k, v in res["arms"].items()}, indent=1))


if __name__ == "__main__":
    main()
