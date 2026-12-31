"""card167.py -- card ADD167: names and controls from the per-arm MLP_s<k>.json files (mlp167.py) and the state checks (ctl167.py).
  python -I card167.py [--smoke]   -> C:/Users/Admin/wua_work/add167/RESULT_ADD167.json (or smoke/RESULT_ADD167.json)
Label rule: wua_card.lab_enc (unedited import), bar 0.10, then the permutation part of ADD155 Amendment 3 on the test arms
(NOT-ENCODED unless the observed dR^2 exceeds all 19 draws at every seed).
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_card as C   # noqa: E402

W = "C:/Users/Admin/wua_work"
SMOKE = "--smoke" in sys.argv
D = f"{W}/add167" + ("/smoke" if SMOKE else "")
B164 = "F:/TanitAD-scratch/v8proof/wua/add164/results"
B166 = "F:/TanitAD-scratch/v8proof/wua/add166/results"
TEST = ("POOL-MID", "EVAL-MID", "EVAL-FAR")
NEAR = ("POOL-NEAR", "EVAL-NEAR")
REPS = ("L1", "L2", "L3", "TOK-MEAN")
BAR = 0.10


def load(arm):
    return [json.load(open(f"{D}/{arm}/MLP_s{k}.json")) for k in range(3)]


def main():
    R = {a: load(a) for a in TEST + NEAR}
    cells, ctl = {}, {}
    for a in TEST + NEAR:
        for r in REPS:
            per = [R[a][k]["cells"][r] for k in range(3)]
            base = C.lab_enc([p["mlp"] for p in per], BAR)
            c = {"rule_base": base, "per_seed": [{"delta": p["mlp"]["delta"], "ci": p["mlp"]["ci"], "r2_full": p["mlp"]["r2_full"], "r2_ego": p["mlp"]["r2_ego"],
                                                  "n": p["mlp"]["n"], "n_clips": p["mlp"]["n_clips"]} for p in per],
                 "mean": float(np.mean([p["mlp"]["delta"] for p in per])),
                 "lin_temporal": {"label": C.lab_enc([p["lin_temporal"] for p in per], BAR), "mean": float(np.mean([p["lin_temporal"]["delta"] for p in per])),
                                  "per_seed": [{"delta": p["lin_temporal"]["delta"], "ci": p["lin_temporal"]["ci"]} for p in per]}}
            c["mlp_minus_lin_temporal"] = c["mean"] - c["lin_temporal"]["mean"]
            c["lin_pca"] = {"label": C.lab_enc([p["lin_pca"] for p in per], BAR), "mean": float(np.mean([p["lin_pca"]["delta"] for p in per])),
                            "per_seed": [{"delta": p["lin_pca"]["delta"], "ci": p["lin_pca"]["ci"]} for p in per]}
            c["pca_var_frac_mean"] = float(np.mean([np.mean(R[a][k]["pca_var_frac"][r]) for k in range(3)]))
            try:                                                  # beside only: ADD166's full-input MLP on the same cell
                b6 = json.load(open(f"{B166}/RESULT_ADD166.json"))["cells"][f"{a}|{r}"]
                c["add166_mlp_full_input"] = {"label": b6["label"], "mean": b6["mean"]}
            except Exception as e:
                c["add166_mlp_full_input"] = {"error": str(e)}
            if a in TEST:
                c["exceeds_all"] = [p["exceeds_all"] for p in per]
                c["perm_max"] = [p["perm_max"] for p in per]
                c["label"] = base if all(c["exceeds_all"]) or base == "NOT-ENCODED" else "NOT-ENCODED"
                c["c1"] = {"label": C.lab_enc([p["c1"] for p in per], BAR), "mean": float(np.mean([p["c1"]["delta"] for p in per]))}
            else:
                c["label"] = base
            try:
                b = json.load(open(f"{B164}/RESULT_ADD164.json"))["cells"][f"{a}|{r}"]
                c["add164_linear_single_frame"] = {"label": b["label"], "mean": float(np.mean([s["delta"] for s in b["per_seed"]]))}
            except Exception as e:      # beside only
                c["add164_linear_single_frame"] = {"error": str(e)}
            cells[f"{a}|{r}"] = c
    # ---- controls that withhold the names
    kL = {}
    for a in TEST + NEAR:
        want = json.load(open(f"{B164}/{a}/labels/WUA_LABELS.npz.json"))["sha256"]
        kL[a] = all(R[a][k]["labels_sha256"] == want for k in range(3))
    ctl["kL_labels_equal_add164"] = {"arms": kL, "PASS": all(kL.values())}
    kR = {}
    for a in TEST + NEAR:
        kR[a] = [abs(R[a][k]["controls"]["kR_lin_ego_r2"] - json.load(open(f"{B164}/{a}/a1/RESULT_A1_s{k}.json"))["cells"]["L1|lead_gap"]["r2_ego"]) for k in range(3)]
    ctl["kR_ego_ridge_reproduces_add164"] = {"max_abs_diff": max(max(v) for v in kR.values()), "per_arm": kR,
                                             "PASS": SMOKE or max(max(v) for v in kR.values()) <= 1e-6}
    kP = max(R[a][k]["cells"][r]["kP_align"] for a in TEST for k in range(3) for r in REPS)
    ctl["kP_perm_alignment"] = {"max_abs_diff": kP, "PASS": kP <= 1e-9}
    c1bad = [f"{a}|{r}" for a in TEST for r in REPS if cells[f"{a}|{r}"]["c1"]["label"] != "NOT-ENCODED"]
    ctl["c1_shuffled_label_not_encoded"] = {"cells_reading_encoded_or_partial": c1bad, "PASS": not c1bad}
    try:
        kS = {t: json.load(open(f"{D if SMOKE else W + '/add167'}/KS_{t}.json")) for t in ("before", "after")}
        ctl["kS_states_read_only"] = {"before": kS["before"]["PASS"], "after": kS["after"]["PASS"], "PASS": kS["before"]["PASS"] and kS["after"]["PASS"]}
    except FileNotFoundError:
        ctl["kS_states_read_only"] = {"PASS": SMOKE, "note": "missing"}
    withhold = not all(ctl[k]["PASS"] for k in ("kL_labels_equal_add164", "kR_ego_ridge_reproduces_add164", "kP_perm_alignment",
                                                "c1_shuffled_label_not_encoded", "kS_states_read_only"))
    # ---- instrument validity
    v1 = {a: [r for r in REPS if cells[f"{a}|{r}"]["label"] == "ENCODED-BEYOND-EGO"] for a in NEAR}
    ctl["kV1_near_positive"] = {"encoded_reps": v1, "PASS": all(len(x) >= 2 for x in v1.values())}
    v2 = {f"{a}|{r}": float(np.mean([R[a][k]["controls"]["kV2_speed"][r]["delta"] for k in range(3)])) for a in TEST for r in REPS}
    ctl["kV2_speed_inside_ego"] = {"seed_mean_dr2": v2, "PASS": min(v2.values()) >= -0.05}
    valid = ctl["kV1_near_positive"]["PASS"] and ctl["kV2_speed_inside_ego"]["PASS"]
    # ---- beside, deciding nothing: the EGO MLP (same rows, seeds and tuning as ADD166's) against ADD166's per seed
    kE = []
    for a in TEST + NEAR:
        for k in range(3):
            try:
                b6 = json.load(open(f"{B166}/{a}/MLP_s{k}.json"))["cells"]["L1"]["mlp"]["r2_ego"]
                kE.append(abs(R[a][k]["cells"]["L1"]["mlp"]["r2_ego"] - b6))
            except Exception:
                pass
    ctl["kE_ego_mlp_vs_add166_beside"] = {"max_abs_diff": max(kE) if kE else None, "n": len(kE), "PASS": True, "note": "beside, withholds nothing"}
    # ---- names (card section 4)
    far = [r for r in REPS if cells[f"EVAL-FAR|{r}"]["label"] == "ENCODED-BEYOND-EGO"]
    mid = [f"{a}|{r}" for a in ("POOL-MID", "EVAL-MID") for r in REPS if cells[f"{a}|{r}"]["label"] == "ENCODED-BEYOND-EGO"]
    p_comp = "PCA-MLP-FAR-ENCODED" if len(far) >= 2 else ("PCA-MLP-FAR-PARTIAL" if far else "PCA-MLP-FAR-NOT")
    s_comp = "PCA-MLP-MID-ENCODED" if len(mid) >= 4 else ("PCA-MLP-MID-PARTIAL" if mid else "PCA-MLP-MID-NOT")
    if withhold:
        prim, sec = "WITHHELD (a control failed)", "WITHHELD (a control failed)"
    elif not valid:
        prim, sec = "PCA-MLP-INSTRUMENT-LIMITED", s_comp
    else:
        prim, sec = p_comp, s_comp
    out = {"card": "ADD167", "tier": "T0 (world-model diagnostic on logged frames, never driving performance)", "smoke": SMOKE,
           "target": "lead_gap in metres inside ADD164's bins", "probe": "temporal MLP (64 hidden) on [per-fold PCA64(state t-4..t), EGO] vs [EGO], train-only tuning",
           "name_primary": prim, "name_secondary": sec, "computed_primary": p_comp, "computed_secondary": s_comp,
           "far_encoded": far, "mid_encoded": mid, "controls_withhold": withhold, "instrument_valid": valid,
           "cells": cells, "controls": ctl,
           "seconds_per_unit": {f"{a}|s{k}": R[a][k]["seconds"] for a in TEST + NEAR for k in range(3)},
           "tool_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    json.dump(out, open(f"{D}/RESULT_ADD167.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("name_primary", "name_secondary", "computed_primary", "computed_secondary", "far_encoded", "mid_encoded",
                                         "controls_withhold", "instrument_valid")}, indent=1))
    print(json.dumps({k: v["PASS"] for k, v in ctl.items()}))
    for k, c in cells.items():
        print(f"{k:18s} {c['label'][:12]:12s} mean {c['mean']:+.3f} lin_t {c['lin_temporal']['mean']:+.3f} ({c['lin_temporal']['label'][:9]})"
              f" lin_pca {c['lin_pca']['mean']:+.3f} ({c['lin_pca']['label'][:9]}) var {c['pca_var_frac_mean']:.2f}"
              + (f" pmax {max(c['perm_max']):+.3f} c1 {c['c1']['mean']:+.3f}" if 'c1' in c else ""))


if __name__ == "__main__":
    main()
