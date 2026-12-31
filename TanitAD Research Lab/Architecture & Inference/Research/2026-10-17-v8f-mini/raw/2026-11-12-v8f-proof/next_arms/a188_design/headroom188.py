"""headroom188.py -- readout-level: would a CALIBRATED speed response (slope = reader ceiling 0.669) improve the CONTROL's speed skill? T0, DIAG188 preds. Also seed-paired A3 skill differences of R1 (ADD157) from TAB188."""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua"); import wua_a1 as A1
W = A1.boot_w(141); o = {}
for tag, c in (("seed0", "C0R0B_s0"), ("seed100", "C0R0Bb_s0")):
    P = np.load(f"{H}/DIAG188_{tag}_preds.npz"); J = json.load(open(f"{H}/DIAG188_{tag}.json"))["arms"][c]
    for k in ("k5", "k15"):
        g = lambda w: P[f"{c}|speed|{k}|{w}"]; yt, cc, cp, l, dv = g("yt"), g("cc"), g("cp"), g("log"), g("dv"); cs = lambda v: np.bincount(cc, weights=v, minlength=141)
        s = J[f"speed|{k}"]["offset_slope"]; p2 = l + (0.669 - s) * dv; e0, e1, sc = cs((yt - l) ** 2), cs((yt - p2) ** 2), cs((yt - cp) ** 2); d = (W @ (e0 - e1)) / (W @ sc)
        o[f"{c}|{k}"] = {"slope": s, "skill": float(1 - e0.sum() / sc.sum()), "skill_calibrated": float(1 - e1.sum() / sc.sum()), "gain": float((e0 - e1).sum() / sc.sum()), "gain_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "integral_a_dt_vs_true_dv_corr": None}
T = json.load(open(f"{H}/TAB188.json")); g = lambda a, t, c, m: T[f"a157:A157_{a}" if f"a157:A157_{a}" in T else f"157:A157_{a}"][t][c][m]
for c in ("C0", "C1"):
    for s in ("s0", "s1"):
        o[f"R1_minus_R0|{c}|{s}"] = {"A3_L2k15_speed": g(f"{c}R1_{s}", "A3", "L2|k15|speed", "skill") - g(f"{c}R0_{s}", "A3", "L2|k15|speed", "skill"), "A3_L2k15_gap": g(f"{c}R1_{s}", "A3", "L2|k15|lead_gap", "skill") - g(f"{c}R0_{s}", "A3", "L2|k15|lead_gap", "skill"),
            "A4_L2k5_speed": g(f"{c}R1_{s}", "A4", "L2|k5|lon|speed", "slope") - g(f"{c}R0_{s}", "A4", "L2|k5|lon|speed", "slope"), "A4_L2k5_gap": g(f"{c}R1_{s}", "A4", "L2|k5|lon|lead_gap", "slope") - g(f"{c}R0_{s}", "A4", "L2|k5|lon|lead_gap", "slope")}
for s, ctrl, arms in (("0", "185b2:A185B2_C0R0B_s0", ["185b2:A185B2_V2TB_s0", "185b2:A185B2_V2DB_s0", "186:A186_V2F_s0", "186:A186_V2E_s0"]), ("100", "185b2:A185B2_C0R0Bb_s0", ["185b2:A185B2_V2DBb_s0", "186:A186_V2Fb_s0", "186:A186_V2Eb_s0"])):
    ky = lambda a: a if a in T else "a" + a
    for a in arms: o[f"loss_vs_slope|{a}"] = {"slope_lost": T[ky(ctrl)]["A4"]["L2|k5|lon|speed"]["slope"] - T[ky(a)]["A4"]["L2|k5|lon|speed"]["slope"], "skill_lost_k15": T[ky(ctrl)]["A3"]["L2|k15|speed"]["skill"] - T[ky(a)]["A3"]["L2|k15|speed"]["skill"]}
json.dump(o, open(f"{H}/HEADROOM188.json", "w"), indent=1)
for k, v in o.items(): print(k, {a: ([round(x, 3) for x in b] if isinstance(b, list) else (round(b, 3) if b is not None else None)) for a, b in v.items()})
