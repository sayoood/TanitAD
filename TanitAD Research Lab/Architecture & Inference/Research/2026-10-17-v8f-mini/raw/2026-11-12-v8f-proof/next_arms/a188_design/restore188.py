"""restore188.py -- ADD188 design, readout-level accounting of the 6 s speed-skill loss (CPU, T0). Uses DIAG188_*_preds.npz (per-anchor reader outputs).
gain test: loss(control - arm) = lost action gain + worse zero-acceleration rollout. restore test: give the arm back the control's offset response, pred' = pred_log + (slope_ctrl - slope_arm) * integral(a dt).
swap test: control's per-anchor action effect (log - noacc) added to the arm's noacc rollout."""
import sys, json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua"); import wua_a1 as A1
Wb = A1.boot_w(141); out = {}
def pc(b): return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
for tag, ctrl, arms in (("seed0", "C0R0B_s0", ["V2TB_s0", "V2DB_s0", "V2F_s0", "V2E_s0"]), ("seed100", "C0R0Bb_s0", ["V2DBb_s0", "V2Fb_s0", "V2Eb_s0"]), ("r1neg", "C0R0_s1", ["C1R0_s1", "C1R1_s1", "NEG3_s0"])):
    if not os.path.exists(f"{HERE}/DIAG188_{tag}.json"): continue
    P = np.load(f"{HERE}/DIAG188_{tag}_preds.npz"); J = json.load(open(f"{HERE}/DIAG188_{tag}.json"))["arms"]
    for k in ("k5", "k15"):
        g = lambda a, w: P[f"{a}|speed|{k}|{w}"]; yt, cc, dv = g(ctrl, "yt"), g(ctrl, "cc"), g(ctrl, "dv"); cs = lambda v: np.bincount(cc, weights=v, minlength=141)
        sk = lambda a, p: 1 - cs((yt - p) ** 2).sum() / cs((yt - g(a, "cp")) ** 2).sum(); bk = lambda a, p: 1 - (Wb @ cs((yt - p) ** 2)) / (Wb @ cs((yt - g(a, "cp")) ** 2))
        c, cn = g(ctrl, "log"), g(ctrl, "noacc")
        for a in arms:
            l, n = g(a, "log"), g(a, "noacc"); ds = J[ctrl][f"speed|{k}"]["offset_slope"] - J[a][f"speed|{k}"]["offset_slope"]
            loss = sk(ctrl, c) - sk(a, l); d0 = sk(ctrl, cn) - sk(a, n); r = {"control": round(sk(ctrl, c), 3), "arm": round(sk(a, l), 3), "loss": round(loss, 3), "loss_ci": pc(bk(ctrl, c) - bk(a, l)),
                "of_which_zero_acc_rollout": round(d0, 3), "zero_acc_ci": pc(bk(ctrl, cn) - bk(a, n)), "of_which_lost_action_gain": round(loss - d0, 3), "action_ci": pc((bk(ctrl, c) - bk(ctrl, cn)) - (bk(a, l) - bk(a, n))),
                "restore_control_slope": round(sk(a, l + ds * dv), 3), "restore_ceiling_slope_0.67": round(sk(a, l + (0.669 - J[a][f"speed|{k}"]["offset_slope"]) * dv), 3), "swap_control_action_effect": round(sk(a, n + (c - cn)), 3),
                "offset_slope_ctrl_arm": [round(J[ctrl][f"speed|{k}"]["offset_slope"], 3), round(J[a][f"speed|{k}"]["offset_slope"], 3)],
                "mean_imag_minus_copy_ctrl_arm_true": [round(float((c - g(ctrl, "cp")).mean()), 3), round(float((l - g(a, "cp")).mean()), 3), round(float((yt - g(ctrl, "cp")).mean()), 3)],
                "rms_noacc_change_ctrl_arm": [round(float(np.sqrt(((cn - g(ctrl, "cp")) ** 2).mean())), 3), round(float(np.sqrt(((n - g(a, "cp")) ** 2).mean())), 3)],
                "bias_free_noacc_skill_ctrl_arm": [round(sk(ctrl, cn - (cn - yt).mean()), 3), round(sk(a, n - (n - yt).mean()), 3)]}
            out[f"{tag}|{a}|{k}"] = r; print(tag, a, k, r)
json.dump(out, open(f"{HERE}/RESTORE188.json", "w"), indent=1)
