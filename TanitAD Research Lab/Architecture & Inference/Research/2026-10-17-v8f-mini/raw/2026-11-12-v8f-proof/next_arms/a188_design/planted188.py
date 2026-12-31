"""planted188.py -- the numbers the build tests must reproduce: analytic properties of the two-regressor residual with the fitted betas (no model)."""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); B = np.load(H + "/BETAS188_s0.npz"); bg, bv, bo = B["bg_joint"], B["bv_joint"], B["beta_old"]
S = 1 / np.linalg.norm(bo); D = np.linalg.pinv(np.stack([bg, bv])); o = {"scale_abs_w_old": float(S), "norm_bg": float(np.linalg.norm(bg)), "norm_bv": float(np.linalg.norm(bv)), "cond_B": float(np.linalg.cond(np.stack([bg, bv])))}
for T in (1.2, 2.0):
    t = -0.5 * T * T * bg + T * bv; told = -0.5 * T * T * bo; zero = np.zeros_like(t)
    o[f"T{T}_d1"] = {"term_at_exact_response": 0.0, "term_if_no_response_m": float(S * np.linalg.norm(t)), "term_if_old_target_met_m": float(S * np.linalg.norm(t - told)), "old_term_if_new_target_met_m": float(S * np.linalg.norm(t - told)), "dual_read_of_target": (t @ D).tolist(), "old_par_of_new_target_m": float(t @ bo * S * S + 0.5 * T * T)}
# omitted-variable account of the old u
r = json.load(open(H + "/FIT188_s0.json")); g = r["regressors"]; lam = g["uncentred_corr_dg_dv"] * g["rms_dv_mps"] / g["rms_dg_m"]; u = bo / 0.938
o["omitted_variable"] = {"lambda_dv_per_dg": lam, "u_minus_(bg+lambda*bv)_maxabs": float(np.abs(u - bg - lam * bv).max()), "norm_gap_part": float(np.linalg.norm(bg)), "norm_speed_part": float(lam * np.linalg.norm(bv)), "share_of_u_along_u_from_speed": float(lam * (bv @ u) / (u @ u)), "implied_dv_mps_at_d1_T2": float(-2 * 0.938 * lam)}
json.dump(o, open(H + "/PLANTED188.json", "w"), indent=1); print(json.dumps(o, indent=1))
