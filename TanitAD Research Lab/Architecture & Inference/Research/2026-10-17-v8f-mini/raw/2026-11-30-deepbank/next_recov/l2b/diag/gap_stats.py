"""gap_stats.py (MM diagnostic): the speed offset dv at the final pre-roll re-base (own minus logged, m/s) in the banked L2B and T6 replay
records, beside the trained head's dv_hat (DVHAT_*.json). Writes DIAG_DVHAT.json. Decides nothing."""
import json
import numpy as np
B = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/"
out = {}
for name, p in [("L2B_s0", B + "l2b/replay/REC_L2B_s0.npz"), ("L2B_s1", B + "l2b/replay/REC_L2B_s1.npz"),
                ("T6_s0", B + "replay/REC_T6_s0.npz"), ("T6_s1", B + "replay/REC_T6_s1.npz")]:
    dv = np.asarray(np.load(p)["dv"], np.float64).reshape(-1)
    a = np.abs(dv)
    out["gap_" + name] = {"n": int(dv.size), "mean": float(dv.mean()), "abs_p50": float(np.percentile(a, 50)), "abs_p90": float(np.percentile(a, 90)), "abs_mean": float(a.mean())}
for s in ("s0", "s1"):
    try:
        out["dvhat_L2B_" + s] = json.load(open(B + f"l2b/diag/DVHAT_L2B_{s}.json"))
    except FileNotFoundError:
        out["dvhat_L2B_" + s] = None
for s in ("s0", "s1"):
    d, g = out["dvhat_L2B_" + s], out["gap_L2B_" + s]
    if d:
        out["ratio_" + s] = {"abs_p50_dvhat_over_abs_p50_gap": d["abs_p50"] / g["abs_p50"], "shift_at_6s_p50_m": 6.0 * d["abs_p50"], "shift_at_6s_p90_m": 6.0 * d["abs_p90"]}
json.dump(out, open(B + "l2b/diag/DIAG_DVHAT.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v)[:260])
