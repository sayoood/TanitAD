import json, glob
import numpy as np
rows = [json.loads(x) for x in open("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/tmp/bhd_tail50.jsonl", encoding="utf-8")]
keys = ["total", "ckpt", "goal", "lat", "lon", "cons", "ade", "fde", "acc", "wm", "grad_norm"]
out = {"steps": [rows[0]["step"], rows[-1]["step"]], "n": len(rows)}
for k in keys:
    v = np.array([r[k] for r in rows if k in r], float)
    out[k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
out["dagger_n_mean_per_interval"] = float(np.mean([r["dagger_n"] for r in rows]))
out["dagger_rows_mean_per_interval"] = float(np.mean([r["dagger_rows"] for r in rows]))
out["swap_share"] = out["dagger_n_mean_per_interval"] / out["dagger_rows_mean_per_interval"]
res = {}
for f in sorted(glob.glob("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd/replay/REC_BHD_s*.npz")) + sorted(glob.glob("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd/replay/REC_T9r_s*.npz")):
    z = np.load(f)
    dv = np.asarray(z["dv"], float)        # own minus logged speed (m/s) at the final pre-roll re-base
    t = -dv                                # dv_tgt = logged - own
    a = np.abs(t)
    sl1 = np.where(a < 1.0, 0.5 * t * t, a - 0.5)
    res[f.split("/")[-1]] = {"n": int(dv.size), "median_abs": float(np.median(a)), "p90_abs": float(np.percentile(a, 90)), "mean_dv_tgt": float(t.mean()),
                              "sl1_at_dvhat0_mean": float(sl1.mean()), "sl1_at_dvhat0_median": float(np.median(sl1)), "mse_at_dvhat0": float((t * t).mean())}
out["read_dv_distribution_aged_eval"] = res
json.dump(out, open("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/tmp/magn.json", "w"), indent=1)
print(json.dumps(out, indent=1))
