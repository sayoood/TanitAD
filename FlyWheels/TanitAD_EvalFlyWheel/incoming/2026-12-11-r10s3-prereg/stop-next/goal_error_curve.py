"""goal_error_curve.py -- how accurate must a predicted 4 s goal be before nearest-candidate selection stops helping?
The human 4 s point plus a synthetic error (Gaussian; `iso` in both axes, `lon` along the human direction of travel, `lat` across it), 5 noise draws per size; gain = true PDMS of the allowed
candidate nearest to the noisy goal minus the planner's own pick.  Ceiling-type diagnostic (ground truth + noise), never driving performance.  Reuses goal_nearest.py's functions."""
import argparse, gzip, importlib.util, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goal_nearest import K4, allowed, nearest

ap = argparse.ArgumentParser()
for k in ("scores", "fan", "human", "inputs", "navsim-ci", "out"): ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
z = np.load(a.fan, allow_pickle=False); fan = {k: z[k] for k in z.files if k in ("token", "anchor_traj", "sel_idx", "reach_keep", "ceil_keep", "r8_emit_keep")}
tok = [str(t) for t in fan["token"]]; human = json.load(open(a.human, encoding="utf-8")); logs = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]; lg = [logs[t]["log_name"] for t in tok]
P = np.stack([np.asarray(np.load(os.path.join(a.scores, t + ".npz"), allow_pickle=False)["pdms"], np.float64) for t in tok]) * 100.0
h = np.asarray([human[t] for t in tok], float); g = h[:, K4]; t4 = fan["anchor_traj"][:, :, K4].astype(float); ok = allowed(fan); ar = np.arange(len(tok)); own = P[ar, fan["sel_idx"]]
v = h[:, K4] - h[:, K4 - 1]; nrm = np.linalg.norm(v, axis=1, keepdims=True); u = np.where(nrm > 0.2, v / np.maximum(nrm, 1e-9), np.array([[1.0, 0.0]])); w = np.stack([-u[:, 1], u[:, 0]], 1)
sp = importlib.util.spec_from_file_location("nci", a.navsim_ci); up = os.path.dirname(os.path.dirname(os.path.abspath(a.navsim_ci))); sys.path.insert(0, os.path.dirname(up)); sys.path.insert(0, up)
m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); res = []
for mode in ("iso", "lon", "lat"):
    for s in ((0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0) if mode != "lat" else (0.25, 0.5, 1.0, 1.5)):
        gain = np.zeros(len(tok)); err = []
        for d in range(5 if s else 1):
            r = np.random.default_rng(100 + d); e1, e2 = r.normal(0, s, len(tok))[:, None], r.normal(0, s, len(tok))[:, None]
            e = (e1 * u if mode in ("iso", "lon") else 0) + (e2 * w if mode in ("iso", "lat") else 0); e = np.broadcast_to(e, g.shape)
            pk, _ = nearest(t4, g + e, ok); gain += (P[ar, pk] - own) / (5 if s else 1); err.append(np.linalg.norm(e, axis=1))
        c = m.paired_log_cluster_bootstrap(own + gain, own, lg, aggregation=m.AGG_SINGLE_STAGE, n_boot=2000, seed=0); err = np.concatenate(err)
        row = {"mode": mode, "sd_m": s, "goal_err_mean_m": round(float(err.mean()), 3), "goal_err_median_m": round(float(np.median(err)), 3), "delta": round(float(c["delta"]), 3), "lo": round(float(c["lo"]), 3), "hi": round(float(c["hi"]), 3)}
        res.append(row); print(row, flush=True)
do = np.linalg.norm(t4[ar, fan["sel_idx"]] - g, axis=1); print("own pick 4 s error: mean", round(float(do.mean()), 3), "median", round(float(np.median(do)), 3)); dl = ((t4[ar, fan["sel_idx"]] - g) * u).sum(1); dw = ((t4[ar, fan["sel_idx"]] - g) * w).sum(1)
print("own error sd lon", round(float(dl.std()), 3), "lat", round(float(dw.std()), 3), "mean abs lon", round(float(abs(dl).mean()), 3), "lat", round(float(abs(dw).mean()), 3))
json.dump({"rows": res, "own_err_4s": {"mean": float(do.mean()), "median": float(np.median(do)), "mean_abs_lon": float(abs(dl).mean()), "mean_abs_lat": float(abs(dw).mean())}}, open(a.out, "w"), indent=1)
