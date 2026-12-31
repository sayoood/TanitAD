"""pick_far.py : metres between the picks of pick_r1.py and the human's path at 2, 4 and 6 s. Plans stand at 0.5, 1, 1.5, 2, 3, 4, 5, 6 s, the recorded path (log_xy) every 0.5 s."""
import glob, json, os, sys
import numpy as np
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; P = np.load(W + "pack2_r1s0.npz"); D = np.load(Q + "pick_r1.npz"); r = np.arange(len(P["log"]))
fs = [np.load(f) for f in sorted(glob.glob(Q + "freer1_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); plans = np.concatenate([np.concatenate([f["plans"] for f in fs])[o], P["fan"]], 1).astype(float); G = np.concatenate([f["goals"] for f in fs])[o][..., :2]
allp = np.concatenate([D["adopted"][:, None], D["pick"]], 1); names = ["adopted"] + D["rules"].tolist(); J = json.load(open(Q + "pick_r1.json")); log = P["log"].astype(str)
_, g = np.unique(log, return_inverse=True); B = np.random.default_rng(0).integers(0, g.max() + 1, (2000, g.max() + 1))
def ci(x, m): n, s = np.bincount(g[m], minlength=g.max() + 1), np.bincount(g[m], x[m], minlength=g.max() + 1); return [round(float(q), 3) for q in (x[m].mean(), *np.quantile(s[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
E = {}
for t, k, j, l in ((2, 3, 3, 0), (4, 5, 7, 1), (6, 7, 11, 2)):
    m = P["log_ok"][:, :j + 1].all(1); h = P["log_xy"][:, j].astype(float); e = np.linalg.norm(plans[r[:, None], allp][:, :, k] - h[:, None], axis=-1); E[t] = e
    print(t, "s, scenes", int(m.sum()), "own goal", ci(np.linalg.norm(G[:, l] - h, axis=-1), m), "adopted", ci(e[:, 0], m))
    for q, n in enumerate(names): x = J["rows"][n]; x.pop(f"off human {t} s", None); x[f"off human, {t} s"] = ci(e[:, q], m)[0]; x[f"off human minus adopted, {t} s"] = ci(e[:, q] - e[:, 0], m)
J.pop("own goals off the human path, 4 s and 6 s, m", None); json.dump(J, open(Q + "pick_r1_far.json", "w"), indent=1); print("ZZPICKFAR_DONE")
