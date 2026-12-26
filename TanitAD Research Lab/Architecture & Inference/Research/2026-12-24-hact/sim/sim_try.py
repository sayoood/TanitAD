"""The joined simulated set through the gate's own label check (everything but scoring again) and through the loader and one real learning step's pictures. CPU."""
import json, sys
import numpy as np, torch
S = "/home/nvidia/hact/tree_dev8/stack/"; sys.path[:0] = [S, S + "scripts"]
import hact2_gate as G, hact2_train as TR
from tanitad.models import hact2 as M
P = dict(np.load(sys.argv[1])); keys = [tuple(k) for k, _ in json.load(open(sys.argv[2] + "/frames.json"))["items"]]; idx = {str(t): {"log": f"sim:{t}", "pos": 0} for t in P["token"]}
r = G.check_clock(P, lambda P, i: P["terms"][i], keys, idx); print("label check", r["status"], r["reasons"], r["details"]["collisions"], "driven path vs devkit %.4f m" % r["details"]["driven_vs_devkit_q999_m"])
bad = {k: G.check_clock(x, lambda P, i: P["terms"][i], keys, idx)["reasons"][:1] for k, x in G.clock_faults(P).items() if "1 s slot" not in k and "scores" not in k}; print("planted:", {k: bool(v) for k, v in bad.items()})
print("pictures", G.check_cells(sys.argv[2] + "/cells.npy", "none", [[list(k), v] for k, v in json.load(open(sys.argv[2] + "/frames.json"))["items"]], np.arange(0, len(keys), max(1, len(keys) // 12))[:12]))
W = "/home/nvidia/hact/work2/"
for n, f in (("simulated", sys.argv[1]), ("real D", W + "pack2_d.npz")):
    z = np.load(f); t = z["terms"].astype(float); q = t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12; pk = q[np.arange(len(q)), z["pick"]]
    print(n, "scenes", len(q), "| best plan %.3f planner's pick %.3f mean plan %.3f" % (q.max(1).mean(), pk.mean(), q.mean()), "| speed %.1f m/s" % z["v0"].mean(), "| command L/S/R/other", np.round(np.bincount(z["cmd"].astype(int), minlength=4)[:4] / len(q), 2).tolist(), "| pick fails: collision %.3f road %.3f close %.3f" % tuple((t[np.arange(len(q)), z["pick"], k] < 1).mean() for k in (0, 1, 2)))
