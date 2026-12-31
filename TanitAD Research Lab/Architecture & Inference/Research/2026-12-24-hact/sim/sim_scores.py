"""True scores of the planner's plans on simulated scenes next to those on the real scene each comes from. sim_scores.py WORK"""
import glob, json, sys
import numpy as np
O = sys.argv[1]; s = json.load(open(f"{O}/data/openscene/sample.json")); f = sorted(glob.glob(f"{O}/fan/*/*.npz")); z = [np.load(x, allow_pickle=True) for x in f]; print([x.rsplit("/", 2)[-1] for x in f][:4], {k: z[0][k].shape for k in z[0].files})
import collections
W = "/home/nvidia/hact/work2/"; real = {}
for q in ("train", "x"):
    p = np.load(W + f"pack2_{q}.npz"); ix = {str(t): i for i, t in enumerate(p["token"].tolist())}; T = p["terms"]
    if q == "train": print("pack terms", T.shape, T.dtype)
    for t, r in s["real_scene"].items():
        r = r.split("-")[0]
        if r in ix: real[t] = T[ix[r]]
np.save("/tmp/sim_real.npy", {"n": len(real)}, allow_pickle=True); key = "terms" if "terms" in z[0].files else None; print("real partners", len(real))
if key:
    tk = np.concatenate([x["token"] for x in z]).astype(str).tolist(); A = np.concatenate([x[key] for x in z]); k = [i for i, t in enumerate(tk) if t in real]; B = np.stack([real[tk[i]] for i in k])
    for n, X in (("simulated", A[k]), ("real", B)): print(n, "terms mean over plans", np.round(X.reshape(-1, X.shape[-1]).astype(float).mean(0), 3), "best plan (last column)", round(float(X[..., -1].max(1).mean()), 3), "scenes with no good plan (<0.5)", int((X[..., -1].max(1) < .5).sum()))
