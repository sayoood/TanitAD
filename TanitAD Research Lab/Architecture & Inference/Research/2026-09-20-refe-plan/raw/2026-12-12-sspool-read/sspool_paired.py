"""SSPOOL R8 (descriptive): SS_s0 minus L2p_s0, paired over the 107 logs, from the per-log tables of the official cv_select files.
Control: the same code must reproduce each arm's official gain vs step 0."""
import json, sys
import numpy as np
d = sys.argv[1]; J = {a: json.load(open(f"{d}/cv_select_{a}_s0red_s0.json")) for a in ("ss", "l2p")}
logs = sorted(J["ss"]["per_log"]); assert logs == sorted(J["l2p"]["per_log"])
n = np.array([J["ss"]["per_log"][l]["n"] for l in logs], float); assert all(J["l2p"]["per_log"][l]["n"] == m for l, m in zip(logs, n))
ex = J["ss"]["per_log"][logs[0]]["per_step"]["2000"]; print("fields", ex if not isinstance(ex, dict) else {k: ex[k] for k in list(ex)[:8]})
def col(a, s, k): return np.array([J[a]["per_log"][l]["per_step"][str(s)][k] for l in logs], float)
K = "pdms" if "pdms" in ex else [k for k in ex if "pdms" in k][0]
rng = np.random.default_rng(20260927); W = np.stack([np.bincount(rng.integers(0, len(logs), len(logs)), minlength=len(logs)) for _ in range(10000)]).astype(float)
off = J["ss"]["per_step"]["0"]["oof_pdms"]; c0 = col("ss", 0, K); mean = abs((c0 * n).sum() / n.sum() - off) < 1e-6 or abs((c0 * n).sum() / n.sum() * 100 - off) < 1e-6
wt = n if mean else np.ones_like(n); sc = 1.0
tot = (c0 * wt).sum() / n.sum(); sc = off / tot; print("per-log values are", "means" if mean else "sums", "scale", round(sc, 6))
out = {}
def ci(x):
    v = (W @ (x * wt)) / (W @ n) * sc; return [round(float((x * wt).sum() / n.sum() * sc), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
for s in (250, 500, 1000, 2000):
    out[s] = {"SS-L2p": ci(col("ss", s, K) - col("l2p", s, K)), "SS-C1": ci(col("ss", s, K) - c0), "L2p-C1": ci(col("l2p", s, K) - col("l2p", 0, K)),
              "official": [round(J[a]["margin"][str(s)]["gain"]["point"], 3) for a in ("ss", "l2p")]}
    print(s, out[s])
json.dump(out, open(d + "/sspool_paired.json", "w"), indent=1)
