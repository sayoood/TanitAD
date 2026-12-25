"""calrule.py ARM[+ARM] ... : exploratory, reading only. Is there a better fixed rule over a head's own five beliefs than the one it was built with? Rule: NC^a * DAC^b * (5 TTC^c + 5 EP + 2)/12 with every belief first pulled in by p' = sigmoid(t*logit(p)), planner's say k. Values are chosen on nine tenths of D's drives and measured on the tenth left out (10 folds, drives never split); then the choice made on all of D is measured on R1."""
import sys, itertools
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
def load(s):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); return {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
Q = {s: load(s) for s in ("d", "r1s0")}
def sub(a, s): return np.mean([np.load(f"{H}/work2/infer/{x}_{s}.npz")["sub"].astype(np.float64) for x in a.split("+")], 0)
GRID = {"a": (.7, 1, 1.5, 2, 3), "b": (.7, 1, 1.5, 2, 3), "c": (.7, 1, 1.5, 2, 3, 4), "t": (.5, .7, .85, 1, 1.2), "k": (0, .02, .05, .08, .12)}
BASE = dict(a=1, b=1, c=1, t=1, k=.05); KS = ("PDMS", "TTC", "EP", "NC", "DAC", "direction", "command")
for A in sys.argv[1:]:
    D = {}
    for s in Q:
        P = Q[s]; fin = np.isfinite(P["key"]); D[s] = (P, fin, np.where(fin, R1.std64(P["key"]), 0), np.log(np.clip(sub(A, s), 1e-6, 1 - 1e-6) / (1 - np.clip(sub(A, s), 1e-6, 1 - 1e-6))), {})
    def val(s, r):
        P, fin, k0, L, memo = D[s]; key = tuple(sorted(r.items()))
        if key not in memo:
            u = 1 / (1 + np.exp(-r["t"] * L)); x = u[..., 1] ** r["a"] * u[..., 0] ** r["b"] * (5 * u[..., 2] ** r["c"] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + r["k"] * k0
            memo[key] = {k: np.asarray(v, np.float32) for k, v in R2.values(P, np.where(fin, x, -1e9).argmax(1)).items() if k in KS}
        return memo[key]
    def best(m):
        r = dict(BASE); top = val("d", r)["PDMS"][m].mean()
        for _ in range(3):
            old = dict(r)
            for g in GRID:
                for x in GRID[g]:
                    c = dict(r); c[g] = x; v = val("d", c)["PDMS"][m].mean()
                    if v > top + 1e-9: top, r = v, c
            if r == old: break
        return r
    log = Q["d"]["log"].astype(str); u = np.unique(log); rng = np.random.default_rng(0); f = dict(zip(rng.permutation(u), np.arange(len(u)) % 10)); fo = np.array([f[x] for x in log])
    out = {k: np.zeros(len(log)) for k in KS}; ch = []
    for i in range(10):
        r = best(fo != i); ch.append(r); v = val("d", r)
        for k in KS: out[k][fo == i] = v[k][fo == i]
    b0 = val("d", BASE); print(A, "D built-in %.2f | left-out drives %.2f |" % (b0["PDMS"].mean(), out["PDMS"].mean()), " ".join("%s %+.2f [%+.2f, %+.2f]" % (k, *R2.boot(out[k] - b0[k], log)) for k in KS))
    r = best(np.ones(len(log), bool)); v, w = val("r1s0", r), val("r1s0", BASE); print(A, "chosen on all of D", r, "D %.2f" % val("d", r)["PDMS"].mean(), "| R1 %.2f to %.2f" % (w["PDMS"].mean(), v["PDMS"].mean()), " ".join("%s %+.2f [%+.2f, %+.2f]" % (k, *R2.boot(v[k] - w[k], Q["r1s0"]["log"].astype(str))) for k in KS))
    print(A, "folds", ch, flush=True)
