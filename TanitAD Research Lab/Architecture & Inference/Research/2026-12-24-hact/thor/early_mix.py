"""How should HAct 2's own factors be put together? Search on four fifths of the logs of D, read on the fifth left out. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
arm = sys.argv[1]
z = np.load(f"{H}/work2/pack2_d.npz")
P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "v0")}
log = P["log"].astype(str); key = R1.std64(P["key"]); fin = np.isfinite(P["key"]); k0 = np.where(fin, key, 0).astype(np.float32)
q = np.load(f"{H}/work2/infer/{arm}_d.npz"); u = q["sub"].astype(np.float32); s = (np.where(fin, key, 0) + q["res"].sum(-1)).astype(np.float32); s = np.where(fin, s, 0)
dac, nc, ttc, ddc, ep = (np.clip(x, 1e-4, 1) for x in np.moveaxis(u, -1, 0))
n = len(log); I = np.arange(n)
pdms = R1.TR_pdms(P["terms"].astype(np.float64)); hum = np.where(P["log_ok"][:, 7, None], np.linalg.norm(P["fan"][:, :, 5] - P["log_xy"][:, None, 7], axis=-1), 0).clip(max=10)
y = 100 * (pdms - .05 * P["off_cmd"] - .05 * (1 - P["ddc"]) - .01 * hum)
KS = ("NC", "DAC", "TTC", "EP", "PDMS", "zero", "direction", "command", "human_m")
PLv = [R2.values(P, R1.pick(P["key"], np.load(f"{H}/work2/infer/PL{i}_d.npz")["res"])) for i in (0, 1)]
base = {k: np.mean([v[k] for v in PLv], 0) for k in KS}
def show(name, p):
    v = R2.values(P, p); d = {k: R2.boot(v[k] - base[k], log) for k in KS}
    print(f"{name:26s} {v['PDMS'].mean():6.2f} with prices {y[I, p].mean():6.2f} | " + " ".join("%s %+.2f%s" % (k, r[0], "" if r[1] <= 0 <= r[2] else "*") for k, r in d.items()) + "  [%+.2f,%+.2f]" % tuple(d["PDMS"][1:]), flush=True)
def mix(w):
    a, b, c, e, pc, pd, kk, ss = w
    f = nc ** a * dac ** b * (5 * ttc ** c + 5 * ep ** e + 2) / 12
    return np.where(fin, f - pc * P["off_cmd"] - pd * (1 - ddc) + kk * k0 + ss * s, -1e9)
plain = (1, 1, 1, 1, .05, .05, 0, 0)
show(arm + " as trained", np.where(fin, s, -1e9).argmax(1)); show("factors, target prices", mix(plain).argmax(1))
for kk in (.02, .03, .04, .05, .06, .08, .1, .15): show(f"  + {kk} planner", mix((1, 1, 1, 1, .05, .05, kk, 0)).argmax(1))
rng = np.random.default_rng(0); G = [plain] + [(1, 1, 1, 1, .05, .05, kk, 0) for kk in (.03, .05, .08)]
for _ in range(220):
    G.append((rng.choice([.5, 1, 1.5, 2, 3]), rng.choice([.5, 1, 1.5, 2, 3]), rng.choice([.5, 1, 1.5, 2, 3]), rng.choice([.5, 1, 1.5, 2]), rng.choice([.02, .05, .1]), rng.choice([.05, .1, .2]), rng.choice([0, .02, .04, .06, .08, .12]), rng.choice([0, 0, .01, .02, .04])))
R = np.stack([mix(w).argmax(1) for w in G]); Y = np.stack([y[I, p] for p in R]); D = np.stack([100 * pdms[I, p] for p in R])
best = np.argsort(-Y.mean(1))[:6]
for i in best: print("  best on all of D", [float(x) for x in G[i]], round(Y[i].mean(), 3), "PDMS", round(D[i].mean(), 3))
un, g = np.unique(log, return_inverse=True); fold = np.random.default_rng(1).permutation(len(un))[g] % 5
p = np.zeros(n, int); used = []
for f in range(5):
    j = Y[:, fold != f].mean(1).argmax(); p[fold == f] = R[j, fold == f]; used.append(int(j))
show("searched, read on left-out", p); print("   chosen per fifth", used)
# three factors alone against the truth: which mistake costs most
T = P["terms"].astype(np.float64); tr = [T[..., 0], T[..., 1], T[..., 2], P["ddc"].astype(float), T[..., 4]]
own = [nc, dac, ttc, ddc, ep]
for j, nm in enumerate(("NC", "DAC", "TTC", "DDC", "EP")):
    x = list(own); x[j] = tr[j]
    f = x[0] * x[1] * (5 * x[2] + 5 * x[4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - x[3]) + .05 * k0
    show(f"  true {nm}", np.where(fin, f, -1e9).argmax(1))
