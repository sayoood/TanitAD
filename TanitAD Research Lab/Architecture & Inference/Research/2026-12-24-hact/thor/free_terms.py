"""free_terms.py: card H-HACT2-16, each part of the score on its own: F (own goals + fixed shapes, no ranking) minus the planner's plans with its ranking. Paired over recordings, B 2,000. Reading only."""
import json, numpy as np
R = "/home/nvidia/hact/"; Q = R + "p/"
P = np.load(R + "work2/pack2_d.npz"); z = np.load(Q + "free_read.npz"); names = [str(x) for x in z["names"]]; Y = z["terms"].astype(float); log, v = P["log"].astype(str), P["v0"]
seen = np.zeros(len(log), bool)
for f in ("pickplans.npz", "fixed.npz"): seen[np.load(Q + f)["idx"]] = True
def ci(d, m):
    u, g = np.unique(log[m], return_inverse=True); n = np.bincount(g); s = np.bincount(g, d[m]); i = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
    return [round(float(x), 2) for x in (d[m].mean(), *np.quantile(s[i].sum(1) / n[i].sum(1), (0.025, 0.975)))]
sc = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; a, out = names.index("adopted"), {}
T = {"no collision": 0, "on the road": 1, "time to collision": 2, "comfort": 3, "progress": 4}
for k in ("F", "PL, no ranking", "F and PL"):
    f = names.index(k); r = {t: ci(100 * (Y[:, f, j] - Y[:, a, j]), ~seen) for t, j in T.items()}; r["score"] = ci(sc[:, f] - sc[:, a], ~seen)
    r["scenes with 0 points, more"] = ci(100 * ((sc[:, f] == 0).astype(float) - (sc[:, a] == 0)), ~seen)
    for n, m in (("under 2 m/s", v < 2), ("2 to 6", (v >= 2) & (v < 6)), ("6 to 10", (v >= 6) & (v < 10)), ("over 10", v >= 10)): r["score, " + n] = ci(sc[:, f] - sc[:, a], ~seen & m)
    out[k] = r; print("==", k, "minus adopted, points"); [print(f"   {t:28s} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]{' SEPARATED' if x[1] > 0 or x[2] < 0 else ''}") for t, x in r.items()]
best = sc.max(1); print("best of all listed picks", round(float(best[~seen].mean()), 2)); json.dump(out, open(Q + "free_terms.json", "w"), indent=1)
