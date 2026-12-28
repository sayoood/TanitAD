import numpy as np
q = {k: np.load(f"/home/nvidia/hact/p/goal_gap_{k}.npz") for k in ("tr", "d")}; rng = np.random.default_rng(0)
def boot(e, log):
    u, g = np.unique(log, return_inverse=True); n, s = np.bincount(g), np.bincount(g, e); B = rng.integers(0, len(u), (2000, len(u))); return s[B].sum(1) / n[B].sum(1)
for i, t in enumerate((2, 4, 6)):
    r = {}
    for k, z in q.items():
        o = z["ok"][:, i]; x = z["goals"][:, i, :2] - z["human"][:, i]; r[k] = [(f(x)[o].mean(), boot(f(x)[o], z["log"][o])) for f in (lambda x: np.linalg.norm(x, axis=1), lambda x: np.abs(x[:, 0]), lambda x: np.abs(x[:, 1]))]
    for j, name in enumerate(("distance", "ahead", "across")):
        a, b = r["tr"][j], r["d"][j]; w = a[1] / b[1]; print(f"{t} s {name:9s} learned {a[0]:.2f} m, unseen {b[0]:.2f} m, ratio {a[0] / b[0]:.3f} [{np.quantile(w, .025):.3f}, {np.quantile(w, .975):.3f}]")
for k, z in q.items(): print(k, "speed", z["v0"].mean().round(2), "turn share", (z["cmd"] != 1).mean().round(3), "logs", len(np.unique(z["log"])))
