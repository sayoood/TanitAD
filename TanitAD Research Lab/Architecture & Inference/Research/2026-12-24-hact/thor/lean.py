"""How much should the planner's key count? score = a x standardised key + HAct PL's residual; points per a on R1 (streets the planner never trained on) and R2 (planner's own training scenes). CPU."""
import numpy as np, sys
W = "/home/nvidia/hact/work/"; A = [0, .1, .25, .5, .75, 1, 1.5, 2, 3]
def std(k):
    ok = np.isfinite(k); x = np.where(ok, k, 0); n = ok.sum(1, keepdims=True); m = x.sum(1, keepdims=True) / n; s = np.sqrt((((x - m) * ok) ** 2).sum(1, keepdims=True) / (n - 1)); return np.where(ok, (x - m) / np.maximum(s, 1e-6), -1e9), ok
for s, files in (("R1", ["r1s0", "r1s1"]), ("R2", ["r2"])):
    for arm in ("PL", "P", "B"):
        out = []
        for f in files:
            P = np.load(W + f"pack_{f}.npz"); t = P["terms"].astype(float); y = 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12; z, ok = std(P["key"]); i = np.arange(len(y)); log = P["log"].astype(str)
            for q in "01":
                try: r = np.load(W + f"infer/{arm}{q}_{f}.npz")["res"].astype(float).sum(-1)
                except FileNotFoundError: continue
                out.append([y[i, np.where(ok, (a * z if a else 0 * z) + r, -1e9).argmax(1)] for a in A])
        if not out: continue
        o = np.array(out).reshape(len(out), len(A), -1); m = o.mean(0); pl = y[i, z.argmax(1)]; u, g = np.unique(log, return_inverse=True); R = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); c = np.bincount(g); base = m[A.index(1)]
        def ci(d): b = np.bincount(g, d); x = b[R].sum(1) / c[R].sum(1); return "%+.2f [%+.2f %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
        print(s, arm, "planner %.2f" % pl.mean(), "| a=1 %.2f |" % base.mean(), " ; ".join(f"a={a}: {ci(m[k] - base)}" for k, a in enumerate(A) if a != 1))
