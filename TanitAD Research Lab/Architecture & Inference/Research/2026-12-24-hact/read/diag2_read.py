"""EXPLORATORY, post hoc: fit on training scenes against unknown logs, and the progress ranking with ties handled."""
import numpy as np, os
W = "/home/nvidia/hact/work"
def avg_rank(a):
    u, inv, n = np.unique(a, return_inverse=True, return_counts=True); e = np.cumsum(n); return (e - (n - 1) / 2.0)[inv]
def pdms(t): t = np.asarray(t, np.float64); return 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
def std(key):
    ok = np.isfinite(key); x = np.where(ok, key, 0.); n = ok.sum(1, keepdims=True); m = x.sum(1, keepdims=True) / n
    sd = np.sqrt((((x - m) * ok) ** 2).sum(1, keepdims=True) / (n - 1)); return np.where(ok, (x - m) / sd, -np.inf), ok
def boot(d, log, B=2000, seed=0):
    u, ix = np.unique(log, return_inverse=True); S = np.bincount(ix, d); N = np.bincount(ix); w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    m = (w @ S) / (w @ N); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), np.quantile(m, .025), np.quantile(m, .975))
def auc(p, y, ok):
    out = []
    for i in range(len(p)):
        a, t = p[i][ok[i]], y[i][ok[i]] >= 0.999
        if t.all() or not t.any(): continue
        r = avg_rank(a); n1 = t.sum(); n0 = len(a) - n1; out.append((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return round(float(np.mean(out)), 3)
def rho(p, y, ok):
    out = []
    for i in range(len(p)):
        a, t = p[i][ok[i]], y[i][ok[i]]
        if len(t) < 3 or np.ptp(t) < 1e-6 or np.ptp(a) < 1e-9: continue
        out.append(np.corrcoef(avg_rank(a), avg_rank(t))[0, 1])
    return round(float(np.mean(out)), 3)
for s, tag in (("train", "train6000"), ("r2", "r2"), ("r1s0", "r1s0")):
    P = {k: v for k, v in np.load(f"{W}/pack_{s}.npz").items() if k in ("token", "key", "terms", "log", "fan", "pick", "cmd", "v0")}
    for r in ("A0", "B0"):
        f = f"{W}/infer/{r}_{tag}.npz"
        if not os.path.exists(f): print("missing", f); continue
        I = np.load(f); n = len(I["token"]); assert np.array_equal(I["token"], P["token"][:n])
        T = P["terms"][:n]; b, ok = std(P["key"][:n]); pd = pdms(T); i = np.arange(n); q = I["sub"].astype(np.float32); res = I["res"].astype(np.float64).sum(-1)
        p0, p1 = P["pick"][:n], np.where(ok, b + res, -np.inf).argmax(1); best = np.where(ok, pd, -1).max(1); g = pd[i, p1] - pd[i, p0]; log = P["log"][:n].astype(str)
        print(s, r, "scenes", n, "logs", len(set(log)), "| gain", boot(g, log), "| room", round((best - pd[i, p0]).mean(), 2), "| share of room", round(g.mean() / (best - pd[i, p0]).mean(), 3),
              "| gain alone", boot(pd[i, np.where(ok, res, -np.inf).argmax(1)] - pd[i, p0], log),
              "| AUC NC DAC TTC", auc(q[..., 0], T[..., 0], ok), auc(q[..., 1], T[..., 1], ok), auc(q[..., 2], T[..., 2], ok), "| EP rank corr", rho(q[..., 4], T[..., 4], ok), flush=True)
    F = P["fan"][:6000].astype(np.float64); L = np.linalg.norm(np.diff(F[:, :, :6], axis=2, prepend=0.0), axis=-1).sum(-1); T = P["terms"][:6000]; ok = np.isfinite(P["key"][:6000])
    print(s, "plan length to 4 s against true EP, rank corr", rho(L, T[..., 4], ok), "| share of kept plans with EP = 1:", round(float((T[..., 4][ok] >= .999).mean()), 3), "| EP of pick", round(100 * float(T[np.arange(len(T)), P["pick"][:6000], 4].mean()), 1), flush=True)
