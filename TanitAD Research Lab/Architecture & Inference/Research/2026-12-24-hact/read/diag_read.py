"""EXPLORATORY diagnostics of the finished HAct read. Post hoc: decides nothing, chooses levers for a new card."""
import sys, numpy as np, json
W = "/home/nvidia/hact/work"
P = {s: dict(np.load(f"{W}/pack_{s}.npz")) for s in ("r1s0", "r1s1", "r2")}
def pdms(t): t = np.asarray(t, np.float64); return 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
def std(key):
    ok = np.isfinite(key); x = np.where(ok, key, 0.); n = ok.sum(1, keepdims=True); m = x.sum(1, keepdims=True) / n
    sd = np.sqrt((((x - m) * ok) ** 2).sum(1, keepdims=True) / (n - 1)); return np.where(ok, (x - m) / sd, -np.inf), ok
I = {(r, s): dict(np.load(f"{W}/infer/{r}_{s}.npz")) for r in ("A0", "A1", "B0", "B1", "X0") for s in P}
D = {}
for s in P:
    b, ok = std(P[s]["key"]); pd = pdms(P[s]["terms"]); D[s] = (b, ok, pd, np.arange(len(pd)), P[s]["log"].astype(str))
def boot(d, log, B=2000, seed=0):
    u, ix = np.unique(log, return_inverse=True); S = np.bincount(ix, d); N = np.bincount(ix); w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    m = (w @ S) / (w @ N); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), np.quantile(m, .025), np.quantile(m, .975))
def val(f, s):
    b, ok, pd, i, _ = D[s]; q = np.where(ok, f(s), -np.inf); return pd[i, q.argmax(1)]
def show(name, f):
    base1 = (val(lambda s: D[s][0], "r1s0") + val(lambda s: D[s][0], "r1s1")) / 2; base2 = val(lambda s: D[s][0], "r2")
    v1 = (val(f, "r1s0") + val(f, "r1s1")) / 2; v2 = val(f, "r2")
    print(name.ljust(44), "R1", boot(v1 - base1, D["r1s0"][4]), "| R2", boot(v2 - base2, D["r2"][4]), flush=True)
res = lambda runs, s: np.mean([I[r, s]["res"].astype(np.float64).sum(-1) for r in runs], 0)
def sub(runs, s): return np.mean([I[r, s]["sub"].astype(np.float64) for r in runs], 0)
print("== residual size", {r: [round(float(np.abs(I[r, "r2"]["res"][..., j]).max()), 3) for j in range(3)] for r in ("A0", "A1", "B0", "B1")}, "std of summed residual inside a scene", {r: round(float(np.nanmean(np.where(D["r2"][1], res([r], "r2"), np.nan).std(1) if False else np.nanstd(np.where(D["r2"][1], res([r], "r2"), np.nan), 1))), 3) for r in ("A0", "B0")})
print("== strength of the residual")
for fam in ("A", "B"):
    for w in (0.5, 1, 2, 4, 8, 1e6):
        show(f"{fam} seeds averaged in the score, x{w:g}", lambda s, w=w, fam=fam: D[s][0] / (1 if w < 1e5 else 1e6) + (w if w < 1e5 else 1) * res([fam + "0", fam + "1"], s))
show("A+B four models averaged, x1", lambda s: D[s][0] + res(["A0", "A1", "B0", "B1"], s))
show("A+B four models averaged, x2", lambda s: D[s][0] + 2 * res(["A0", "A1", "B0", "B1"], s))
print("== pick by the predicted sub-scores (expected PDMS), alone and beside the base")
for runs in (["A0"], ["A0", "A1"], ["B0", "B1"], ["A0", "A1", "B0", "B1"]):
    show("+".join(runs) + " predicted PDMS only", lambda s, runs=runs: pdms(sub(runs, s)))
    for c in (0.1, 0.3):
        show("+".join(runs) + f" base + predicted PDMS x{c}", lambda s, runs=runs, c=c: D[s][0] + c * pdms(sub(runs, s)))
print("== how well plans of one scene are told apart (AUC inside a scene; mean over scenes that hold both kinds; EP: rank correlation)")
from numpy import argsort
def auc(p, y, ok):
    out = []
    for i in range(len(p)):
        o = ok[i]; a, t = p[i][o], y[i][o] >= 0.999
        if t.all() or not t.any(): continue
        r = np.empty(len(a)); r[argsort(a, kind="stable")] = np.arange(1, len(a) + 1)
        n1 = t.sum(); n0 = len(a) - n1; out.append((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return round(float(np.mean(out)), 3), len(out)
def rho(p, y, ok):
    out = []
    for i in range(len(p)):
        a, t = p[i][ok[i]], y[i][ok[i]]
        if np.ptp(t) < 1e-6: continue
        ra, rt = argsort(argsort(a)), argsort(argsort(t)); out.append(np.corrcoef(ra, rt)[0, 1])
    return round(float(np.mean(out)), 3), len(out)
for s in ("r1s0", "r2"):
    b, ok, pd, i, _ = D[s]; T = P[s]["terms"]
    for r in ("A0", "B0"):
        q = I[r, s]["sub"].astype(np.float32); print(s, r, {n: auc(q[..., j], T[..., j], ok) for n, j in (("NC", 0), ("DAC", 1), ("TTC", 2))}, "EP", rho(q[..., 4], T[..., 4], ok))
    print(s, "base key as DAC/NC/TTC ranker", {n: auc(np.where(ok, b, 0), T[..., j], ok) for n, j in (("NC", 0), ("DAC", 1), ("TTC", 2))}, "EP", rho(np.where(ok, b, 0), T[..., 4], ok))
print("== where the points are lost after the pick (A, seed 0 and base)")
for s in ("r1s0", "r2"):
    b, ok, pd, i, _ = D[s]; T = P[s]["terms"]; best = np.where(ok, pd, -1).max(1)
    for name, q in (("base", b), ("A0", b + res(["A0"], s))):
        p = np.where(ok, q, -np.inf).argmax(1); g = best - pd[i, p]; t = T[i, p]
        zero = pd[i, p] < 1e-9; ttc = ~zero & (t[:, 2] < .999); nc = ~zero & ~ttc & (t[:, 0] < .999); ep = ~zero & ~ttc & ~nc
        print(s, name, "loss", round(g.mean(), 2), "= off-road or crash (score 0)", round((g * zero).sum() / len(g), 2), "| TTC", round((g * ttc).sum() / len(g), 2), "| half NC", round((g * nc).sum() / len(g), 2), "| progress only", round((g * ep).sum() / len(g), 2), "| zero share", round(zero.mean(), 4), "of these no plan better", round((best[zero] < 1e-9).mean() if zero.any() else 0, 3))
    p0, p1 = P[s]["pick"], np.where(ok, b + res(["A0"], s), -np.inf).argmax(1); z0, z1 = pd[i, p0] < 1e-9, pd[i, p1] < 1e-9
    print(s, "zeros repaired by A0", int((z0 & ~z1).sum()), "new zeros", int((~z0 & z1).sum()), "kept", int((z0 & z1).sum()))
