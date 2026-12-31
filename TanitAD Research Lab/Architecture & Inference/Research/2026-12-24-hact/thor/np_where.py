"""np_where.py : card H-HACT2-21, mark 4 and an independent count. Processor only, reads the judge's stored official rows.
(1) headline again from the raw score parts with its own formula and its own draws; (2) D by kind of moment and by city; (3) where the points of Np0 and Tp0 go, scenes with score 0, the best of the 16 favourites; (4) per recording."""
import glob, json, sys
import numpy as np
H = "/home/nvidia/hact/"; W = H + "work2/"; O = W + "free/judge_Np0/"
Z = dict(np.load(W + "pack2_d.npz")); L = dict(np.load(O + "plans_d.npz")); names = L["names"].tolist(); N = len(Z["token"]); r = np.arange(N)
g = [np.load(f) for f in sorted(glob.glob(O + "s_d/part_*[0-9].npz"))]; rows = np.concatenate([q["row"] for q in g]); T = np.concatenate([q["terms"] for q in g])[np.argsort(rows)].astype(float); assert np.array_equal(np.sort(rows), r)
get = lambda n: T[r, L["at"][:, names.index(n)]]
def total(t): nc, dac, ttc, c, ep = np.moveaxis(t, -1, 0); return 100 * nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12      # NAVSIM v1.1: collision x road x weighted mean (progress 5, time to collision 5, comfort 2)
C = json.load(open(O + "choice.json"))["price"]; a, b = get("Np0|P"), get("Tp0|P"); A, B = total(a), total(b); d = A - B; log = Z["log"].astype(str); U, at = np.unique(log, return_inverse=True)
rng = np.random.default_rng(20261231)
def boot(x, m=None):
    m = np.ones(N, bool) if m is None else m; s = np.bincount(at[m], x[m], len(U)); n = np.bincount(at[m], minlength=len(U)); k = np.where(n > 0)[0]; q = k[rng.integers(0, len(k), (4000, len(k)))]; v = s[q].sum(1) / n[q].sum(1); return "%+.2f [%+.2f, %+.2f]" % (x[m].mean(), *np.percentile(v, [2.5, 97.5]))
print("prices", C); print("(1) Np0 %.3f Tp0 %.3f difference %s" % (A.mean(), B.mean(), boot(d)))
for j, k in enumerate(("NC", "DAC", "TTC", "C", "EP")): print("   ", k, "%.2f %.2f" % (100 * a[:, j].mean(), 100 * b[:, j].mean()), boot(100 * (a[:, j] - b[:, j])))
print("    score 0: %.2f %% against %.2f %%, %s" % (100 * (A == 0).mean(), 100 * (B == 0).mean(), boot(100. * ((A == 0) * 1. - (B == 0)))))
xy, ok, v = Z["log_xy"].astype(float), Z["log_ok"].astype(bool), Z["v0"].astype(float); j4 = 7                              # log_xy every half second: index 7 = 4 s
print("    grid check: median place after 4 s over speed x 4 s: %.2f" % np.median((xy[:, j4, 0] / np.maximum(4 * v, 1e-6))[(v > 5) & ok[:, j4]]))
dev = np.linalg.norm(xy[:, j4] - np.stack([4 * v, 0 * v], 1), axis=1); go = np.linalg.norm(xy[:, j4], axis=1); still = (v < .5) & (go < 2); kind = np.where(still | (dev < 1), "C", np.where(dev < 3, "B", "A")); kind[~ok[:, j4]] = "?"
print("(2) by kind of moment, form P")
for k, w in (("A", "turning or changing speed, over 3 m off keeping on"), ("B", "1 to 3 m"), ("C", "keeping on or standing"), ("?", "path unknown")):
    m = kind == k
    if m.any(): print("    %s %-52s %5d scenes: Np0 %.2f Tp0 %.2f, %s; progress %s; collision %s; road %s; to collision %s" % (k, w, m.sum(), A[m].mean(), B[m].mean(), boot(d, m), boot(100 * (a[:, 4] - b[:, 4]), m), boot(100 * (a[:, 0] - b[:, 0]), m), boot(100 * (a[:, 1] - b[:, 1]), m), boot(100 * (a[:, 2] - b[:, 2]), m)))
for c in np.unique(Z["city"].astype(str)): m = Z["city"].astype(str) == c; print("    %-26s %5d scenes, %2d recordings: %.2f %.2f, %s" % (c, m.sum(), len(set(log[m])), A[m].mean(), B[m].mean(), boot(d, m)))
out = Z["city"].astype(str) != "us-nv-las-vegas-strip"; print("    outside Las Vegas %d scenes, %d recordings: %s" % (out.sum(), len(set(log[out])), boot(d, out)))
print("(3) where the points go: points lost to each cause (first cause counts: collision, road, then the weighted rest)")
for n, t, S in (("Np0", a, A), ("Tp0", b, B)):
    nc, dac, ttc, c, ep = t.T; z0 = nc * dac; print("    %s lost %.2f = collision %.2f, road %.2f, time to collision %.2f, progress %.2f, comfort %.2f" % (n, 100 - S.mean(), 100 * (1 - nc).mean(), 100 * (nc * (1 - dac)).mean(), 100 * (z0 * 5 * (1 - ttc) / 12).mean(), 100 * (z0 * 5 * (1 - ep) / 12).mean(), 100 * (z0 * 2 * (1 - c) / 12).mean()))
F = {n: total(np.stack([get(f"{n}|fav{j}") for j in range(16)], 1)) for n in ("Np0", "Tp0")}
for n, f in F.items(): print("    %s: its first of 16 %.2f, best of its 16 favourites %.2f, best of 4 %.2f; all 16 at 0 in %.2f %% of scenes" % (n, f[:, 0].mean(), f.max(1).mean(), f[:, :4].max(1).mean(), 100 * (f.max(1) == 0).mean()))
both = np.maximum(A, B); print("    the better of the two picks in every scene: %.2f; both 0 in %d scenes, only Np0 %d, only Tp0 %d" % (both.mean(), ((A == 0) & (B == 0)).sum(), ((A == 0) & (B > 0)).sum(), ((A > 0) & (B == 0)).sum()))
n = np.bincount(at); m = np.bincount(at, d) / n; print("(4) recordings: Np0 better in %d, worse in %d, same in %d of %d; the five heaviest: %s" % ((m > 0.005).sum(), (m < -0.005).sum(), (abs(m) <= .005).sum(), len(U), "; ".join("%s %d scenes %+.2f" % (U[i][-28:], n[i], m[i]) for i in np.argsort(-abs(m * n))[:5])))
json.dump({"kind": {k: int((kind == k).sum()) for k in "ABC?"}, "d": d.round(3).tolist()}, open(H + "ug/np_where.json", "w"))
