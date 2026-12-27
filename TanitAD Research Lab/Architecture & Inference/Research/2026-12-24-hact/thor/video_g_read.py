"""Goals and the goal swap on two scenes of every test recording. Intervals: recordings drawn again, 2,000 times."""
import numpy as np
O = "/home/nvidia/hact/video/g/"; Z = {w: np.load(O + "swap_%s.npz" % w) for w in ("none", "S", "T", "O")}; p = np.load(O + "pack.npz"); a = Z["none"]["out"]; r = a[:, 0].astype(int); fz = np.load(O + "far.npz"); assert np.array_equal(fz["token"], p["token"]); L, v0, logs = fz["xy"][r], p["v0"][r], p["log"][r]; u = np.unique(logs); g = np.random.default_rng(0); at = {l: np.flatnonzero(logs == l) for l in u}; draw = [np.concatenate([at[l] for l in g.choice(u, len(u))]) for _ in range(2000)]
ci = lambda x: "%.2f [%.2f, %.2f]" % (x.mean(), *np.percentile([x[i].mean() for i in draw], [2.5, 97.5])); N = {"O": 5, "T": 8, "S": 11}; print("scenes", len(r), "recordings", len(u), "| score of the picks", ci(Z["none"]["pd"]))
for lv, j in (("S", 11), ("T", 7), ("O", 3)):
    q, t, d = a[:, N[lv]:N[lv] + 3], (j + 1) / 2, L[:, j]; e = np.hypot(*(q[:, :2] - d).T); b = np.hypot(v0 * t - d[:, 0], d[:, 1]); vt = np.hypot(*(L[:, j] - L[:, j - 1]).T) / .5; s = abs(d[:, 1]) > 2
    print("%s goal at %d s: off by %s m, median %.2f | straight on at the present speed %s m | driven %.1f m | speed off by %s, present speed %s m/s | side right %d of %d turns" % (lv, t, ci(e), np.median(e), ci(b), np.hypot(*d.T).mean(), ci(abs(q[:, 2] - vt)), ci(abs(v0 - vt)), (np.sign(q[s, 1]) == np.sign(d[s, 1])).sum(), s.sum()))
for w in "STO":
    b = Z[w]["out"]; assert np.array_equal(a[:, 0], b[:, 0]); d = b - a; x = d[:, N[w]]; o = "foreign %s goal (moved %.1f m on average): " % (w, abs(x).mean()); f = lambda y: "%.2f [%.2f, %.2f]" % ((x * y).sum() / (x * x).sum(), *np.percentile([(x[i] * y[i]).sum() / (x[i] ** 2).sum() for i in draw], [2.5, 97.5]))
    for lo in {"S": "TO", "T": "O", "O": ""}[w]: o += "%s goal follows by %s | " % (lo, f(d[:, N[lo]]))
    q = Z[w]["pd"] - Z["none"]["pd"]; print(o + "length of the pick follows by %s | other pick in %.0f %% | score %s" % (f(d[:, 4]), 100 * (a[:, 1] != b[:, 1]).mean(), ci(q)))
