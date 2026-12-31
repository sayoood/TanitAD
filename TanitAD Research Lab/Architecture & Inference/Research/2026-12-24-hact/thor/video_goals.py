"""How good are the goals of the three levels? 334 moments of the film: strategic at 6 s, tactical at 4 s, operative at 2 s, against where the recorded driver really was; beside it: keeping the present speed straight on, and keeping speed and turning rate."""
import numpy as np, vid as V
z = np.load("pack.npz"); ix = {t: i for i, t in enumerate(z["token"].astype(str))}
R = {q: [] for q in "STO"}
for ci, c in enumerate(V.C):
    for m in c["m"]:
        for i, lv, j in ((2, "S", 11), (1, "T", 7), (0, "O", 3)):
            L, ok = m["log_xy"], m["log_ok"]
            if len(L) <= j or not ok[: j + 1].all(): continue
            t = (j + 1) / 2; g = m["goal"][i]; a = L[j]; vt = np.linalg.norm(L[j] - L[j - 1]) / .5; v0 = m["v0"]; R[lv].append((np.linalg.norm(g[:2] - a), np.linalg.norm([v0 * t - a[0], a[1]]), abs(g[2] - vt), abs(v0 - vt), g[1], a[1], 1 / (1 + np.exp(-g[3])), vt < .5, ci, np.linalg.norm(a), m["cmd"]))
print("level  moments | place off by: mean, median | present speed straight on | speed off by, present speed | driven metres | goes left/right > 2 m: right side | stop said right")
for lv, r in R.items():
    if not r: print(lv, "no future that long"); continue
    r = np.array(r, float); s = abs(r[:, 5]) > 2; st = (r[:, 6] > .5) == (r[:, 7] > 0)
    print("%s %5d | %.2f %.2f m | %.2f m | %.2f, %.2f m/s | %.1f | %s | %.0f %% (stops %d, seen %d)" % (lv, len(r), r[:, 0].mean(), np.median(r[:, 0]), r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean(), r[:, 9].mean(), "%d of %d" % ((np.sign(r[s, 4]) == np.sign(r[s, 5])).sum(), s.sum()), 100 * st.mean(), r[:, 7].sum(), ((r[:, 6] > .5) & (r[:, 7] > 0)).sum()))
