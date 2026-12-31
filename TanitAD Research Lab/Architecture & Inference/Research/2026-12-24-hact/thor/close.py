"""close.py ARM ... : which road users an arm's picked plans come too close to (true TTC verdict), when, and what the arm believed; D and R1, PL seed 0 beside. Reading only."""
import sys, collections
import numpy as np
sys.path[:0] = ["/home/nvidia/hact/tree_beb3523bfc70/stack/scripts", "/home/nvidia/hact/tree_beb3523bfc70/stack"]
import hact_read as R1
H = "/home/nvidia/hact"; TG = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6.])
def who(z, i, xy, tf):
    t = min(tf * .1, 6.0); P = np.vstack([[0, 0], xy]); e = np.array([np.interp(t, TG, P[:, k]) for k in (0, 1)]); a, b = [np.array([np.interp(s, TG, P[:, k]) for k in (0, 1)]) for s in (max(t - .5, 0), min(t + .5, 6))]
    h = np.arctan2(*(b - a)[::-1]) if np.hypot(*(b - a)) > .3 else 0.; j = min(int(round(t / .5)), z["box"].shape[2] - 1); best = None
    for q in np.flatnonzero(z["box_ok"][i, :, j]):
        x, y, th, L, W = z["box"][i, q, j].astype(float); dx, dy = x - e[0], y - e[1]; f, l = np.cos(h) * dx + np.sin(h) * dy, -np.sin(h) * dx + np.cos(h) * dy
        gap = max(abs(f) - 2.5 - L / 2, 0) + 1.5 * max(abs(l) - 1.1 - W / 2, 0)
        k = [m for m in (j - 1, j + 1) if 0 <= m < z["box"].shape[2] and z["box_ok"][i, q, m]]
        v = np.hypot(*(z["box"][i, q, k[-1], :2].astype(float) - z["box"][i, q, j, :2].astype(float))) / .5 if k else np.nan
        if best is None or gap < best[0]: best = (gap, np.cos(th - h), v, int(z["kind"][i, q]), f, l)
    if best is None: return "none seen"
    g, c, v, kd, f, l = best
    if kd != 0: return "person or bicycle" if kd == 1 else "object"
    if v < .5: return "standing car " + ("ahead" if f > 0 and abs(l) < 2 else "beside")
    return "car " + ("same way, ahead" if c > .7 and f > 0 and abs(l) < 2 else "same way, beside" if c > .7 else "oncoming" if c < -.7 else "crossing")
for s in ("d", "r1s0"):
    f = np.load(f"{H}/work2/pack2_{s}.npz"); z = {k: f[k] for k in ("box", "box_ok", "kind", "fan", "t_fail", "terms", "key", "v0")}; n = np.arange(len(z["key"]))
    print("\n==", s, len(n), "kinds", np.bincount(z["kind"][z["box_ok"].any(-1)]).tolist())
    for a in ["PL0"] + sys.argv[1:]:
        q = np.load(f"{H}/work2/infer/{a}_{s}.npz"); p = R1.pick(z["key"], q["res"]); bad = np.flatnonzero(z["terms"][n, p, 2] < 1); tf = z["t_fail"][n, p, 2]
        c = collections.Counter(who(z, i, z["fan"][i, p[i]].astype(float), tf[i]) for i in bad); tb = np.histogram(tf[bad] * .1, [0, 1, 2, 3, 4.1])[0]; r = 100 / len(n)
        u = q["sub"][n, p, 2][bad] if "sub" in q.files else None; other = (z["terms"][:, :, 2] >= 1).any(1)[bad].mean()
        print("%-4s too close %.2f %% | first at 0-1 s %.2f, 1-2 %.2f, 2-3 %.2f, 3-4 %.2f | also hit %.2f | a plan that keeps away exists in %.0f %% |" % (a, len(bad) * r, *(tb * r), (z["terms"][n, p, 0][bad] < 1).sum() * r, 100 * other), ", ".join("%s %.2f" % (k, v * r) for k, v in c.most_common()), "" if u is None else "| own chance of keeping away in these: middle %.2f, below 0.9 in %.0f %%" % (np.median(u), 100 * (u < .9).mean()))
