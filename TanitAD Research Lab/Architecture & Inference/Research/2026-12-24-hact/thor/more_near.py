"""near.py: would more moments of the same recordings help? D: distance to the nearest scene trained on (same direction of travel) for the small set (25,163) and the full one (82,977), and what the full set brought where that distance shrank and where it did not; and how it would shrink with the 144,000 further moments outside Las Vegas. Stored picks, lists. Exploratory."""
import sys, glob, os
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from collections import defaultdict
a = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{H}/sim/phys/cm?.npy"))]); at = dict(zip(a["token"].tolist(), range(len(a)))); xy = np.stack([a["x"], a["y"]], 1)
hd = np.full(len(a), np.nan); same = a["log"][1:] == a["log"][:-1]; d = xy[1:] - xy[:-1]; far = np.hypot(*d.T) > .3; ang = np.arctan2(d[:, 1], d[:, 0]); last = np.nan
for i in range(len(a) - 1):                                                    # direction of travel; a standing car keeps the last one
    if i == 0 or not same[i - 1]: last = np.nan
    if same[i] and far[i]: last = ang[i]
    hd[i] = last
tk = lambda s: np.array([at[t] for t in np.load(f"{H}/work2/pack2_{s}.npz")["token"].astype(str)])
z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; D, tr, x = tk("d"), tk("train"), tk("x"); log, city = P["log"].astype(str), z["city"].astype(str)
hl = set(log.tolist()) | set(np.load(f"{H}/work2/pack2_r1s0.npz")["log"].astype(str).tolist()); drv = {l[:27] for l in hl}; used = np.zeros(len(a), bool); used[tr] = used[x] = True; new = np.flatnonzero(a["full"] & ~used & ~np.isin(a["log"], sorted(hl)) & (a["city"] != "us-nv-las-vegas-strip") & ~np.isin(np.array([l[:27] for l in a["log"]]), sorted(drv)))
def near(p, q, c=60.0):
    g = defaultdict(list)
    for i in q: g[(int(xy[i, 0] // c), int(xy[i, 1] // c), a["city"][i])].append(i)
    G = {k: np.array(v) for k, v in g.items()}; r = np.full(len(p), 60.0)
    for n, i in enumerate(p):
        k = (int(xy[i, 0] // c), int(xy[i, 1] // c), a["city"][i]); w = [G[(k[0] + u, k[1] + v, k[2])] for u in (-1, 0, 1) for v in (-1, 0, 1) if (k[0] + u, k[1] + v, k[2]) in G]
        if not w: continue
        w = np.concatenate(w); dh = np.abs((hd[w] - hd[i] + np.pi) % (2 * np.pi) - np.pi); w = w[~(dh > .6)]
        if len(w): r[n] = min(60.0, np.hypot(*(xy[w] - xy[i]).T).min())
    return r
n0, n1, n2 = near(D, tr), near(D, np.concatenate([tr, x])), near(D, np.concatenate([tr, x, new])); val = lambda n: R2.values(P, R1.pick(P["key"], np.load(f"{H}/work2/infer/{n}_d.npz")["res"]))["PDMS"]; Ma, Mf, Bf, Tf, pl = val("Ma0"), val("Mf0"), val("Bf0"), val("Tf0"), R2.values(P, R1.pick(P["key"], None))["PDMS"]; f = lambda v, m: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(v[m], log[m])) if m.sum() > 50 and len(set(log[m])) > 5 else "%+.2f (few)" % (v[m].mean() if m.any() else 0)
B = ((0, 2), (2, 5), (5, 20), (20, 61)); print("further moments counted here:", len(new)); 
print("Bf0 minus the small set's Ma0, by the nearest trained scene BEFORE (rows) and AFTER (columns)")
for lo, hi in B:
    r = (n0 >= lo) & (n0 < hi); print("  before %2d-%2d m, %4d scenes, Ma0 %.2f:" % (lo, hi, r.sum(), Ma[r].mean()), " | ".join("after %d-%d: %d, %s" % (u, v, (r & (n1 >= u) & (n1 < v)).sum(), f(Bf - Ma, r & (n1 >= u) & (n1 < v))) for u, v in B if (r & (n1 >= u) & (n1 < v)).any()))
print("Bf0 by the nearest trained scene now:", " | ".join("%d-%d m: %d scenes, %.2f, over the planner %s" % (lo, hi, ((n1 >= lo) & (n1 < hi)).sum(), Bf[(n1 >= lo) & (n1 < hi)].mean(), f(Bf - pl, (n1 >= lo) & (n1 < hi))) for lo, hi in B))
for c in sorted(set(city)):
    m = city == c; print("  %-28s over 2 m from a trained scene: small set %.0f %%, full set %.0f %%, with the further moments %.0f %% | over 5 m: %.0f, %.0f, %.0f %%" % (c, *(100 * (q[m] >= 2).mean() for q in (n0, n1, n2)), *(100 * (q[m] >= 5).mean() for q in (n0, n1, n2))))
