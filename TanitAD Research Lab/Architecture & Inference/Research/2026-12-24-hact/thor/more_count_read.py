import os, glob
import numpy as np
from collections import Counter
H = "/home/nvidia/hact"; MC = os.environ["MC"]; a = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{H}/sim/phys/cm?.npy"))]); nav = set()
for f in glob.glob(f"{MC}/metadata/*.csv"): nav |= {l.split("/")[-2] for l in open(f).read().split("\n")[1:] if l.strip()}
used = set(); hold = set()
for s in ("train", "x"): used |= set(np.load(f"{H}/work2/pack2_{s}.npz")["token"].astype(str).tolist())
hl = set(np.load(f"{H}/work2/pack2_d.npz")["log"].astype(str).tolist()) | set(np.load(f"{H}/work2/pack2_r1s0.npz")["log"].astype(str).tolist()); isn = np.isin(a["token"], sorted(nav)); us = np.isin(a["token"], sorted(used)); hd = np.isin(a["log"], sorted(hl)); new = a["full"] & ~isn & ~hd
print("recordings", len(set(a["log"])), "moments", len(a), "| in the official training list", isn.sum(), "| we train on", us.sum(), "| whole (1.5 s before, 4 s after), not in the list, not in the drives held back", new.sum()); print("  logs not in the list at all:", len(set(a["log"][new]) - set(a["log"][isn])))
from math import inf
def near(p, q, c=50.0):
    from collections import defaultdict
    g = defaultdict(list)
    for i, (x, y) in enumerate(q): g[(int(x // c), int(y // c))].append(i)
    G = {k: q[v] for k, v in g.items()}; r = np.full(len(p), 99.0)
    for i, (x, y) in enumerate(p):
        k = (int(x // c), int(y // c)); z = [G[(k[0] + u, k[1] + v)] for u in (-1, 0, 1) for v in (-1, 0, 1) if (k[0] + u, k[1] + v) in G]
        if z: r[i] = min(99.0, np.sqrt(((np.concatenate(z) - (x, y)) ** 2).sum(1).min()))
    return r
for c in sorted(set(a["city"][new])):
    m, u = new & (a["city"] == c), us & (a["city"] == c); xy = np.stack([a["x"], a["y"]], 1); j = np.flatnonzero(m); j = j[np.random.default_rng(0).permutation(len(j))[:4000]]; d = near(xy[j], xy[u]) if u.sum() else np.full(len(j), 99.); v = a["v"][m]
    print("  %-28s new %6d (we train on %5d; %d logs) | from the nearest scene we train on: under 2 m %.0f %%, 2-10 m %.0f %%, over 10 m %.0f %% | standing (<0.5 m/s) %.0f %%, over 5 m/s %.0f %%" % (c, m.sum(), u.sum(), len(set(a["log"][m])), 100 * (d < 2).mean(), 100 * ((d >= 2) & (d < 10)).mean(), 100 * (d >= 10).mean(), 100 * (v < .5).mean(), 100 * (v > 5).mean()))
