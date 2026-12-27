"""heart.py : two other readings of 'Xf0 gains on held-back simulated scenes, not on D'. EXPLORATORY, stored picks only.
(H) by heart: the gain sits in held-back scenes close in time to a simulated scene that was trained on. Expected if so: gain falls clearly with the distance in time; if not: about the same everywhere.
(B) behaviour: simulated road users move by a rule, not like people. Read: how far a road user is after 1, 2, 4 s from where its speed would take it, simulated against D, moving users within 40 m."""
import sys
import numpy as np
sys.argv = ["x"]; import sim_likeness as Q
S = Q.load("heldx"); z = np.load(Q.W + "pack2_heldx.npz"); e = np.load(Q.W + "pack2_e.npz"); d = S["q"]["Xf0"]["PDMS"] - S["q"]["Bf0"]["PDMS"]; tt = S["q"]["Xf0"]["TTC"] - S["q"]["Bf0"]["TTC"]; da = S["q"]["Xf0"]["DAC"] - S["q"]["Bf0"]["DAC"]
dv = lambda L: np.array(["_".join(x.split("_")[:2]) for x in L.astype(str)]); a, b = dv(z["log"]), dv(e["log"]); gap = np.full(len(d), np.inf)
for g in set(a):
    t = np.sort(e["t_us"][b == g] / 1e6); i = a == g; q = z["t_us"][i] / 1e6
    if len(t): k = np.clip(np.searchsorted(t, q), 1, len(t) - 1) if len(t) > 1 else np.zeros(len(q), int); gap[i] = np.minimum(abs(t[k] - q), abs(t[k - 1] - q)) if len(t) > 1 else abs(t[0] - q)
print("time to the nearest trained simulated scene of the same drive, s: 10/50/90 %%: %.1f %.1f %.1f" % tuple(np.percentile(gap, [10, 50, 90])))
for lo, hi in ((0, 1), (1, 5), (5, 15), (15, 60), (60, 300), (300, np.inf)):
    w = (gap >= lo) & (gap < hi)
    if w.sum() > 15: o = np.ones(w.sum()); print("  %5g to %5g s: %4d scenes, %3d drives | Bf0 %.1f | PDMS %s | distance kept %s | on the road %s" % (lo, hi, w.sum(), len(set(a[w])), S["q"]["Bf0"]["PDMS"][w].mean(), Q.f(Q.wb(d[w], o, a[w])), Q.f(Q.wb(tt[w], o, a[w])), Q.f(Q.wb(da[w], o, a[w]))))
dt = [1, 2, 4, 8]; print("road users moving faster than 1 m/s now, within 40 m: how far from where a constant speed takes them")
for s in ("heldx", "e", "d", "r1s0"):
    q = np.load(Q.W + f"pack2_{s}.npz"); n = min(len(q["v0"]), 6000); B = q["box"][:n].astype(np.float32); ok = q["box_ok"][:n]; k = q["kind"][:n]; near = np.linalg.norm(np.nan_to_num(B[:, :, 0, :2], nan=1e3), axis=-1) < 40
    for kd in (0, 1, 2):
        w = near & ok[:, :, :9].all(-1) & (k == kd)
        if w.sum() < 50: print("  %-6s kind %d: %d users only" % (s, kd, w.sum())); continue
        b = B[w][:, :9, :2]; v = (b[:, 1] - b[:, 0]) / .5; sp = np.linalg.norm(v, axis=-1); m = sp > 1; h = v[m] / sp[m, None]; r = b[m]; out = []
        for t in dt: e = r[:, t] - r[:, 0] - v[m] * .5 * t; al, ac = (e * h).sum(-1), np.abs(e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0]); out.append("%g s along %.2f (mean %+.2f) across %.2f" % (t / 2, np.abs(al).mean(), al.mean(), ac.mean()))
        s4 = np.linalg.norm(r[:, 8] - r[:, 7], axis=-1) / .5; print("  %-6s kind %d: %6d users, %4.1f %% moving, speed %.1f now %.1f after 4 s | %s" % (s, kd, w.sum(), 100 * m.mean(), sp[m].mean(), s4.mean(), " | ".join(out)))
        st = ~m; mv = np.linalg.norm(b[st][:, 8] - b[st][:, 0], axis=-1); print("         standing now: %.1f %% have moved more than 1 m after 4 s" % (100 * (mv > 1).mean()))
