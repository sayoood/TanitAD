"""prog2.py ARM ...: exploratory, stored picks on D only. Why a shorter plan is picked although a longer one was safe: which belief speaks against the longer one, and are those beliefs right for longer plans?"""
import sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_1b5ed2857ee7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); n = np.arange(len(t))
true = np.stack([t[..., 1], t[..., 0], t[..., 2], P["ddc"], t[..., 4]], -1); ref = z["ref"].astype(np.float64); tp = z["prog"].astype(np.float64); v0 = z["v0"]
bad = fin & (t[..., 0] * t[..., 1] == 0); print("EP of plans that collide or leave the road: share 0:", float((t[..., 4][bad] == 0).mean()), "of", int(bad.sum()))
N = ["road", "collision", "distance", "direction", "progress"]
def rule(u, base=True):
    dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0)
    return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + base * .05 * k0, -1e9)
mt = np.maximum(tp, ref[:, None]); ep1 = np.where(mt > 5, np.maximum(tp, 0) / np.maximum(mt, 1e-9), 1.0)      # progress without the zeros of the unsafe
U = np.where(fin, t[..., 0] * t[..., 1] * (5 * t[..., 2] + 5 * t[..., 4] + 2 * t[..., 3]) / 12, -1)
f = lambda d: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(d, log))
for a in sys.argv[1:]:
    q = np.load(f"{H}/work2/infer/{a}_d.npz"); u = q["sub"].astype(np.float64); s = rule(u); p = s.argmax(1); b = R2.values(P, p); print(f"== {a} {b['PDMS'].mean():.2f} EP {b['EP'].mean():.2f}")
    for nm, ks in (("progress (no zeros)", [4]), ("distance", [2]), ("collision", [1]), ("road", [0]), ("collision, distance", [1, 2]), ("collision, distance, road", [0, 1, 2]), ("all", [0, 1, 2, 3, 4])):
        v = u.copy(); T = true.copy(); T[..., 4] = ep1; v[..., ks] = T[..., ks]; r = R2.values(P, rule(v).argmax(1)); print(f"   truth about {nm}: PDMS {r['PDMS'].mean():.2f} {f(r['PDMS'] - b['PDMS'])} | EP {r['EP'].mean():.2f} {f(r['EP'] - b['EP'])} TTC {r['TTC'].mean():.2f}")
    best = np.where(U >= U.max(1, keepdims=True) - 1e-3, s, -1e9).argmax(1); w = (U[n, p] > 0) & (t[n, p, 2] == 1) & (t[n, p, 4] < .95) & (U[n, best] - U[n, p] > .02)
    print(f"   safe but slow picks: {100 * w.mean():.1f} % of scenes, {100 * (U[n, best] - U[n, p])[w].sum() / len(w):.2f} points; picked EP {100 * t[n, p, 4][w].mean():.1f}, best plan's {100 * t[n, best, 4][w].mean():.1f}, best is longer by {(tp[n, best] - tp[n, p])[w].mean():.1f} m")
    print("   belief there, pick -> best plan: " + " | ".join(f"{N[k]} {u[n, p, k][w].mean():.3f} -> {u[n, best, k][w].mean():.3f}" for k in range(5)) + f" | off command {P['off_cmd'][n, p][w].mean():.3f} -> {P['off_cmd'][n, best][w].mean():.3f} | planner key {k0[n, p][w].mean():.2f} -> {k0[n, best][w].mean():.2f}")
    print("   the best plan would have won if, for it alone, this belief were as good as the pick's: " + " | ".join("%s %.0f %%" % (N[k], 100 * (rule(np.concatenate([np.where((np.arange(149) == best[:, None])[..., None], np.where(np.arange(5) == k, np.maximum(u, u[n, p][:, None]), u), u)], 0)).argmax(1) == best)[w].mean()) for k in range(5)))
    d = tp - tp[n, p][:, None]
    for lo, hi in ((-20, -5), (-5, -1), (-1, 1), (1, 3), (3, 6), (6, 12), (12, 30)):
        m = fin & (d >= lo) & (d < hi) & (u[..., 0] * u[..., 1] > .5); print(f"   plans {lo:+d} to {hi:+d} m of the pick ({m.sum()}): " + " | ".join(f"{N[k]} believed {u[..., k][m].mean():.3f} true {true[..., k][m].mean():.3f}" for k in (0, 1, 2)) + f" | value believed {(u[..., 0] * u[..., 1] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12)[m].mean():.3f} true {U[m].mean():.3f}")
