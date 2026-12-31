"""margin.py ARM[+ARM...] ... : how narrowly do the picks fail? For every pick that breaks a rule on D: the distance (mean over the first 4 s, metres, split into along and across) to the nearest plan that keeps it, and what the arm believed of both. Reading only, exploratory."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1
z = np.load(f"{H}/work2/pack2_d.npz"); T = z["terms"].astype(np.float64); fan = z["fan"].astype(np.float64); fin = np.isfinite(z["key"]); k0 = np.where(fin, R1.std64(z["key"]), 0); n = np.arange(len(fin)); print("fan", fan.shape, "t of points 0.5 s? first 8 -> 4 s")
C = {"NC": (0, 1), "DAC": (1, 0), "TTC": (2, 2)}   # column in terms, column in sub
j4 = 6 if fan.shape[2] == 8 else 8
for c in sys.argv[1:]:
    u = np.mean([np.load(f"{H}/work2/infer/{a}_d.npz")["sub"].astype(np.float64) for a in c.split("+")], 0)
    q = np.where(fin, u[..., 1] * u[..., 0] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * z["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9); p = q.argmax(1)
    for nm, (ct, cs) in C.items():
        bad = np.flatnonzero(T[n, p, ct] < 1); R = []
        for i in bad:
            ok = np.flatnonzero(fin[i] & (T[i, :, ct] >= 1))
            if not len(ok): R.append((np.nan,) * 6); continue
            d = fan[i, ok][:, :j4] - fan[i, p[i]][None, :j4]; v = np.gradient(np.vstack([[0, 0], fan[i, p[i]][:j4]]), axis=0)[1:]; s = np.hypot(*v.T); e = v / np.maximum(s, 1e-3)[:, None]; e[s < .05] = (1, 0)
            al, ac = (d * e).sum(-1), d[..., 0] * -e[:, 1] + d[..., 1] * e[:, 0]; m = np.hypot(al, ac).mean(1); b = m.argmin(); a = ok[b]
            R.append((m[b], np.abs(al[b]).mean(), np.abs(ac[b]).mean(), u[i, p[i], cs], u[i, a, cs], fan[i, p[i], j4 - 1, 0]))
        R = np.array(R); f = lambda x: "%.2f/%.2f/%.2f" % tuple(np.nanpercentile(x, (25, 50, 75)))
        print("%-10s %-4s broken by %.2f %% of picks (%d) | nearest plan that keeps it: %s m away (quartiles), along %s, across %s | believed for the pick %s, for that plan %s | nearer than 0.5 m: %.0f %%, than 1 m: %.0f %%" % (c, nm, 100 * len(bad) / len(n), len(bad), f(R[:, 0]), f(R[:, 1]), f(R[:, 2]), f(R[:, 3]), f(R[:, 4]), 100 * np.nanmean(R[:, 0] < .5), 100 * np.nanmean(R[:, 0] < 1)))
