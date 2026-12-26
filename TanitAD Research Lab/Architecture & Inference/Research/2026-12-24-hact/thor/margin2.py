"""margin2.py ARM[+ARM...] ... : control for margin.py. Distance from the pick to the nearest OTHER plan of any kind, in scenes where the pick fails and where it does not; how many of its 5 nearest plans keep the rule when it fails (a plan far inside the wrong would have none); and the same share for plans drawn at random. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1
z = np.load(f"{H}/work2/pack2_d.npz"); T = z["terms"].astype(np.float64); fan = z["fan"].astype(np.float64); fin = np.isfinite(z["key"]); k0 = np.where(fin, R1.std64(z["key"]), 0); n = np.arange(len(fin)); g = np.random.default_rng(0); j4 = 6 if fan.shape[2] == 8 else 8
def near(i, p): m = np.hypot(*(fan[i, :, :j4] - fan[i, p][None, :j4]).transpose(2, 0, 1)).mean(1); m[~fin[i]] = np.inf; m[p] = np.inf; o = np.argsort(m)[:5]; return m[o[0]], o
for c in sys.argv[1:]:
    u = np.mean([np.load(f"{H}/work2/infer/{a}_d.npz")["sub"].astype(np.float64) for a in c.split("+")], 0)
    p = np.where(fin, u[..., 1] * u[..., 0] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * z["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9).argmax(1)
    for nm, ct in (("NC", 0), ("DAC", 1), ("TTC", 2)):
        bad = np.flatnonzero(T[n, p, ct] < 1); good = g.choice(np.flatnonzero(T[n, p, ct] >= 1), 800, replace=False); f = lambda x: "%.2f/%.2f/%.2f" % tuple(np.percentile(x, (25, 50, 75)))
        B = [near(i, p[i]) for i in bad]; G = [near(i, p[i]) for i in good]; rnd = []
        for i in bad:
            w = np.flatnonzero(fin[i] & (T[i, :, ct] < 1)); w = w[w != p[i]]
            if len(w): q = g.choice(w); rnd.append((T[i, near(i, q)[1], ct] >= 1).mean())
        print("%-10s %-4s nearest plan of any kind: failing picks %s m, others %s | of the 5 nearest plans keep the rule: %.0f %% beside failing picks, %.0f %% beside another failing plan of the same scene drawn at random, %.0f %% beside good picks" % (c, nm, f([b[0] for b in B]), f([b[0] for b in G]), 100 * np.mean([(T[i, b[1], ct] >= 1).mean() for i, b in zip(bad, B)]), 100 * np.mean(rnd), 100 * np.mean([(T[i, b[1], ct] >= 1).mean() for i, b in zip(good, G)])))
