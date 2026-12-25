"""Encoder probe, step 3: paired differences between the four sources on D (mean of the seeds, drawn over logs)."""
import numpy as np, glob
E = "/home/nvidia/hact/enc/"; z = {}; log = None
for f in sorted(glob.glob(E + "fit_*.npz")):
    q = np.load(f); log = q["log"].astype(str); z.update({k: q[k] for k in q.files if k != "log"})
u, g = np.unique(log, return_inverse=True); R = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); c = np.bincount(g)
def ci(d): x = np.bincount(g, d)[R].sum(1) / c[R].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
M = {"L10": 126, "L14": 177.5, "L24": 303.1, "S12": 28.7}
for k, v in z.items(): print("ZZENCCMP", k, f"encoder {M[k]} M, total {103.8 + M[k] + 10.4:.0f} M | minus planner", ci(v.mean(0)), "seeds", [round(float(x.mean()), 2) for x in v], "| minus L24", ci(v.mean(0) - z["L24"].mean(0)) if k != "L24" else "")
