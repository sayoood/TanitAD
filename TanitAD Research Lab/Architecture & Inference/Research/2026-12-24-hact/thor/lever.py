"""lever.py : what each belief costs. One belief at a time of a trained arm (or of the mean of several) is replaced by the truth, on D; and the best that any use of the stored beliefs could do. Exploratory, reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
s = "d"; z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; T = z["terms"].astype(np.float64); log = z["log"].astype(str); fin = np.isfinite(z["key"]); k0 = np.where(fin, R1.std64(z["key"]), 0)
tru = np.stack([T[..., 1], T[..., 0], T[..., 2], z["ddc"].astype(float), T[..., 4]], -1); N = ("DAC", "NC", "TTC", "direction", "EP")
def score(u, ttc=5., d=.05): return np.where(fin, u[..., 1] * u[..., 0] * (ttc * u[..., 2] + 5 * u[..., 4] + 2) / (ttc + 7) - .05 * P["off_cmd"] - d * (1 - u[..., 3]) + .05 * k0, -1e9)
val = lambda u, **k: R2.values(P, score(u, **k).argmax(1))
for c in sys.argv[1:]:
    U = np.mean([np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64) for a in c.split("+")], 0)
    for nm, kw in (("built-in", {}), ("careful", dict(ttc=15., d=.2))):
        v0 = val(U, **kw); print("%-32s %-8s own %.2f NC %.2f DAC %.2f TTC %.2f EP %.2f zero %.2f" % (c, nm, *(v0[k].mean() for k in ("PDMS", "NC", "DAC", "TTC", "EP", "zero"))))
        for ks in ((4,), (2,), (1,), (0,), (3,), (1, 2), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4)):
            u = U.copy(); u[..., list(ks)] = tru[..., list(ks)]; v = val(u, **kw); d = v["PDMS"] - v0["PDMS"]
            print("   truth for %-28s %+.2f [%+.2f, %+.2f] -> %.2f | TTC %.2f EP %.2f zero %.2f" % ("+".join(N[k] for k in ks), *R2.boot(d, log), v["PDMS"].mean(), v["TTC"].mean(), v["EP"].mean(), v["zero"].mean()))
