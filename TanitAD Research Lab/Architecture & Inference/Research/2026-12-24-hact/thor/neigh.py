"""neigh.py ARM[+ARM...] ... : a pick is worth what its near neighbours are worth. The beliefs in road, collision and distance are averaged over the plans within a soft radius (gaussian in the mean distance over 4 s, sigma metres). Exploratory: choice on D, look on R1. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; fan = z["fan"].astype(np.float32); fin = np.isfinite(z["key"]); k0 = np.where(fin, R1.std64(z["key"]), 0); log = z["log"].astype(str); j4 = 6 if fan.shape[2] == 8 else 8
    M = np.stack([np.sqrt(((f[:, None, :j4] - f[None, :, :j4]) ** 2).sum(-1)).mean(-1) for f in fan]).astype(np.float32)
    def pick(u, ttc, d): return np.where(fin, u[..., 1] * u[..., 0] * (ttc * u[..., 2] + 5 * u[..., 4] + 2) / (ttc + 7) - .05 * z["off_cmd"] - d * (1 - u[..., 3]) + .05 * k0, -1e9).argmax(1)
    for c in sys.argv[1:]:
        u = np.mean([np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64) for a in c.split("+")], 0); v0 = R2.values(P, pick(u, 5., .05))
        for ttc, d in ((5., .05), (15., .2)):
            for sg in (0, .15, .25, .4, .6):
                q = u.copy()
                if sg:
                    w = np.exp(-.5 * (M / sg) ** 2) * fin[:, None, :]; w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
                    for k in (0, 1, 2): q[..., k] = np.einsum("bij,bj->bi", w, u[..., k])
                v = R2.values(P, pick(q, ttc, d)); f = lambda k: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(v[k] - v0[k], log))
                print("%-4s %-10s distance price %2.0f sigma %.2f m: PDMS %.2f %s | TTC %s | EP %.2f zero %.2f direction %.2f command %.2f" % (s, c, ttc, sg, v["PDMS"].mean(), f("PDMS"), f("TTC"), v["EP"].mean(), v["zero"].mean(), v["direction"].mean(), np.nanmean(v["command"])), flush=True)
