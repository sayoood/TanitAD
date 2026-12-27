"""static.py ARM ...: exploratory, stored picks. D: points if beliefs about groups of things were the truth: what stands still (road, direction, reference progress) against what others will do (collision, distance)."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64)
    true = np.stack([t[..., 1], t[..., 0], t[..., 2], P["ddc"], t[..., 4]], -1)
    def rule(u): dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
    for a in sys.argv[1:]:
        u = np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64); b = R2.values(P, rule(u).argmax(1)); print("==", s, a, "PDMS %.2f" % b["PDMS"].mean())
        for n, ks in (("road", [0]), ("road+direction", [0, 3]), ("progress", [4]), ("road+direction+progress", [0, 3, 4]), ("collision+distance", [1, 2]), ("all", [0, 1, 2, 3, 4])):
            v = u.copy(); v[..., ks] = true[..., ks]; w = R2.values(P, rule(v).argmax(1)); d = R2.boot(w["PDMS"] - b["PDMS"], log); print("   truth about %-26s %.2f, %+.2f [%+.2f, %+.2f]" % (n, w["PDMS"].mean(), *d))
