"""limits.py ARM ... : exploratory, stored picks only. D: what each arm would score if one of its beliefs were the truth; which picks fail; how much is left by speed, turn and city; and with the careful rule of card 5."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_1b5ed2857ee7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
    log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); i = np.arange(len(t))
    true = np.stack([t[..., 1], t[..., 0], t[..., 2], P["ddc"], t[..., 4]], -1)      # DAC NC TTC DDC EP
    def rule(u, wt=5, wd=.05):
        dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0)
        return np.where(fin, nc * dac * (wt * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - wd * (1 - ddc) + .05 * k0, -1e9)
    f = lambda d: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(d, log))
    print("==", s, len(t), "scenes")
    for a in sys.argv[1:]:
        A = a.split("+"); q = [np.load(f"{H}/work2/infer/{x}_{s}.npz") for x in A]; assert all(np.array_equal(x["token"], P["token"]) for x in q); u = np.mean([x["sub"].astype(np.float64) for x in q], 0)
        base = R2.values(P, rule(u).argmax(1)); c = R2.values(P, rule(u, 15, .2).argmax(1))
        print("%-8s PDMS %.2f | careful %.2f, %s, TTC %s, EP %s" % (a, base["PDMS"].mean(), c["PDMS"].mean(), f(c["PDMS"] - base["PDMS"]), f(c["TTC"] - base["TTC"]), f(c["EP"] - base["EP"])))
        out = []
        for n, ks in (("road", [0]), ("collision", [1]), ("distance", [2]), ("progress", [4]), ("collision+distance", [1, 2]), ("all but progress", [0, 1, 2, 3]), ("all", [0, 1, 2, 3, 4])):
            v = u.copy(); v[..., ks] = true[..., ks]; out.append("%s %.2f" % (n, R2.values(P, rule(v).argmax(1))["PDMS"].mean()))
        print("   with the truth about:", " | ".join(out))
        p = rule(u).argmax(1); w = t[i, p]; m = 100 - base["PDMS"]; g = {"off the road": w[:, 1] < 1, "collision": (w[:, 1] == 1) & (w[:, 0] < 1), "too close only": (w[:, 1] == 1) & (w[:, 0] == 1) & (w[:, 2] < 1)}; g["progress only"] = ~(g["off the road"] | g["collision"] | g["too close only"])
        print("   points missing:", " | ".join("%s %.2f in %.1f %%" % (k, (m * x).sum() / len(m), 100 * x.mean()) for k, x in g.items()))
        v0 = z["v0"]; print("   missing by speed:", " | ".join("%s m/s %.2f in %.0f %%" % (n, m[x].mean(), 100 * x.mean()) for n, x in (("0-1", v0 < 1), ("1-5", (v0 >= 1) & (v0 < 5)), ("5-10", (v0 >= 5) & (v0 < 10)), ("10+", v0 >= 10))), "| by command:", " ".join("%d: %.2f in %.0f %%" % (k, m[P["cmd"] == k].mean(), 100 * (P["cmd"] == k).mean()) for k in np.unique(P["cmd"])) if P["cmd"].ndim == 1 else "")
        best = np.where(fin, 100 * t[..., 0] * t[..., 1] * (5 * t[..., 2] + 5 * t[..., 4] + 2 * t[..., 3]) / 12, -1).max(1); print("   best plan %.2f" % best.mean())
