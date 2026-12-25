"""oracle.py ARM[+ARM] ... : exploratory, reading only. What would perfect knowledge of ONE sub-score be worth? The head's belief of that sub-score is replaced by the truth, the rest stays its own. Weight of distance kept 5 (built-in) and 15 (careful)."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); log = P["log"].astype(str)
    T = np.where(fin[..., None], np.nan_to_num(P["terms"].astype(np.float64)), 0); true = {0: T[..., 1], 1: T[..., 0], 2: T[..., 2], 3: np.nan_to_num(P["ddc"].astype(np.float64)), 4: T[..., 4]}; nm = {0: "on the road", 1: "no collision", 2: "distance kept", 3: "direction", 4: "progress"}
    print(s, "terms mean", T[fin].mean(0).round(3))
    for A in sys.argv[1:]:
        U = np.mean([np.load(f"{H}/work2/infer/{x}_{s}.npz")["sub"].astype(np.float64) for x in A.split("+")], 0)
        f = lambda u, w=5: R2.values(P, np.where(fin, u[..., 1] * u[..., 0] * (w * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9).argmax(1))
        b, b15 = f(U), f(U, 15); print(s, A, "built-in %.2f careful %.2f" % (b["PDMS"].mean(), b15["PDMS"].mean()))
        for g in ((2,), (1, 2), (0,), (4,), (0, 1, 2), (0, 4), (1, 2, 4)):
            u = U.copy()
            for i in g: u[..., i] = true[i]
            v = f(u); print("   perfect: %-42s PDMS %.2f %+.2f [%+.2f, %+.2f]" % (", ".join(nm[i] for i in g), v["PDMS"].mean(), *R2.boot(v["PDMS"] - b["PDMS"], log)), "TTC %.2f EP %.2f DAC %.2f NC %.2f" % tuple(v[k].mean() for k in ("TTC", "EP", "DAC", "NC")))
        pd = b["PDMS"]; zero = (b["NC"] < 50) | (b["DAC"] < 100); print("   points lost: scenes at zero for collision or road %.2f, distance kept %.2f, progress %.2f" % ((100 - pd)[pd < 1].sum() / len(pd), ((100 - b["TTC"]) * 5 / 12)[pd >= 1].sum() / len(pd), ((100 - b["EP"]) * 5 / 12)[pd >= 1].sum() / len(pd)))
