"""Exploratory: what averaging the beliefs of two or more trained arms gives (one encoder, two small heads). duo.py A+B[+C] ...  on D and R1, against PL and against the first arm alone. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
    L = lambda a: (lambda q: (q["sub"].astype(np.float64), q["res"][..., 0]))(np.load(f"{H}/work2/infer/{a}_{s}.npz")); score = lambda u: np.where(fin, u[..., 1] * u[..., 0] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9)
    pl = [R2.values(P, R1.pick(P["key"], L2)) for L2 in (np.load(f"{H}/work2/infer/PL{t}_{s}.npz")["res"] for t in (0, 1))]; pl = {k: (pl[0][k] + pl[1][k]) / 2 for k in pl[0]}
    for c in sys.argv[1:]:
        A = c.split("+"); U = [L(a)[0] for a in A]; v0 = R2.values(P, score(U[0]).argmax(1)); v = R2.values(P, score(np.mean(U, 0)).argmax(1)); f = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(x, log))
        p = score(np.mean(U, 0)).argmax(1); own = np.mean(U, 0)[np.arange(len(p)), p]
        print(s, "%-16s" % c, " ".join("%s %.2f" % (k, np.nanmean(v[k])) for k in ("PDMS", "NC", "DAC", "TTC", "EP", "direction", "command", "human_m")), "| minus PL", f(v["PDMS"] - pl["PDMS"]), "TTC", f(v["TTC"] - pl["TTC"]), "| minus", A[0], f(v["PDMS"] - v0["PDMS"]), "TTC", f(v["TTC"] - v0["TTC"]), "| believed TTC %.2f EP %.2f" % (100 * own[:, 2].mean(), 100 * own[:, 4].mean()))
