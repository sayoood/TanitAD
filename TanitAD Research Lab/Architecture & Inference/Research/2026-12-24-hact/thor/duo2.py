"""Exploratory: (1) two seeds of ONE recipe averaged (PL0, PL1): is the gain of averaging also there without two recipes? (2) other ways to join two heads. Reading only."""
import numpy as np, sys
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
    I = lambda a: np.load(f"{H}/work2/infer/{a}_{s}.npz"); f = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(x, log)); V = lambda p: R2.values(P, p)
    a, b = I("PL0")["res"], I("PL1")["res"]; va, vb, vm = V(R1.pick(P["key"], a)), V(R1.pick(P["key"], b)), V(R1.pick(P["key"], (a + b) / 2))
    print(s, "PL seeds averaged", "%.2f" % vm["PDMS"].mean(), "singles %.2f %.2f" % (va["PDMS"].mean(), vb["PDMS"].mean()), "| averaged minus mean of singles", " ".join(k + " " + f(vm[k] - (va[k] + vb[k]) / 2) for k in ("PDMS", "TTC", "EP")))
    score = lambda u: np.where(fin, u[..., 1] * u[..., 0] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9)
    for A in (("Ma0", "Wa0"), ("Ma0", "Na0"), ("Na0", "Qa0"), ("Wa0", "Ca0")):
        U = np.stack([I(x)["sub"].astype(np.float64) for x in A]); one = [V(score(u).argmax(1)) for u in U]; m = {k: (one[0][k] + one[1][k]) / 2 for k in one[0]}
        J = {"mean of beliefs": score(U.mean(0)), "mean of scores": np.mean([score(u) for u in U], 0), "smaller belief": score(U.min(0)), "geometric": score(np.exp(np.log(np.clip(U, 1e-6, 1)).mean(0)))}
        for n, q in J.items(): v = V(q.argmax(1)); print(s, "+".join(A), "%-16s" % n, "PDMS %.2f TTC %.2f EP %.2f NC %.2f DAC %.2f" % tuple(v[k].mean() for k in ("PDMS", "TTC", "EP", "NC", "DAC")), "| minus mean of singles", f(v["PDMS"] - m["PDMS"]))
