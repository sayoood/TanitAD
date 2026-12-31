"""Exploratory: imagined minus control over the two trained pairs (Wa0-Ca0, Ma0-Na0), one draw of logs for both, on D and R1; and where the gain sits (road users that move near the car, turn commands). Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); v = {}
    for a in ("Wa0", "Ca0", "Ma0", "Na0"):
        q = np.load(f"{H}/work2/infer/{a}_{s}.npz"); assert np.array_equal(q["token"], P["token"]); v[a] = R2.values(P, R1.pick(P["key"], q["res"]))
    for k in ("PDMS", "EP", "TTC", "DAC", "NC", "command"):
        d = [v["Wa0"][k] - v["Ca0"][k], v["Ma0"][k] - v["Na0"][k]]; f = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(x, log))
        print(s, "%-8s" % k, "Wa0-Ca0", f(d[0]), "| Ma0-Na0", f(d[1]), "| mean of the two", f((d[0] + d[1]) / 2))
    c = np.asarray(P["cmd"]); c = c.argmax(-1) if c.ndim > 1 else c
    for u in np.unique(c): m = c == u; print(s, "command", u, "n", int(m.sum()), "Ma0-Na0", "%+.2f" % (v["Ma0"]["PDMS"] - v["Na0"]["PDMS"])[m].mean(), "Wa0-Ca0", "%+.2f" % (v["Wa0"]["PDMS"] - v["Ca0"]["PDMS"])[m].mean())
