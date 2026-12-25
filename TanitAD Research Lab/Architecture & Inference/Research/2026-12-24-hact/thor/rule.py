"""rule.py ARM[+ARM2] ... : every arm's stored beliefs read two ways: as trained, and by the fixed rule 'own factors, target's prices, 0.05 planner'. D (default) or R1. Pairs named A-B are compared scene by scene."""
import os, sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
s = os.environ.get("SET", "d"); z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
KS = ("NC", "DAC", "TTC", "EP", "PDMS", "zero", "direction", "command", "human_m")
def rule(u, kk=.05):
    dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0)
    return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + kk * k0, -1e9)
def load(n):
    q = np.load(f"{H}/work2/infer/{n.replace('@', '_' + s + '_') if '@' in n else n + '_' + s}.npz"); assert np.array_equal(q["token"], P["token"]); return q
val = {}
for a in [x for x in sys.argv[1:] if ":" not in x]:
    q = load(a)
    if "sub" not in q.files: val[a] = R2.values(P, R1.pick(P["key"], q["res"])); continue
    val[a + "/free"] = R2.values(P, R1.pick(P["key"], q["res"])); val[a + "/rule"] = R2.values(P, rule(q["sub"]).argmax(1))
val["planner"] = R2.values(P, R1.pick(P["key"], None))
p = [val.get(f"PL{i}", val.get(f"PL{i}/free")) for i in (0, 1)]
if all(p): val["PL"] = {k: (p[0][k] + p[1][k]) / 2 for k in KS}
for n, v in val.items(): print("%-22s" % n, " ".join("%s %.2f" % (k, np.nanmean(v[k])) for k in KS))
for c in [x for x in sys.argv[1:] if ":" in x]:
    a, b = c.split(":"); d = {k: R2.boot(val[a][k] - val[b][k], log) for k in KS}
    print("%-34s" % c, " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *r, "" if r[1] <= 0 <= r[2] else " *") for k, r in d.items()))
