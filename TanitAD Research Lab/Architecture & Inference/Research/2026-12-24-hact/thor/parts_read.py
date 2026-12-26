"""Which part of the trained score costs points on D: each part taken out or turned down alone. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
arm, s = sys.argv[1], sys.argv[2]
z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0)
q = np.load(f"{H}/work2/infer/parts_{arm}_{s}.npz"); assert np.array_equal(q["token"], P["token"])
dac, nc, ttc, ddc = np.moveaxis(q["ok"].astype(np.float64), -1, 0); ep = q["ep"].astype(np.float64); f = nc * dac * (5 * ttc + 5 * ep + 2) / 12
m = q["mix"].astype(np.float64); res, dist = q["res"].astype(np.float64), q["dist"].astype(np.float64); cw = q["cmdw"].astype(np.float64)[:, None]
KS = ("NC", "DAC", "TTC", "EP", "PDMS", "direction", "command", "human_m")
PLv = [R2.values(P, R1.pick(P["key"], np.load(f"{H}/work2/infer/PL{i}_{s}.npz")["res"])) for i in (0, 1)]; base = {k: (PLv[0][k] + PLv[1][k]) / 2 for k in KS}
def show(n, x):
    v = R2.values(P, np.where(fin, x, -1e9).argmax(1)); d = {k: R2.boot(v[k] - base[k], log) for k in KS}
    print("%-46s %.2f | " % (n, v["PDMS"].mean()) + " ".join("%s %+.2f%s" % (k, r[0], "" if r[1] <= 0 <= r[2] else "*") for k, r in d.items()) + "  [%+.2f, %+.2f]" % tuple(d["PDMS"][1:]))
print("weights", m.round(3), "command price", cw.mean().round(3), "| spread over plans: levels' say O %.2f T %.2f S %.2f, distance %.2f, factors %.2f, planner %.2f" % (*[np.where(fin, res[..., j], np.nan).__array__()[...].std(1, where=fin).mean() for j in range(3)], m[3] * dist.std(1, where=fin).mean(), m[1] * f.std(1, where=fin).mean(), m[0] * k0.std(1, where=fin).mean()))
full = lambda r=(1, 1, 1), h=1., c=1., k=1., u=1.: k * m[0] * k0 + u * m[1] * f - m[2] * (1 - ddc) - c * cw * P["off_cmd"] - h * m[3] * dist + (res * np.array(r)).sum(-1)
show("whole trained score", full())
show("without distance to own goal", full(h=0)); show("without the levels' free say", full(r=(0, 0, 0)))
for j, n in enumerate("OTS"): show(f"  without {n}'s free say", full(r=[float(i != j) for i in range(3)]))
show("without both", full(r=(0, 0, 0), h=0)); show("without both, planner x .16", full(r=(0, 0, 0), h=0, k=.16)); show("  same, factors x 2", full(r=(0, 0, 0), h=0, k=.16, u=2))
for w in (0, .005, .01, .02, .04): show(f"factors, prices, .05 planner, own goal {w}/m", f - .05 * (1 - ddc) - .05 * P["off_cmd"] + .05 * k0 - w * dist)
