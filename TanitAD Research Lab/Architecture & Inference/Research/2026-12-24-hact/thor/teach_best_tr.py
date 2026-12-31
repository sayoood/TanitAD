"""best_tr.py: points left to the best plan on 4,011 training scenes, the teachers on their own and the other half, Bf0 on all. Stored picks only."""
import sys, glob, json
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
z = np.load(f"{H}/work2/pack2_tr4k.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
t = P["terms"].astype(float); fin = np.isfinite(P["key"]); best = np.where(fin, 100 * t[..., 0] * t[..., 1] * (5 * t[..., 2] + 5 * t[..., 4] + 2 * t[..., 3]) / 12, -1).max(1)
v = R2.values(P, R1.pick(P["key"], np.load(f"{H}/work2/infer/Bf0_tr4k.npz")["res"]))["PDMS"]
print("points left to the best plan on trained scenes: Bf0 %.2f" % (best - v).mean())
for a in ("Of0", "Of1"):
    c = json.load(open(f"{H}/runs2/{a}/config.json"))["argv"]; o = {str(x) for p in c[c.index("--packs") + 1].split(",") for x in np.unique(np.load(p)["log"])}; res = np.zeros((*fin.shape, 3))
    for f in glob.glob(f"{H}/sim/phys/{a}_tr_*of*.npz"):
        q = np.load(f); res[q["rows"]] = q["res"]
    w = R2.values(P, R1.pick(P["key"], res))["PDMS"]; m = np.isin(P["log"].astype(str), sorted(o))
    print("  %s own half %.2f (Bf0 there %.2f) | other half %.2f (Bf0 there %.2f)" % (a, (best - w)[m].mean(), (best - v)[m].mean(), (best - w)[~m].mean(), (best - v)[~m].mean()))
