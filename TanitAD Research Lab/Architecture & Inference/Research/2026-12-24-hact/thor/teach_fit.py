"""teach_fit.py: how well what the teachers and their twin believe fits: D (new to all), and 4,011 training scenes split into the half a teacher trained on and the half it did not. Stored picks only."""
import sys, json, glob
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
def load(s): z = np.load(f"{H}/work2/pack2_{s}.npz"); return {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "ref")}
def own(a): v = json.load(open(f"{H}/runs2/{a}/config.json"))["argv"]; return {str(x) for p in v[v.index("--packs") + 1].split(",") for x in np.unique(np.load(p)["log"])}
def line(n, P, sub, res, p_ref, w):
    Q = {k: v[w] for k, v in P.items()}; t = Q["terms"].astype(np.float64); fin = np.isfinite(Q["key"]); L = []
    for j, y in ((1, t[..., 0] >= 1), (0, t[..., 1] >= 1), (2, t[..., 2] >= 1)):
        q = np.clip(sub[w][..., j].astype(np.float64), 1e-5, 1 - 1e-5); L.append(-np.where(y, np.log(q), np.log(1 - q))[fin].mean())
    b = np.clip(Q["ref"] / (p := 80 / 40 if False else BM), 0, 39).astype(int); s = -np.log(np.clip(p_ref[w][np.arange(w.sum()), b], 1e-6, 1)).mean(); v = R2.values(Q, R1.pick(Q["key"], res[w])); log = Q["log"].astype(str)
    print("%-34s %5d scenes | surprise: collision %.4f road %.4f distance %.4f limit %.3f | PDMS %.2f NC %.2f DAC %.2f TTC %.2f EP %.2f" % (n, w.sum(), *L, s, *(v[k].mean() for k in ("PDMS", "NC", "DAC", "TTC", "EP")))); return v["PDMS"], log
from tanitad.models import hact2 as M
BM = M.BIN_M; D = load("d"); al = np.ones(len(D["key"]), bool)
for a in ("Bf0", "Of0", "Of1"): q = np.load(f"{H}/work2/infer/{a}_d.npz"); line(a + " on D", D, q["sub"], q["res"], q["p_ref"], al)
T = load("tr4k"); lg = T["log"].astype(str); q = np.load(f"{H}/work2/infer/Bf0_tr4k.npz"); assert np.array_equal(q["token"], T["token"]); B = q
for a in ("Of0", "Of1"):
    o = own(a); mine = np.isin(lg, sorted(o)); f = sorted(glob.glob(f"{H}/sim/phys/{a}_tr_*of*.npz")); r = [np.load(x) for x in f]; I = np.concatenate([x["rows"] for x in r]); assert len(I) == len(lg) == len(np.unique(I)); g = {k: np.zeros((len(lg), *r[0][k].shape[1:])) for k in ("sub", "res", "p_ref")}
    for x in r:
        assert np.array_equal(x["token"], T["token"][x["rows"]])
        for k in g: g[k][x["rows"]] = x[k]
    for n, w in (("its own half", mine), ("the other half", ~mine)):
        u, l = line(f"{a} on {n}", T, g["sub"], g["res"], g["p_ref"], w); v, _ = line("   Bf0 there (trained on both)", T, B["sub"], B["res"], B["p_ref"], w); print("      teacher minus Bf0 %+.2f [%+.2f, %+.2f]" % tuple(R2.boot(u - v, l)))
