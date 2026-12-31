"""Seen against unseen drives: the same model, the same reading, on its training scenes and on D. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
arm = sys.argv[1]
def bce(p, y): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
for s in ("train", "d"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "city", "prog", "ref")}
    key = R1.std64(P["key"]); fin = np.isfinite(P["key"]); k0 = np.where(fin, key, 0)
    q = np.load(f"{H}/work2/infer/{arm}_{s}.npz"); assert np.array_equal(q["token"], P["token"])
    u = q["sub"].astype(np.float64); dac, nc, ttc, ddc, ep = np.moveaxis(u, -1, 0); T = P["terms"].astype(np.float64)
    f = np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
    for nm, p in (("planner", R1.pick(P["key"], None)), ("as trained", R1.pick(P["key"], q["res"])), ("factors", f.argmax(1))):
        v = R2.values(P, p); print("%-6s %-11s" % (s, nm), " ".join("%s %.2f" % (k, np.nanmean(v[k])) for k in ("PDMS", "NC", "DAC", "TTC", "EP", "zero", "direction", "command", "human_m")))
    print("   log loss over all plans: NC %.4f DAC %.4f TTC %.4f DDC %.4f | base rate loss" % tuple(bce(a, t)[fin].mean() for a, t in ((nc, T[..., 0] >= 1), (dac, T[..., 1] >= 1), (ttc, T[..., 2] >= 1), (ddc, P["ddc"] >= 1))),
          " ".join("%.4f" % bce(np.full(1, t[fin].mean()), t[fin]).mean() for t in (T[..., 0] >= 1, T[..., 1] >= 1, T[..., 2] >= 1, P["ddc"] >= 1)))
    print("   progress: mean abs error of EP %.4f, of own metres %.2f; reference distance: belief mean minus truth, abs %.2f m" % (np.abs(ep - T[..., 4])[fin & (T[..., 0] * T[..., 1] > 0)].mean(), np.abs(q["prog"] - P["prog"])[fin].mean(), np.abs((q["p_ref"] * (np.arange(q["p_ref"].shape[1]) + .5) * __import__("tanitad.models.hact2", fromlist=["x"]).BIN_M).sum(1) - P["ref"]).mean()))
