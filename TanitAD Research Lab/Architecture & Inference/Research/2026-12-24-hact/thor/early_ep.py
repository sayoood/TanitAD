"""What the missing points are made of: true value of one factor at a time (or of one half of the progress factor) in Wa0's own product, D. Reading only."""
import sys
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact2 as M
arm = sys.argv[1]
z = np.load(f"{H}/work2/pack2_d.npz")
P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "v0", "prog", "ref", "t_fail")}
log = P["log"].astype(str); key = R1.std64(P["key"]); fin = np.isfinite(P["key"]); k0 = np.where(fin, key, 0)
q = np.load(f"{H}/work2/infer/{arm}_d.npz"); u = q["sub"].astype(np.float64); dac, nc, ttc, ddc, ep = np.moveaxis(u, -1, 0)
T = P["terms"].astype(np.float64); I = np.arange(len(log)); pd = 100 * R1.TR_pdms(T)
f = lambda a, b, c, d, e: np.where(fin, a * b * (5 * c + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - d) + .05 * k0, -1e9).argmax(1)
def say(n, p): v = R2.values(P, p); print("%-40s PDMS %6.2f NC %.2f DAC %.2f TTC %.2f EP %.2f zero %.2f" % (n, *[v[k].mean() for k in ("PDMS", "NC", "DAC", "TTC", "EP", "zero")])); return v
say("own", f(nc, dac, ttc, ddc, ep))
say("true DAC", f(nc, T[..., 1], ttc, ddc, ep)); say("true TTC", f(nc, dac, T[..., 2], ddc, ep)); say("true NC+TTC", f(T[..., 0], dac, T[..., 2], ddc, ep)); say("true EP", f(nc, dac, ttc, ddc, T[..., 4]))
E = lambda pr, prog: M.ref_belief_ep(torch.tensor(pr, dtype=torch.float32), torch.tensor(prog, dtype=torch.float32)).double().numpy()
ref, prog = P["ref"].astype(np.float64), P["prog"].astype(np.float64)
print("ref", np.nanpercentile(ref, [1, 10, 50, 90, 99]), "nan", np.isnan(ref).mean(), "own prog err (m)", np.nanmean(np.abs(q["prog"] - prog)[fin]))
own_ep = E(q["p_ref"], q["prog"]); print("check own ep", np.abs(own_ep - ep)[fin].max())
say("true along-road metres, own reference", f(nc, dac, ttc, ddc, E(q["p_ref"], np.nan_to_num(prog))))
nb = q["p_ref"].shape[1]; edges = getattr(M, "REF_EDGES", None)
r = np.nan_to_num(ref)[:, None]
eptrue = lambda pg: np.where(np.maximum(pg, r) < 5, 1.0, np.clip(pg / np.maximum(r, 1e-6), 0, 1))
say("true reference, own metres", f(nc, dac, ttc, ddc, eptrue(q["prog"].astype(np.float64))))
say("true reference, true metres", f(nc, dac, ttc, ddc, eptrue(np.nan_to_num(prog))))
p = f(nc, dac, ttc, ddc, ep); v = R2.values(P, p)
loss = 100 - v["PDMS"]; print("lost points %.2f:" % loss.mean(), "from zeros %.2f" % (loss * (v["PDMS"] <= 0)).mean(), "| of the rest: EP %.2f TTC %.2f" % (((100 - v["EP"]) * 5 / 12 * (v["PDMS"] > 0)).mean(), ((100 - v["TTC"]) * 5 / 12 * (v["PDMS"] > 0)).mean()))
best = np.where(fin, pd, -1).max(1); print("points lost although a plan had them: %.2f" % (best - v["PDMS"]).mean())
zero = v["PDMS"] <= 0; print("zeros: by DAC %d by NC %d both %d of %d" % (((v["DAC"] <= 0) & (v["NC"] > 0)).sum(), ((v["NC"] <= 0) & (v["DAC"] > 0)).sum(), ((v["NC"] <= 0) & (v["DAC"] <= 0)).sum(), zero.sum()))
# is the model's own confidence right? reliability of picked plans
for nm, a, t in (("DAC", dac, T[..., 1]), ("NC", nc, T[..., 0]), ("TTC", ttc, T[..., 2])):
    x, y = a[I, p], t[I, p]; o = np.argsort(x); print(nm, "own chance against truth in tenths:", " ".join("%.3f/%.3f" % (x[j].mean(), y[j].mean()) for j in np.array_split(o, 10)))
