"""rmap_read.py: does a finely read road make better picks? Every plan of D as driven (every 0.2 s, four corners) is laid on the road map read from the picture; the lowest belief along the way stands beside Bf0's own belief about the road (weights fitted on four fifths of the logs, read on the rest). Controls: the map of another scene; the true map on the same grid."""
import sys
import numpy as np, torch
import torch.nn.functional as F
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
torch.set_num_threads(6); z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); n = len(log); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64)
r = np.load(f"{H}/sim/phys/rmap_d.npz"); C = torch.from_numpy(np.load(f"{H}/sim/phys/poses_d.npy")).float(); CO = torch.tensor([[4.049, 1.1485], [4.049, -1.1485], [-1.127, 1.1485], [-1.127, -1.1485]])
def lay(m):                                                                  # [n, 22, 121] -> per plan: lowest value on the way, a softer lowest, share of the way that lies on the map
    out = np.zeros((n, 149, 3))
    for i in range(0, n, 256):
        p = C[i:i + 256]; c, s = p[..., 2].cos()[..., None], p[..., 2].sin()[..., None]; x = p[..., 0:1] + c * CO[:, 0] - s * CO[:, 1]; y = p[..., 1:2] + s * CO[:, 0] + c * CO[:, 1]; g = torch.stack([y / 15, (x - 23) / 21], -1).reshape(len(p), 149, -1, 2); on = (g.abs() <= 1).all(-1)
        v = F.grid_sample(m[i:i + 256, None].float(), g, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]; v = torch.where(on, v, torch.tensor(6.)).clamp(-6, 6); out[i:i + 256] = torch.stack([v.amin(-1), -torch.logsumexp(-2 * v, -1) / 2, on.float().mean(-1) * 6], -1).numpy()
    return out
def rule(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
lg = lambda p, e=1e-4: np.log(np.clip(p, e, 1 - e) / (1 - np.clip(p, e, 1 - e))); y = torch.from_numpy((t[..., 1] >= 1).astype(np.float64)); U = np.unique(log); fo = dict(zip(U, np.random.default_rng(0).permutation(len(U)) % 5)); fo = np.array([fo[x] for x in log]); fm = torch.from_numpy(fin)
def fit(X):
    X = torch.from_numpy(np.concatenate(X + [np.ones((n, 149, 1))], -1)); out = np.zeros((n, 149)); W = []
    for k in range(5):
        a = torch.zeros(X.shape[-1], dtype=torch.float64, requires_grad=True); j = torch.from_numpy(fo != k); XX, yy = X[j][fm[j]], y[j][fm[j]]; o = torch.optim.LBFGS([a], max_iter=60, line_search_fn="strong_wolfe")
        def f(): o.zero_grad(); l = F.binary_cross_entropy_with_logits(XX @ a, yy); l.backward(); return l
        o.step(f); w = ~j.numpy(); out[w] = torch.sigmoid(X[w] @ a.detach()).numpy(); W.append(a.detach().numpy())
    return out, np.mean(W, 0).round(2).tolist()
yy = y.numpy(); L = lambda p: -np.where(yy > 0, np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1)))[fin].mean(); T = torch.from_numpy(np.where(r["road"], 6., -6.)); Q = torch.from_numpy(r["logit"].astype(np.float32)); Q[torch.from_numpy(~r["there"])] = 6.; T[torch.from_numpy(~r["there"])] = 6.; pm = torch.randperm(n, generator=torch.Generator().manual_seed(0)); print("scenes with a map %d of %d" % (r["there"].sum(), n)); S = {}
for a in sys.argv[1:]:
    u = np.load(f"{H}/work2/infer/{a}_d.npz")["sub"].astype(np.float64); val = lambda p: R2.values(P, rule(np.concatenate([p[..., None], u[..., 1:]], -1)).argmax(1)); b = val(u[..., 0]); o = lg(u[..., 0])[..., None]; print("== %s %.2f, surprise about the road %.4f" % (a, b["PDMS"].mean(), L(u[..., 0])))
    for nm, X in (("own belief fitted anew (control)", [o]), ("+ road read from the picture", [o, lay(Q)]), ("road read from the picture alone", [lay(Q)]), ("+ road of another scene (control)", [o, lay(Q[pm])]), ("+ the true road on this grid", [o, lay(T)])):
        p, w = fit(X); v = val(p); print("  %-34s surprise %.4f | PDMS %.2f, %+.2f [%+.2f, %+.2f] | DAC %+.2f [%+.2f, %+.2f] | EP %+.2f [%+.2f, %+.2f] | NC %+.2f TTC %+.2f %s" % (nm, L(p), v["PDMS"].mean(), *(q for k in ("PDMS", "DAC", "EP") for q in R2.boot(v[k] - b[k], log)), (v["NC"] - b["NC"]).mean(), (v["TTC"] - b["TTC"]).mean(), w), flush=True); S[nm] = v
