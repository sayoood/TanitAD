"""edge_read.py: points on D when the road is seen with an error of s metres (edge.py), beside Bf0's own belief about the road (two weights fitted on four fifths of the logs, read on the rest). Exploratory."""
import sys, glob
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
torch.set_num_threads(4); z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); n = len(log); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); u = np.load(f"{H}/work2/infer/Bf0_d.npz")["sub"].astype(np.float64)
E = np.zeros((n, 6, 149)); seen = np.zeros(n, bool)
for f in glob.glob(f"{H}/sim/phys/e?.npz"): q = np.load(f); E[q["rows"]] = q["out"]; seen[q["rows"]] = True
assert seen.all()
def rule(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
def val(p): v = u.copy(); v[..., 0] = p; return R2.values(P, rule(v).argmax(1))
b = val(u[..., 0]); lg = lambda p, e=1e-4: np.log(np.clip(p, e, 1 - e) / (1 - np.clip(p, e, 1 - e))); y = torch.from_numpy((t[..., 1] >= 1).astype(np.float64)); U = np.unique(log); fo = dict(zip(U, np.random.default_rng(0).permutation(len(U)) % 5)); fo = np.array([fo[x] for x in log]); m = torch.from_numpy(fin)
def fit(X):
    X = torch.from_numpy(np.stack(X + [np.ones_like(X[0])], -1)); out = np.zeros((n, 149)); W = []
    for k in range(5):
        a = torch.zeros(X.shape[-1], dtype=torch.float64, requires_grad=True); j = torch.from_numpy(fo != k); XX, yy = X[j][m[j]], y[j][m[j]]; o = torch.optim.LBFGS([a], max_iter=60, line_search_fn="strong_wolfe")
        def f(): o.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(XX @ a, yy); l.backward(); return l
        o.step(f); w = ~j.numpy(); out[w] = torch.sigmoid(X[w] @ a.detach()).numpy(); W.append(a.detach().numpy())
    return out, np.mean(W, 0).round(2).tolist()
f = lambda w: "PDMS %.2f, %+.2f [%+.2f, %+.2f] | road %+.2f progress %+.2f" % (w["PDMS"].mean(), *R2.boot(w["PDMS"] - b["PDMS"], log), (w["DAC"] - b["DAC"]).mean(), (w["EP"] - b["EP"]).mean())
print("Bf0 %.2f; the truth about the road %s" % (b["PDMS"].mean(), f(val(t[..., 1])))); p, w = fit([lg(u[..., 0])]); print("own belief fitted anew (control) %s" % f(val(p)))
for k, s in enumerate((0, .1, .25, .5, 1, 2)):
    p, w = fit([lg(u[..., 0]), lg(E[:, k], .04)]); print("road seen with an error of %.2f m: alone %s || with the own belief %s %s" % (s, f(val(np.clip(E[:, k], .001, .999))), f(val(p)), w), flush=True)
