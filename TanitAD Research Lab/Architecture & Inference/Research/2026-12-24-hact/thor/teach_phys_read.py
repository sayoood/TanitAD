"""phys_read.py: what the metres of phys_feat.py add to the picks on D. A small net turns the metres (and an arm's own beliefs) into P(no collision), P(distance kept), fitted on four fifths of the drives, read on the rest. CPU, exploratory."""
import sys, glob, json
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
torch.set_num_threads(3); z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
n = len(P["key"]); F = np.zeros((n, 2, 149, 2, 4), np.float32); V = np.zeros((n, 149, 8), np.float32); seen = np.zeros(n, bool)
for p in glob.glob(f"{H}/sim/phys/f*.npz"):
    q = np.load(p); F[q["rows"]], V[q["rows"]] = q["F"], q["V"]; seen[q["rows"]] = True
assert seen.all()
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); true = np.stack([t[..., 1], t[..., 0], t[..., 2], P["ddc"], t[..., 4]], -1)
U = np.unique(log); fold = dict(zip(U, np.random.default_rng(0).permutation(len(U)) % 5)); fold = np.array([fold[x] for x in log]); Y = torch.from_numpy((np.stack([t[..., 0], t[..., 2]], -1) >= 1).astype(np.float32))
def rule(u):
    dac, nc, ttc, ddc, ep = np.moveaxis(u.astype(np.float64), -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
def auc(s, y):                                                                   # over plans of the same scene, scenes with both ends: how often the plan that keeps it is believed safer
    out = []
    for r in range(0, n, 4):
        a, b = s[r][fin[r] & (y[r] > 0)], s[r][fin[r] & (y[r] < 1)]
        if len(a) and len(b): out.append((a[:, None] > b).mean() + .5 * (a[:, None] == b).mean())
    return np.mean(out)
def fit(X, seed=0):
    X = torch.from_numpy(X.astype(np.float32)); X = (X - X.mean((0, 1))) / X.std((0, 1)).clamp_min(1e-3); out = np.zeros((n, 149, 2)); m = torch.from_numpy(fin)
    for k in range(5):
        torch.manual_seed(seed + k); tr = np.flatnonzero(fold != k); net = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], 48), torch.nn.GELU(), torch.nn.Linear(48, 48), torch.nn.GELU(), torch.nn.Linear(48, 2)); o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3); E = 5; S = E * (len(tr) // 64); s = 0; g = np.random.default_rng(k)
        for _ in range(E):
            for j in np.array_split(g.permutation(tr), len(tr) // 64):
                for q in o.param_groups: q["lr"] = 3e-3 * (1 - s / (S + 1))
                l = torch.nn.functional.binary_cross_entropy_with_logits(net(X[j])[m[j]], Y[j][m[j]]); o.zero_grad(); l.backward(); o.step(); s += 1
        te = np.flatnonzero(fold == k)
        with torch.no_grad(): out[te] = torch.sigmoid(net(X[te])).numpy()
    return out
f = lambda d: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(d, log)); lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); val = lambda u: R2.values(P, rule(u).argmax(1)); yn, yt = Y[..., 0].numpy(), Y[..., 1].numpy(); out = {}
A = sys.argv[1].split(",")
sub = {a: np.mean([np.load(f"{H}/work2/infer/{x}_d.npz")["sub"].astype(np.float64) for x in a.split("+")], 0) for a in A}; phys = {"constant speed": 0, "as they drove": 1}
for a, u in sub.items():
    b = val(u); own = np.stack([lg(u[..., i]) for i in range(5)], -1); v = u.copy(); v[..., 1:3] = true[..., 1:3]; w = val(v)
    print("%s own beliefs: PDMS %.2f | plans of a scene ordered right: collision %.4f distance %.4f | truth about both: %.2f" % (a, b["PDMS"].mean(), auc(u[..., 1], yn), auc(u[..., 2], yt), w["PDMS"].mean()))
    for nm, X in [("own beliefs fitted anew (control)", own)] + [("own + others at " + q if j == 0 else "own + others " + q, np.concatenate([own, np.minimum(F[:, j], 6).reshape(n, 149, 8), V[..., [0, 3, 7]]], -1)) for q, j in phys.items()]:
        p = fit(X); v = u.copy(); v[..., 1:3] = p; w = val(v); out[a + " | " + nm] = [float(w["PDMS"].mean()), *map(float, R2.boot(w["PDMS"] - b["PDMS"], log))]
        print("   %-36s PDMS %.2f, %s | NC %s | TTC %s | EP %s | ordered right: collision %.4f distance %.4f" % (nm, w["PDMS"].mean(), f(w["PDMS"] - b["PDMS"]), f(w["NC"] - b["NC"]), f(w["TTC"] - b["TTC"]), f(w["EP"] - b["EP"]), auc(p[..., 0], yn), auc(p[..., 1], yt)), flush=True)
json.dump(out, open(f"{H}/sim/phys/read_{sys.argv[1].replace(',', '_')}.json", "w"), indent=1)
