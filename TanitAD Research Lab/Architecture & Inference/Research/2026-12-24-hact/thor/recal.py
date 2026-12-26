"""recal.py ARM[+ARM...] ... : correcting an arm's beliefs on drives no arm trained on. A logistic fit per belief (road, collision, distance, direction, progress), few numbers, from the arm's own stored beliefs. On D: fitted on half of the logs, read on the other half, both ways round, three splits. On R1: fitted on all of D. Reading only, exploratory.
 all = every plan counts the same; top = only the 16 plans the arm itself puts first in each scene, where picks are made; +dis = also how far the heads disagree."""
import sys
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
torch.set_num_threads(5); lg = lambda q: np.log(np.clip(q, 1e-4, 1)) - np.log(np.clip(1 - q, 1e-4, 1)); D = {}
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; T = z["terms"].astype(np.float64); fin = np.isfinite(z["key"])
    D[s] = dict(P=P, fin=fin, k0=np.where(fin, R1.std64(z["key"]), 0), log=z["log"].astype(str), y=np.stack([T[..., 1] >= 1, T[..., 0] >= 1, T[..., 2] >= 1, z["ddc"] >= 1, T[..., 4]], -1).astype(np.float32))
def score(d, u, ttc=5., pd=.05): return np.where(d["fin"], u[..., 1] * u[..., 0] * (ttc * u[..., 2] + 5 * u[..., 4] + 2) / (ttc + 7) - .05 * d["P"]["off_cmd"] - pd * (1 - u[..., 3]) + .05 * d["k0"], -1e9)
def fit(X, y):
    X, y = torch.from_numpy(X), torch.from_numpy(y); w = torch.zeros(X.shape[1], requires_grad=True); op = torch.optim.LBFGS([w], max_iter=80, line_search_fn="strong_wolfe")
    def cl(): op.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, y) + 1e-4 * (w ** 2).sum(); l.backward(); return l
    op.step(cl); return w.detach().numpy()
def feats(U, dis): u = np.mean(U, 0); X = [lg(u[..., k]) / 4 for k in range(5)] + [np.ones(u.shape[:2])]; X += [np.std([lg(q[..., k]) for q in U], 0) / 4 for k in (0, 1, 2)] if dis else []; return np.stack(X, -1).astype(np.float32)
def learn(X, d, m): return [fit(X[m], d["y"][..., k][m]) for k in range(5)]
def use(X, W): return np.stack([1 / (1 + np.exp(-(X @ w))) for w in W], -1).astype(np.float64)
for c in sys.argv[1:]:
    U = {s: [np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64) for a in c.split("+")] for s in D}; d = D["d"]; u = {s: np.mean(U[s], 0) for s in D}; v0 = {s: R2.values(D[s]["P"], score(D[s], u[s]).argmax(1)) for s in D}
    def say(nm, s, p):
        v = R2.values(D[s]["P"], p); f = lambda k: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(np.nan_to_num(v[k] - v0[s][k]), D[s]["log"])); print("%-10s %-22s %-4s PDMS %.2f %s | NC %s | DAC %s | TTC %.2f %s | EP %.2f %s | direction %s | command %.2f" % (c[:10], nm, s, v["PDMS"].mean(), f("PDMS"), f("NC"), f("DAC"), v["TTC"].mean(), f("TTC"), v["EP"].mean(), f("EP"), f("direction"), np.nanmean(v["command"])), flush=True)
    for s in D: say("built-in", s, score(D[s], u[s]).argmax(1)); say("careful", s, score(D[s], u[s], 15., .2).argmax(1))
    o = np.argsort(np.argsort(-score(d, u["d"]), 1), 1); top = d["fin"] & (o < 16); logs = np.unique(d["log"])
    for nm, m0, dis in (("all", d["fin"], 0), ("top", top, 0)) + ((("top+dis", top, 1),) if len(U["d"]) > 1 else ()):
        X = {s: feats(U[s], dis) for s in D}; V = []
        for sp in range(3):
            half = np.isin(d["log"], np.random.default_rng(sp).permutation(logs)[::2]); q = np.empty_like(u["d"])
            for tr in (half, ~half): q[~tr] = use(X["d"][~tr], learn(X["d"], d, m0 & tr[:, None]))
            V.append(score(d, q).argmax(1))
        vs = [R2.values(d["P"], p)["PDMS"] for p in V]; say("recal " + nm, "d", V[0]); print("             three splits:", " ".join("%+.2f" % (x - v0["d"]["PDMS"]).mean() for x in vs), "mean %+.2f [%+.2f, %+.2f]" % tuple(R2.boot(np.mean(vs, 0) - v0["d"]["PDMS"], d["log"])))
        W = learn(X["d"], d, m0); say("recal " + nm, "r1s0", score(D["r1s0"], use(X["r1s0"], W)).argmax(1))
        if nm == "top": print("             weights (road, collision, distance, direction, progress, one):", [[round(float(a), 2) for a in w] for w in W])
