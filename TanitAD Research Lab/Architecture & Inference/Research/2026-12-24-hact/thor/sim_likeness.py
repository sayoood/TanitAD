"""picture.py : why does Xf0 (first twenty archives of simulated scenes) gain on held-back simulated scenes and not on D? No GPU, stored picks only. EXPLORATORY.
Two readings: (P) pictures: what is learned on simulated pictures does not carry over to recorded ones; (S) situations: the simulated scenes hold situations (car off its lane, close to others) that are rare on D, so there is little to gain there.
Test: scenes are matched on what is NOT the picture (car's state, place on the lane, road users, how the 149 plans really score). A classifier 'simulated or D' is fitted on that, cross-fitted by drive; D scenes are weighted by its odds so that they look like the simulated ones, and the other way round.
Written before the read: (P) says the gain on simulated-like D scenes stays below a third of the gain on the simulated ones, and D-like simulated scenes gain clearly more than D; (S) says simulated-like D scenes gain about the same as simulated ones, D-like simulated scenes about as little as D."""
import json, sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_0288f41cbf23/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
import hact_read as R1, hact2_read as R2
def load(s):
    z = np.load(W + f"pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
    q = {n: R2.values(P, R1.pick(P["key"], np.load(W + f"infer/{n}_{s}.npz")["res"])) for n in ("Bf0", "Xf0", "Mf0")}; q["planner"] = R2.values(P, z["pick"])
    t = z["terms"].astype(np.float64); n = len(t); ln = z["line"].astype(np.float64); bx = z["box"][:, :, 0].astype(np.float32); ok = z["box_ok"][:, :, 0]
    pd = np.stack([R2.values(P, np.full(n, j))["PDMS"] for j in range(149)], 1)
    d2 = np.linalg.norm(np.nan_to_num(bx[..., :2], nan=1e3), axis=-1); d2[~ok] = 1e3
    dl = np.linalg.norm(ln, axis=-1); i = np.nanargmin(np.where(np.isfinite(dl), dl, 1e9), 1); a = np.arange(n); j = np.clip(i + 1, 0, ln.shape[1] - 1); i2 = np.where(j == i, i - 1, i); g = ln[a, j] - ln[a, i2]
    k = z["key"]; k = np.where(np.isfinite(k), k, -50.); p = np.exp(k - k.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    hd = np.linalg.norm(np.nan_to_num(z["log_xy"][:, 7]), axis=-1)
    F = {"v0": z["v0"], "a0": z["a0"], "yaw rate": z["yr"], "abs yaw rate": np.abs(z["yr"]), "off lane": np.minimum(np.nan_to_num(dl[a, i], nan=9), 9), "lane heading": np.abs(np.nan_to_num(np.arctan2(g[:, 1], g[:, 0]))), "nearest user": np.minimum(d2.min(1), 60),
         "users 10 m": (d2 < 10).sum(1), "users 20 m": (d2 < 20).sum(1), "users 40 m": (d2 < 40).sum(1), "ahead": z["lead_ok"][:, 0], "room ahead": np.where(z["lead_ok"][:, 0], np.clip(np.nan_to_num(z["lead"][:, 0, 0]), 0, 80), 80),
         "planner sure": p.max(1), "planner spread": -(p * np.log(p + 1e-9)).sum(1), "planner's pick": q["planner"]["PDMS"], "best plan": pd.max(1), "mean plan": pd.mean(1), "plans at zero": (pd <= 0).mean(1), "spread of plans": pd.std(1), "driven in 4 s": hd,
         **{f"command {c}": z["cmd"] == c for c in range(4)}, **{f"city {c}": np.char.find(z["city"].astype(str), c) >= 0 for c in ("vegas", "pittsburgh", "boston", "one-north")}}
    names = list(F); X = np.stack([np.asarray(F[x], np.float64) for x in names], 1); drv = np.array(["_".join(x.split("_")[:2]) for x in z["log"].astype(str)]); return dict(X=np.nan_to_num(X), names=names, drv=drv, q=q, log=z["log"].astype(str))
def wb(d, w, g, B=2000, seed=0):
    u, k = np.unique(g, return_inverse=True); a = np.bincount(k, w * d, len(u)); b = np.bincount(k, w, len(u)); r = np.random.default_rng(seed).integers(0, len(u), (B, len(u))); v = a[r].sum(1) / np.maximum(b[r].sum(1), 1e-9); return a.sum() / b.sum(), *np.percentile(v, [2.5, 97.5])
f = lambda e: "%+.2f [%+.2f, %+.2f]" % tuple(e)
if __name__ == "__main__":
    S, D = load("heldx"), load("d"); known = {}
    for s in ("train", "x", "e"): known[s] = set("_".join(x.split("_")[:2]) for x in np.load(W + f"pack2_{s}.npz")["log"].astype(str))
    e = S["q"]["Xf0"]["PDMS"] - S["q"]["Bf0"]["PDMS"]; dd = D["q"]["Xf0"]["PDMS"] - D["q"]["Bf0"]["PDMS"]; O = {}
    print("known readings: simulated", f(wb(e, np.ones(len(e)), S["drv"])), "| D", f(wb(dd, np.ones(len(dd)), D["log"])))
    real = np.isin(S["drv"], list(known["train"] | known["x"])); sim = np.isin(S["drv"], list(known["e"]))
    for t, w in (("drive has recorded scenes in training", real), ("drive has none", ~real), ("drive has simulated scenes in training", sim), ("drive has no simulated ones", ~sim)):
        if w.sum() > 20: print("held-back simulated scenes, %-40s %5d scenes %3d drives" % (t, w.sum(), len(set(S["drv"][w]))), f(wb(e[w], np.ones(w.sum()), S["drv"][w])))
    X = np.concatenate([S["X"], D["X"]]); y = np.r_[np.ones(len(e)), np.zeros(len(dd))]; g = np.r_[S["drv"], D["drv"]]; u = np.unique(g); fold = np.random.default_rng(0).permutation(len(u)) % 5; fo = fold[np.searchsorted(u, g)]
    import torch; torch.set_num_threads(4); mu, sd = X.mean(0), X.std(0) + 1e-6; Xt = torch.tensor(np.clip((X - mu) / sd, -6, 6), dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    def auc(y, p): r = np.argsort(np.argsort(p)) + 1.; a, b = y.sum(), (1 - y).sum(); return (r[y > 0].sum() - a * (a + 1) / 2) / (a * b)
    def fit(t, h, seed):
        torch.manual_seed(seed); m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05); i = torch.tensor(np.flatnonzero(t)); pw = torch.tensor(float((yt[i] == 0).sum() / (yt[i] == 1).sum()))
        for ep in range(12):
            for b in i[torch.randperm(len(i))].split(256): o.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(m(Xt[b])[:, 0], yt[b], pos_weight=pw).backward(); o.step()
        m.eval()
        with torch.no_grad(): return m(Xt[torch.tensor(np.flatnonzero(h))])[:, 0].numpy()
    p = np.zeros(len(y))
    for k in range(5):
        l = np.mean([fit(fo != k, fo == k, 10 * k + j) for j in range(3)], 0); p[fo == k] = 1 / (1 + np.exp(-l))
    print("simulated or D, told apart without the picture: AUC %.3f" % auc(y, p)); p = np.clip(p, 1e-3, 1 - 1e-3); ps, pd_ = p[:len(e)], p[len(e):]
    for cap in (20., 5.):
        wd, ws = np.minimum(pd_ / (1 - pd_), cap), np.minimum((1 - ps) / ps, cap); n = lambda w: w.sum() ** 2 / (w ** 2).sum()
        print("\nweights up to %g: D like simulated: worth %.0f scenes; simulated like D: worth %.0f scenes" % (cap, n(wd), n(ws)))
        print("  %-16s %9s %12s %9s | %12s" % ("mean of", "simulated", "D weighted", "D", "sim weighted"))
        for j, nm in enumerate(S["names"]): print("  %-16s %9.2f %12.2f %9.2f | %12.2f" % (nm, S["X"][:, j].mean(), np.average(D["X"][:, j], weights=wd), D["X"][:, j].mean(), np.average(S["X"][:, j], weights=ws)))
        for t in ("PDMS", "NC", "DAC", "TTC", "EP"):
            a, b = S["q"]["Xf0"][t] - S["q"]["Bf0"][t], D["q"]["Xf0"][t] - D["q"]["Bf0"][t]
            r = {"sim": wb(a, np.ones(len(a)), S["drv"]), "D like sim": wb(b, wd, D["log"]), "D": wb(b, np.ones(len(b)), D["log"]), "sim like D": wb(a, ws, S["drv"])}; O[f"{cap} {t}"] = r
            print("  Xf0 - Bf0 %-4s" % t, " | ".join(f"{k} {f(v)}" for k, v in r.items()))
        for m in ("planner", "Bf0", "Mf0", "Xf0"): print("  level %-8s sim %.2f | D like sim %.2f | D %.2f | sim like D %.2f" % (m, S["q"][m]["PDMS"].mean(), np.average(D["q"][m]["PDMS"], weights=wd), D["q"][m]["PDMS"].mean(), np.average(S["q"][m]["PDMS"], weights=ws)))
    h = np.quantile(pd_, [0, .5, .8, .9, .95, .98, 1]); print("\nD by likeness to simulated")
    for a, b in zip(h[:-1], h[1:]): w = (pd_ >= a) & ((pd_ < b) | (b == h[-1])); print("  p %.2f to %.2f %5d scenes, planner %.1f, Bf0 %.1f, Xf0 - Bf0" % (a, b, w.sum(), D["q"]["planner"]["PDMS"][w].mean(), D["q"]["Bf0"]["PDMS"][w].mean()), f(wb(dd[w], np.ones(w.sum()), D["log"][w])))
    json.dump(O, open(W + "PICTURE.json", "w"), indent=1)
