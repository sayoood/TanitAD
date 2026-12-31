"""EXPLORATORY, post hoc: the path reader against HAct's own safety estimate on the same 3,000 scenes of R2, by the rule in EXPECTATION_DIAG.txt; then what its safety would do for the choice of plan
(strength chosen on 30 training logs the reader never fitted). Paired bootstrap over logs, B 2,000."""
import numpy as np
exec(open("/home/nvidia/hact/diag2_read.py").read().split("for s, tag in")[0]); D = f"{W}/patch26"; ARMS = ("geom", "foreign", "c4x10", "c8x20", "c26x64"); T3 = ("NC", "DAC", "TTC")
def scene_auc(p, y, ok):                                                   # p high = safe
    o = np.full(len(p), np.nan)
    for i in range(len(p)):
        a, t = p[i][ok[i]], y[i][ok[i]] >= .999
        if t.all() or not t.any(): continue
        r = avg_rank(a); n1 = t.sum(); o[i] = (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(a) - n1))
    return o
def bt(d, log): m = np.isfinite(d); return boot(1000 * d[m], log[m]) + f" n {int(m.sum())}"
def get(s, tag, rows):
    P = np.load(f"{W}/pack_{s}.npz"); P = {k: P[k][rows] for k in ("token", "key", "terms", "log", "pick")}; P["log"] = P["log"].astype(str); P["H"] = {}
    for r in ("V0", "V1", "B0", "B1"):
        try: I = np.load(f"{W}/infer/{r}_{tag}.npz")
        except FileNotFoundError: continue
        assert np.array_equal(I["token"][rows], P["token"]); P["H"][r] = (I["res"][rows].astype(np.float64).sum(-1), I["sub"][rows].astype(np.float32))
    return P
R2, VA = get("r2", "r2", np.load(f"{D}/r2_rows.npy")), get("train", "train6000", np.load(f"{D}/val_rows.npy"))
Q = {a: [np.load(f"{D}/pred_{a}_{s}.npz") for s in (0, 1)] for a in ARMS}
b, ok = std(R2["key"]); log = R2["log"]; A = {}
for r, (_, sub) in R2["H"].items(): A[r] = [scene_auc(sub[..., j], R2["terms"][..., j], ok) for j in range(3)]
for a in ARMS:
    for s in (0, 1): A[f"{a}{s}"] = [scene_auc(1 - Q[a][s]["r2"][..., j], R2["terms"][..., j], ok) for j in range(3)]
mean = lambda *k: [np.mean([A[q][j] for q in k], 0) for j in range(3)]
G = {"HAct V": mean("V0", "V1"), "HAct B": mean("B0", "B1"), **{a: mean(a + "0", a + "1") for a in ARMS}}
print("within-scene AUC (1 = every safe plan above every unsafe one), mean of two seeds"); [print(f"  {k:8s}", *(f"{t} {np.nanmean(v[j]):.4f}" for j, t in enumerate(T3)), "| per seed DAC", *(round(float(np.nanmean(A[q][1])), 4) for q in A if q[:-1] == {"HAct V": "V", "HAct B": "B"}.get(k, k))) for k, v in G.items()]
print("differences in thousandths of AUC [95 %]")
for x, y in (("c26x64", "HAct V"), ("c8x20", "HAct V"), ("c4x10", "HAct B"), ("c26x64", "c8x20"), ("c8x20", "c4x10"), ("geom", "HAct V"), ("foreign", "geom")): print(f"  {x} minus {y}:", *(f"{t} {bt(G[x][j] - G[y][j], log)}" for j, t in enumerate(T3)), sep="  ")
print("visible share of plan points", round(float(Q["c26x64"][0]["r2_vis"].mean()), 3))
def gain(P, extra, w, hres):
    bb, k = std(P["key"]); pd = pdms(P["terms"]); i = np.arange(len(pd)); p = np.where(k, bb + hres + (w * extra if w else 0), -np.inf).argmax(1); return pd[i, p] - pd[i, P["pick"]]
print("choice of plan on R2 (3,000 scenes), points of PDMS over the planner; strength from 30 unseen training logs"); WS = (0, .1, .25, .5, 1, 2, 4)
ls = lambda q: np.log(np.clip(1 - q, 1e-4, 1)).sum(-1); Z = {}
for h in ("none", "V"):
    for a in ("geom", "c4x10", "c8x20", "c26x64"):
        g = []
        for s in (0, 1):
            hv, hr = (VA["H"][f"V{s}"][0], R2["H"][f"V{s}"][0]) if h == "V" else (0., 0.); val = [gain(VA, ls(Q[a][s]["val"]), w, hv).mean() for w in WS]; w = WS[int(np.argmax(val))]; g.append(gain(R2, ls(Q[a][s]["r2"]), w, hr)); print("  ", h, a, s, "strength", w, "val", [round(float(v), 2) for v in val])
        Z[h, a] = np.mean(g, 0); print(f"  HAct {h} + {a}: {boot(Z[h, a], log)}")
hv = np.mean([gain(R2, 0, 0, R2["H"][f"V{s}"][0]) for s in (0, 1)], 0); print("  HAct V alone:", boot(hv, log)); [print(f"  HAct V + {a} minus HAct V: {boot(Z['V', a] - hv, log)}") for a in ("geom", "c4x10", "c8x20", "c26x64")]
print("ZZDIAG6_READ_DONE")
