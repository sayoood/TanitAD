"""EXPLORATORY, post hoc, CPU. Diagnosis 10 (does the finished state still hold the safety information?): the pooled reader against the path reader and HAct on the same 3,000 scenes of R2, by the rule in EXPECTATION_DIAG10.txt. Paired bootstrap over logs, B 2,000."""
import numpy as np
exec(open("/home/nvidia/hact/diag2_read.py").read().split("for s, tag in")[0]); D = f"{W}/patch26"; ARMS = ("pool8x20", "state_V0", "state_V1"); T3 = ("NC", "DAC", "TTC")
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
G = {"HAct V": mean("V0", "V1"), "HAct B": mean("B0", "B1"), **{a: mean(a + "0", a + "1") for a in ARMS}, "state": mean("state_V00", "state_V01", "state_V10", "state_V11")}
print("within-scene AUC, mean of two seeds"); [print(f"  {k:14s}", *(f"{t} {np.nanmean(v[j]):.4f}" for j, t in enumerate(T3))) for k, v in G.items()]
print("differences in thousandths of AUC [95 %]")
for x, y in (("state", "HAct V"), ("pool8x20", "state"), ("pool8x20", "HAct V")): print(f"  {x} minus {y}:", *(f"{t} {bt(G[x][j] - G[y][j], log)}" for j, t in enumerate(T3)), sep="  ")
print("ZZDIAG10_READ_DONE")
