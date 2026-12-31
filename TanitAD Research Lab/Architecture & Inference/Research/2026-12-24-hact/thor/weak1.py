"""Where HAct PL's missing points are, on R1 and R2 (never navtest). Counterfactuals: how much would perfect knowledge of one term be worth; what each failure costs; what following the command costs."""
import sys, numpy as np
W = "/home/nvidia/hact/work/"; T = open("/home/nvidia/hact/TREE_NT").read().strip(); sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact_read as R
N = ("NC", "DAC", "TTC", "C", "EP")
def ci(d, l, n=2000):
    u, i = np.unique(l, return_inverse=True); S = np.bincount(i, d); C = np.bincount(i); r = np.random.default_rng(0).integers(0, len(u), (n, len(u))); x = S[r].sum(1) / C[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
for s in ("r1s0", "r2"):
    P = np.load(W + f"pack_{s}.npz"); t = P["terms"].astype(np.float64); key = P["key"]; ok = np.isfinite(key); pd = R.TR_pdms(t); log = P["log"].astype(str); n = len(t); i = np.arange(n)
    I = [np.load(W + f"infer/PL{q}_{s}.npz") for q in "01"]; res = [z["res"] for z in I]; sub = [z["sub"].astype(np.float64) for z in I]; print("==", s, n, "scenes; sub", sub[0].shape)
    pk = [R.pick(key, r) for r in res]; base = R.pick(key, None); best = np.where(ok, pd, -1).argmax(1); m = lambda ps: 100 * np.mean([pd[i, p] for p in ps], 0)
    a = m(pk); print("planner %.2f PL %.2f best %.2f" % (100 * pd[i, base].mean(), a.mean(), 100 * pd[i, best].mean()))
    # loss at PL's pick against a perfect 100: by first cause
    p = pk[0]; q = t[i, p]; L = 100 * (1 - pd[i, p]); c = np.where(q[:, 0] < 1, 0, np.where(q[:, 1] < 1, 1, np.where(q[:, 2] < 1, 2, 4)))
    print("points lost to 100, by cause:", {N[k]: round(L[c == k].sum() / n, 2) for k in (0, 1, 2, 4)}, "| scenes %", {N[k]: round(100 * (c == k)[L > 1e-6].sum() / n, 1) for k in (0, 1, 2, 4)})
    # HAct's own five predictions per plan (mean over levels if there are levels)
    S = [x.mean(-2) if x.ndim == 4 and x.shape[-2] == 3 else x for x in sub]; S = [x if x.ndim == 3 else x.reshape(n, 149, -1, 5).mean(2) for x in S]
    comb = lambda x: x[..., 0] * x[..., 1] * (5 * x[..., 4] + 5 * x[..., 2] + 2 * x[..., 3]) / 12; sel = lambda v: np.where(ok, v, -9).argmax(1)
    e = m([sel(comb(x)) for x in S]); print("pick by HAct's own predicted score alone:", ci(e - a, log))
    z = R.std64(key)
    for name, ks in (("NC", [0]), ("DAC", [1]), ("TTC", [2]), ("EP", [4]), ("NC+TTC", [0, 2]), ("NC+DAC+TTC", [0, 1, 2]), ("DAC+EP", [1, 4])):
        v = []
        for x in S:
            y = x.copy(); y[..., ks] = t[..., ks]; v.append(sel(comb(y)))
        print(f"  perfect {name:11s} the rest HAct's: against PL's pick {ci(m(v) - a, log)}")
    for k in (0, 1, 2):
        y, h = t[..., k][ok] < 1, S[0][..., k][ok]; o = np.argsort(h, kind="stable"); rk = np.empty(len(o)); rk[o] = np.arange(len(o)); pos = y.sum(); auc = 1 - (rk[y].sum() - pos * (pos - 1) / 2) / (pos * (len(y) - pos)); print(f"  {N[k]}: plans failing {100 * y.mean():.1f} %, AUC over all plans {auc:.3f}")
    print("  EP: mean abs error of the prediction", round(float(np.abs(S[0][..., 4] - t[..., 4])[ok].mean()), 3), "spread of truth within a scene", round(float(np.mean([t[j, ok[j], 4].std() for j in range(0, n, 7)])), 3))
