"""new_fit.py cut | picks | read : card H-HACT2-21, mark 4: are the picks on the new moments themselves learned? 1,000 of the 63,135 new moments drawn at random; Tp0 never saw them, Np0 trained on them. Form P at the prices chosen on R1. Processor only."""
import glob, json, os, sys
import numpy as np
H = "/home/nvidia/hact/"; W = H + "work2/"; O = H + "ug/newfit/"; RUN = ("Np0", "Tp0"); C = json.load(open(W + "free/judge_Np0/choice.json"))["price"]; SAY, NF = 4.5, 298
if sys.argv[1] == "cut":
    z = np.load(W + "pack2_o.npz"); n = len(z["token"]); i = np.sort(np.random.default_rng(21).choice(n, 1000, False)); np.savez(O + "pack.npz", **{k: (z[k][i] if z[k].shape[:1] == (n,) else z[k]) for k in z.files}); np.save(O + "rows.npy", i); print("cut", len(i), "recordings", len(set(z["log"][i])))
P = dict(np.load(O + "pack.npz")); N = len(P["token"]); r = np.arange(N)
if sys.argv[1] == "picks":
    F, I = [], []
    for u in RUN:
        L = np.load(O + f"look_{u}.npz"); assert np.array_equal(L["token"], P["token"]); s = L["F_score"].astype(float) - SAY * C[u]["P"] * (1 - L["F_ok"][..., :3].astype(float).prod(-1)); j = s.argmax(1); I.append(j); F.append(L["plans"][r, j])
    np.savez(O + "plans.npz", token=P["token"], fan=np.stack(F, 1).astype(np.float32), index=np.stack(I, 1)); print("picks", np.stack(F, 1).shape)
if sys.argv[1] == "read":
    g = [np.load(f) for f in sorted(glob.glob(O + "s/part_*[0-9].npz"))]; T = np.concatenate([q["terms"] for q in g])[np.argsort(np.concatenate([q["row"] for q in g]))].astype(float); assert len(T) == N
    tot = lambda t: 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12; A, B = tot(T[:, 0]), tot(T[:, 1]); d = A - B; U, at = np.unique(P["log"].astype(str), return_inverse=True); rng = np.random.default_rng(3)
    def boot(x, m=None):
        m = np.ones(N, bool) if m is None else m; s = np.bincount(at[m], x[m], len(U)); n = np.bincount(at[m], minlength=len(U)); k = np.where(n > 0)[0]; q = k[rng.integers(0, len(k), (4000, len(k)))]; v = s[q].sum(1) / n[q].sum(1); return "%+.2f [%+.2f, %+.2f]" % (x[m].mean(), *np.percentile(v, [2.5, 97.5]))
    best = tot(P["terms"].astype(float)).max(1)
    print("%d new moments, %d recordings: Np0 (trained on them) %.2f, Tp0 (never saw them) %.2f, %s; best of the planner's 149 plans %.2f" % (N, len(U), A.mean(), B.mean(), boot(d), best.mean()))
    for j, k in enumerate(("NC", "DAC", "TTC", "C", "EP")): print("   ", k, "%.2f %.2f %s" % (100 * T[:, 0, j].mean(), 100 * T[:, 1, j].mean(), boot(100 * (T[:, 0, j] - T[:, 1, j]))))
    c = P["city"].astype(str); [print("   ", k, (c == k).sum(), "%.2f %.2f %s" % (A[c == k].mean(), B[c == k].mean(), boot(d, c == k))) for k in np.unique(c)]
    xy, ok, v = P["log_xy"].astype(float)[:, 7], P["log_ok"][:, 7].astype(bool), P["v0"].astype(float); dev = np.hypot(xy[:, 0] - 4 * v, xy[:, 1]); st = (v < .5) & (np.hypot(*xy.T) < 2); kind = np.where(st | (dev < 1), "C", np.where(dev < 3, "B", "A")); kind[~ok] = "?"
    [print("    kind", k, (kind == k).sum(), "%.2f %.2f %s" % (A[kind == k].mean(), B[kind == k].mean(), boot(d, kind == k))) for k in "ABC" if (kind == k).sum() > 4]
    w = best <= 0; print("    moments without any passing plan of the planner: %d; Np0 %.2f Tp0 %.2f" % (w.sum(), A[w].mean() if w.any() else -1, B[w].mean() if w.any() else -1)); print("ZZNEWFIT_READ")
