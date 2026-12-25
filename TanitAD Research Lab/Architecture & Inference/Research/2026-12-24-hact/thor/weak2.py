"""What can be had without training, and what the human-likeness and command weaknesses are made of. R1 (both planner seeds) and R2; weights are chosen on one half of the logs and read on the other."""
import sys, numpy as np
W = "/home/nvidia/hact/work/"; T = open("/home/nvidia/hact/TREE_NT").read().strip(); L = "/home/nvidia/r8ns/nt/launch_tree_r10rl_b941030da7dc/stack"; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact_read as R
def ci(d, l, n=2000):
    u, i = np.unique(l, return_inverse=True); S = np.bincount(i, d); C = np.bincount(i); r = np.random.default_rng(0).integers(0, len(u), (n, len(u))); x = S[r].sum(1) / C[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
KT = np.array([.5, 1, 1.5, 2, 3, 4, 5, 6])
for s in ("r1s0", "r2"):
    P = np.load(W + f"pack_{s}.npz"); t = P["terms"].astype(np.float64); key = P["key"]; ok = np.isfinite(key); pd = R.TR_pdms(t); log = P["log"].astype(str); n = len(t); i = np.arange(n); fan = P["fan"].astype(np.float64); hum = P["human"].astype(np.float64); cmd = P["cmd"]
    g = lambda r: np.load(W + f"infer/{r}_{s}.npz"); Z = {r: g(r) for r in ("PL0", "PL1", "P0", "P1", "A0", "A1")}; rs = {r: z["res"].astype(np.float64).sum(-1) for r, z in Z.items()}; z = R.std64(key); sel = lambda v: np.where(ok, v, -1e9).argmax(1)
    pl = (pd[i, sel(z + rs["PL0"])] + pd[i, sel(z + rs["PL1"])]) / 2 * 100; print("==", s, "PL %.2f planner %.2f" % (pl.mean(), 100 * pd[i, sel(z)].mean()))
    ens = lambda k, w=1.0: 100 * pd[i, sel(z + w * np.mean([rs[r] for r in k], 0))]
    print("two PL seeds together", ci(ens(("PL0", "PL1")) - pl, log), "| P and PL, four runs", ci(ens(("PL0", "PL1", "P0", "P1")) - pl, log))
    cb = np.mean([(lambda x: np.log(np.maximum(x[..., 0], 1e-3)) + np.log(np.maximum(x[..., 1], 1e-3)) + np.log(np.maximum((5 * x[..., 4] + 5 * x[..., 2] + 2 * x[..., 3]) / 12, 1e-3)))(Z[r]["sub"].astype(np.float64)) for r in ("PL0", "PL1")], 0)
    half = np.array([hash_ % 2 for hash_ in (sum(map(ord, l)) for l in log)]) == 0; e = np.mean([rs["PL0"], rs["PL1"]], 0); out = np.empty(n)
    for a, b in ((half, ~half), (~half, half)):
        best = max(((100 * pd[i, sel(w0 * z + w1 * e + w2 * cb)][a].mean(), w0, w1, w2) for w0 in (.25, .5, 1) for w1 in (.5, 1, 2) for w2 in (0, .25, .5, 1, 2)))
        out[b] = (100 * pd[i, sel(best[1] * z + best[2] * e + best[3] * cb)])[b]; print("   chosen on one half", [round(x, 2) for x in best])
    print("own sub-scores mixed in, read on the other half", ci(out - pl, log))
    # human-likeness: is it the price of the score, or free?
    d6 = np.linalg.norm(np.where(np.isfinite(hum[:, None, :, :2]), 0, np.nan) + 0 * fan, axis=-1); at4 = 5; end = fan[:, :, at4]; he = hum[:, 7, :2]; dist = np.linalg.norm(end - he[:, None], axis=-1); dist[~ok] = np.inf
    pb = np.where(ok, pd, -1); mx = pb.max(1); p0 = sel(z); p1 = sel(z + rs["PL0"]); top = pb >= mx[:, None] - 0.005; tie = np.where(top, dist, np.inf).argmin(1); near = dist.argmin(1); ah = lambda p: end[i, p, 0] - he[:, 0]
    for nm, p in (("planner", p0), ("PL", p1), ("best score, first found", mx.argmax() * 0 + pb.argmax(1)), ("best score, nearest to human", tie), ("nearest to human", near)): print(f"  {nm:30s} score {100 * pd[i, p].mean():.2f} | end after 4 s off the human by {np.mean(dist[i, p]):.2f} m, further ahead {np.mean(ah(p)):+.2f} m, sideways off {np.mean(np.abs(end[i, p, 1] - he[:, 1])):.2f} m")
    print("  plans within half a point of the best: median", int(np.median(top.sum(1))), "| scenes with at least 5:", round(float((top.sum(1) >= 5).mean()), 3))
    # price of a human term: among the plans PL rates nearly as high, take the one closest to the planner's own first choice / to the command
    sc = z + e; sm = np.where(ok, sc, -1e9); order = np.sort(sm, 1)[:, ::-1]
    # turn command: heading of the plan's last stretch and sideways offset, as the reader's rule cannot be imported light: use sign of sideways position at 4 s
    for c, sg in ((0, 1), (2, -1)):
        w = cmd == c; side = lambda p: sg * end[i, p, 1]; print("  command", "left " if c == 0 else "right", int(w.sum()), "wrong way or straight on (under 1 m sideways): human %.1f %% planner %.1f %% PL %.1f %% best %.1f %%" % tuple(100 * np.mean(x[w] < 1.0) for x in (sg * he[:, 1], side(p0), side(p1), side(tie))))
