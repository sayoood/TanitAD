"""own_know.py : does HAct 2 (Bf0) judge plans of its own as well as the planner's? The 481 scenes of D that were left out of the cards H-HACT2-16 to -19, all 447 plans scored by the official scorer. Processor only, nothing is chosen here."""
import glob, json, os, sys
import numpy as np
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
P = np.load(W + "pack2_d.npz"); fs = [np.load(f) for f in sorted(glob.glob(Q + "freed_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort()
i = np.unique(np.concatenate([np.load(Q + q)["idx"] for q in ("pickplans.npz", "fixed.npz")])); S = {k: np.concatenate([f[k] for f in fs])[o][i] for k in ("plans", "F_score", "PL_score", "F_ok", "PL_ok", "F_ep", "PL_ep")}; log, tok, v = P["log"][i].astype(str), P["token"][i].astype(str), P["v0"][i].astype(float); N = len(i)
K = np.concatenate([S["plans"], P["fan"][i]], 1).astype(np.float64); sets = {"through its own goals": slice(0, 149), "fixed shapes": slice(149, 298), "the planner's": slice(298, 447)}; print(N, "scenes", K.shape, flush=True)
if os.path.exists(Q + "own_know.npz"): Y = np.load(Q + "own_know.npz")["terms"]
else:
    from tanitad.refs import refcv10_labeller as RL
    mc = os.environ["HACT_METRIC_CACHE"]; lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=K.shape[1], max_fail_frac=0.0, min_sets_for_fail_check=1)
    Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(tok[q]), "path": glob.glob(f"{mc}/{log[q]}/*/{tok[q]}/metric_cache.pkl")[0]} for q in range(a, min(N, a + 40))], K[a:a + 40])[0] for a in range(0, N, 40)]); lab.close(); np.savez(Q + "own_know.npz", idx=i, terms=Y)
true = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; sco = np.concatenate([S["F_score"], S["PL_score"]], 1).astype(float); ok = np.concatenate([S["F_ok"], S["PL_ok"]], 1)[..., :3].astype(float); fin = np.isfinite(sco)      # ok: on the road, no collision, distance in time; terms: no collision, road, distance, comfort, progress
said = {"no collision": (ok[..., 1], Y[..., 0] >= 1), "on the road": (ok[..., 0], Y[..., 1] >= 1), "time to collision": (ok[..., 2], Y[..., 2] >= 1)}


def auc(p, y):
    a = np.argsort(np.argsort(p, kind="stable"), kind="stable") + 1.0; n1 = y.sum(); n0 = len(y) - n1; return float((a[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")


out = {}; r = np.arange(N); u, g = np.unique(log, return_inverse=True); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); n = np.bincount(g); ci = lambda x: [round(float(q), 2) for q in (x.mean(), *np.quantile(np.bincount(g, x)[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
for k, s in {**sets, "all 447": slice(0, 447)}.items():
    f, t = np.where(fin[:, s], sco[:, s], -np.inf), true[:, s]; top = np.argsort(-f, 1)[:, :16]; pt = np.take_along_axis(t, top, 1); e = {"mean true score of all plans": round(float(t[fin[:, s]].mean()), 1), "best plan": ci(np.where(fin[:, s], t, 0).max(1)), "picked": ci(t[r, f.argmax(1)]), "mean of the 16 it likes best": round(float(pt.mean()), 2)}
    for c, (p, y) in said.items():
        p, y, m = p[:, s], y[:, s], fin[:, s]; z = np.take_along_axis(p, top, 1), np.take_along_axis(y, top, 1); e[c] = {"holds": round(float(y[m].mean()), 3), "said": round(float(p[m].mean()), 3), "AUC": round(auc(p[m], y[m]), 4), "Brier": round(float(((p - y)[m] ** 2).mean()), 4), "in its 16 best: holds": round(float(z[1].mean()), 4), "said there": round(float(z[0].mean()), 4)}
    out[k] = e; print("==", k); [print("  ", a, b) for a, b in e.items()]
a, b = np.where(fin, sco, -np.inf), true; print("picked from own goals minus from the planner's", ci(b[r, a[:, :149].argmax(1)] - b[r, 298 + a[:, 298:].argmax(1)])); json.dump(out, open(Q + "own_know.json", "w"), indent=1); print("ZZOWNKNOW_DONE")
