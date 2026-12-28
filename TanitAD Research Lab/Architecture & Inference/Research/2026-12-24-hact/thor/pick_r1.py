"""pick_r1.py : ways to pick from the stored scores of HAct 2 (Bf0) on R1 (2,089 scenes, the selection set), processor only, no model runs. Nothing here is a claim: what is chosen here is read on D under a card of its own.
pick = the plan with the highest SMOOTHED(score - SAY_SCALE * c * doubt) - SAY_SCALE * e * metres from HAct 2's own goals.
sets: F = own goals + fixed shapes, U = F and the planner's plans; h = width in metres of the mean over near plans (0 = none)."""
import glob, itertools, json, os, sys, time
import numpy as np
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
from tanitad.models import hact2 as M
P = np.load(W + "pack2_r1s0.npz"); N, v, log = len(P["log"]), P["v0"].astype(float), P["log"].astype(str); r = np.arange(N); X = np.load(R + "work/pack_r1s0.npz"); human = X["human"].astype(float); assert np.array_equal(X["token"].astype(str), P["token"].astype(str))
fs = [np.load(f) for f in sorted(glob.glob(Q + "freer1_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}
G = S["goals"][..., :2].astype(float); human = human[..., :2]; K3 = [3, 5, 7]; print("goals", G.shape, "human", human.shape, "plans", S["plans"].shape, flush=True)
doubt = lambda k: 1 - S[k + "_ok"][..., 0] * S[k + "_ok"][..., 1] * S[k + "_ok"][..., 2]
C, HW, EE = (0.0, 0.5, 1.2, 2.0, 3.5, 6.0), (0.0, 0.3, 0.6, 1.0), (0.0, 0.003, 0.006, 0.012, 0.025, 0.05, 0.1)
plans = np.concatenate([S["plans"], P["fan"]], 1).astype(float); sco = np.concatenate([S["F_score"], S["PL_score"]], 1).astype(float); dou = np.concatenate([doubt("F"), doubt("PL")], 1).astype(float); nF = S["plans"].shape[1]
rules = [(s, c, h, e) for s in "FU" for c in C for h in HW for e in EE]; pick = np.zeros((N, len(rules)), int); t0 = time.time()
for q in range(N):
    p = plans[q]; far = np.linalg.norm(p[:, K3] - G[q], axis=-1).mean(1); d = np.linalg.norm(p[:, None, :6] - p[None, :, :6], axis=-1).mean(-1); j = 0; ok = np.isfinite(sco[q])
    base = {c: np.where(ok, np.where(ok, sco[q], 0) - M.SAY_SCALE * c * dou[q], np.nan) for c in C}
    for s in "FU":
        n = nF if s == "F" else len(p); w = {h: np.exp(-0.5 * (d[:n, :n] / h) ** 2) * ok[None, :n] for h in HW if h}
        for c in C:
            b = base[c][:n]; z = np.where(ok[:n], b, 0)
            for h in HW:
                y = b if h == 0 else np.where(ok[:n], w[h] @ z / np.maximum(w[h].sum(1), 1e-12), np.nan)
                for e in EE: pick[q, j] = np.nanargmax(y - M.SAY_SCALE * e * far[:n]); j += 1
    if q % 400 == 0: print(q, round(time.time() - t0), "s", flush=True)
ad = nF + S["adopted"].argmax(1); allp = np.concatenate([ad[:, None], pick], 1); u = [np.unique(a) for a in allp]; m = max(map(len, u)); U = np.stack([np.concatenate([a, np.full(m - len(a), a[0])]) for a in u]); print("different picks per scene, most", m, "mean", round(np.mean(list(map(len, u))), 1), flush=True)
from tanitad.refs import refcv10_labeller as RL
mc = os.environ["HACT_METRIC_CACHE"]; lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=m, max_fail_frac=0.0, min_sets_for_fail_check=1)
Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{mc}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in range(i, min(N, i + 200))], plans[np.arange(i, min(N, i + 200))[:, None], U[i:i + 200]])[0] for i in range(0, N, 200)]); lab.close()
sc = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; at = np.stack([np.searchsorted(u[q], allp[q]) for q in range(N)]); s = np.take_along_axis(sc, at, 1); t = np.take_along_axis(Y, at[..., None], 1)
np.savez(Q + "pick_r1.npz", rules=np.array([str(x) for x in rules]), pick=pick, adopted=ad, score=s, terms=t)
err = lambda a, k: np.linalg.norm(plans[r[:, None], a][:, :, k] - human[:, None, k], axis=-1); e4, e6 = err(allp, 5), err(allp, 7); g4, g6 = np.linalg.norm(G[:, 1] - human[:, 5], axis=-1), np.linalg.norm(G[:, 2] - human[:, 7], axis=-1)
_, g = np.unique(log, return_inverse=True); n = np.bincount(g); B = np.random.default_rng(0).integers(0, len(n), (2000, len(n))); ci = lambda x: [round(float(q), 2) for q in (x.mean(), *np.quantile(np.bincount(g, x)[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
out = {"own goals off the human path, 4 s and 6 s, m": [round(float(np.nanmean(x)), 3) for x in (g4, g6)], "rows": {}}
for j, k in enumerate(["adopted"] + [str(x) for x in rules]): out["rows"][k] = {"score": round(float(s[:, j].mean()), 3), "minus adopted": ci(s[:, j] - s[:, 0]), "terms": [round(float(x), 4) for x in t[:, j].mean(0)], "off human 4 s": round(float(np.nanmean(e4[:, j])), 3), "off human 6 s": round(float(np.nanmean(e6[:, j])), 3)}
json.dump(out, open(Q + "pick_r1.json", "w"), indent=1); print(out["own goals off the human path, 4 s and 6 s, m"]); print("adopted", out["rows"]["adopted"])
for k, x in sorted(out["rows"].items(), key=lambda q: -q[1]["score"])[:25]: print(k, x)
print("ZZPICKR1_DONE", round(time.time() - t0), "s")
