"""The eight points of a stored plan are at 0.5, 1, 1.5, 2, 3, 4, 5 and 6 s. A first version (2026-12-27 17:50Z) put them half a second apart; its numbers do not hold. Control: the driven path itself must score like a person (above 90).
goalplans.py LOOK.npz WORKERS: plans built from HAct 2's own goals (places at 2, 4, 6 s that it reads off the picture), no planner. Scenes = those of LOOK (hact2_read.py look on D), official scores, CPU.
H = 149: the way through the goals, x10 paces (-1.5 .. +1.8 m/s2 on top), x5 places across (-1.2 .. 1.2 m at 4 s), x3 bends (0.85, 1, 1.15 of the goals' way across). E = 149 fixed shapes with varied pace (fixed2.py). PL = the planner's 149."""
import sys, os, json, glob, time
import numpy as np, torch
LK, WK = np.load(sys.argv[1]), int(sys.argv[2]); W = "/home/nvidia/hact/work2/"; sys.path[:0] = ["/home/nvidia/hact/p/tree/stack", "/home/nvidia/hact/p/tree/stack/scripts"]; torch.set_num_threads(3)
from tanitad.refs import refcv10_labeller as RL
import hact_data as D
P = np.load(W + "pack2_d.npz"); at = {str(t): i for i, t in enumerate(P["token"])}; idx = np.array([at[str(t)] for t in LK["token"]]); N = len(idx); log, v = P["log"], P["v0"][idx].astype(float); F2 = np.load("/home/nvidia/hact/p/fixed2.npz"); T = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
def way(g, v0, bend):
    """places at 0, 0.1 .. 8 s through the goals: cubic in time with the speeds at both ends of every piece; after 6 s straight on"""
    t = np.array([0.0, 2, 4, 6]); p = np.concatenate([[[0.0, 0.0]], g[:, :2] * [1, bend]]); m = np.empty((4, 2)); m[0] = [v0, 0]
    for i in (1, 2): m[i] = (p[i + 1] - p[i - 1]) / 4
    m[3] = (p[3] - p[2]) / 2; u = np.arange(0, 6.001, 0.1); k = np.minimum((u // 2).astype(int), 2); s = (u - 2 * k)[:, None] / 2
    q = (2 * s**3 - 3 * s**2 + 1) * p[k] + (s**3 - 2 * s**2 + s) * 2 * m[k] + (-2 * s**3 + 3 * s**2) * p[k + 1] + (s**3 - s**2) * 2 * m[k + 1]
    return q
def fan(g, v0):
    out = []
    for bend in (1.0, 0.85, 1.15):
        q = way(g, v0, bend); d = np.linalg.norm(np.diff(q, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(d)]) + np.arange(len(q)) * 1e-6; e = q[-1] - q[-6]; e = e / np.linalg.norm(e) if np.linalg.norm(e) > 0.3 else np.array([1.0, 0.0])
        st = np.gradient(q, axis=0); st = np.where(np.linalg.norm(st, axis=1, keepdims=True) > 0.02, st, e); nrm = np.stack([-st[:, 1], st[:, 0]], 1) / np.linalg.norm(st, axis=1, keepdims=True)
        sT = np.interp(T, np.arange(0, 6.001, 0.1), s)
        for a in (0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5):
            w = np.maximum.accumulate(np.maximum(sT + 0.5 * a * T**2, 0)); c = np.stack([np.interp(w, s, q[:, i]) + np.maximum(w - s[-1], 0) * e[i] for i in (0, 1)], -1); n_ = np.stack([np.interp(w, s, nrm[:, i]) for i in (0, 1)], -1)
            for o in (0.0, 0.6, -0.6, 1.2, -1.2): r = np.clip(w / 25.0, 0, 1); out.append(c + n_ * (o * r * r * (3 - 2 * r))[:, None])
    return np.asarray(out[:149], np.float32)
g = LK["one_goals"].astype(float); H = np.stack([fan(a, b) for a, b in zip(g, v)]); b = np.minimum((v // 2).astype(int), max(int(k[1:]) for k in F2.files if k[0] == "E")); hu = P["log_xy"][idx][:, [0, 1, 2, 3, 5, 7, 9, 11]]
need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]
lab = RL.OnlineLabeller(backend="pdm", workers=WK, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
meta = [{"log_name": str(log[i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{log[i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in idx]
def score(f): y, mk, _ = lab.label(meta, f.astype(np.float64)); assert (mk > 0).all(); return y
t = time.time(); Y = {"PL": P["terms"][idx].astype(float), "H": score(H), "E": score(np.stack([F2[f"E{q}"] for q in b]))}; lab.close(); Y["H + E"] = np.concatenate([Y["H"], Y["E"]], 1); print("scored", round(time.time() - t), "s", N, "scenes", flush=True)
S = {k: 100 * D.pdms(y) for k, y in Y.items()}; u, inv = np.unique(log[idx], return_inverse=True); n = np.bincount(inv); R = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
def ci(x): s = np.bincount(inv, x); q = s[R].sum(1) / n[R].sum(1); return [round(float(a), 2) for a in (x.mean(), *np.percentile(q, [2.5, 97.5]))]
out = {"goal misses, m": [round(float(np.linalg.norm(g[:, i, :2] - P["log_xy"][idx, j], axis=1)[P["log_ok"][idx, j]].mean()), 2) for i, j in enumerate((3, 7, 11))]}
for k, s in S.items(): j = s.argmax(1); out[k] = {"best": ci(s.max(1)), "minus PL": ci(s.max(1) - S["PL"].max(1)), "at least 95": round(float((s.max(1) >= 95).mean()), 3), "mean plan": round(float(s.mean()), 1), "best plan's terms": [round(float(a), 3) for a in Y[k][np.arange(N), j].mean(0)]}
out["the way through the goals itself"] = ci(S["H"][:, 0]); out["PL's own pick"] = ci(S["PL"][np.arange(N), P["pick"][idx]]); out["nearest to the driven path, m"] = {k: round(float(np.linalg.norm(f - hu[:, None], axis=-1).mean(-1).min(1).mean()), 2) for k, f in (("PL", P["fan"][idx]), ("H", H))}
for k, x in out.items(): print("  ", k, x)
json.dump(dict(out, n=N, recordings=len(u)), open("/home/nvidia/hact/p/goalplans.json", "w"), indent=1); np.savez("/home/nvidia/hact/p/goalplans.npz", idx=idx, H=H, **{f"Y_{k}": y for k, y in Y.items()}); print("ZZGOALPLANS done")
