"""The eight points of a stored plan are at 0.5, 1, 1.5, 2, 3, 4, 5 and 6 s. A first version (2026-12-27 17:50Z) put them half a second apart; its numbers do not hold. Control: the driven path itself must score like a person (above 90).
fixed2.py WORKERS: the same 240 scenes as fixed.py; plans that need no picture, now with the pace varied: shapes somebody drove at this speed, each with 0, +-0.3, +-0.7, +1.2 m/s2 on top along its own path.
E = 149 (about 25 shapes x 6), G = 596 (about 100 x 6). Which part of the score the best plan of a set loses is printed too (share of scenes in which each term is below 1)."""
import sys, os, json, glob, time
import numpy as np, torch
WK = int(sys.argv[1]); W = "/home/nvidia/hact/work2/"; sys.path[:0] = ["/home/nvidia/hact/p/tree/stack", "/home/nvidia/hact/p/tree/stack/scripts"]; torch.set_num_threads(3)
from tanitad.refs import refcv10_labeller as RL
import hact_data as D
Z = np.load("/home/nvidia/hact/p/fixed.npz"); idx = Z["idx"]; N = len(idx); P = np.load(W + "pack2_d.npz"); log = P["log"]; v = P["v0"][idx]; b = np.minimum((v // 2).astype(int), 6)
ACC = (0.0, 0.3, 0.7, 1.2, -0.3, -0.7); T = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
def paced(F, v0):
    """[K, 8, 2] -> [K x 6, 8, 2]: the same shape, driven with a little more or less push; beyond its end a path goes straight on"""
    out = []
    for p in F:
        q = np.concatenate([[[0.0, 0.0]], p]); d = np.linalg.norm(np.diff(q, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(d)]); e = q[-1] - q[-2]; e = e / max(np.linalg.norm(e), 1e-6) if np.linalg.norm(e) > 0.05 else np.array([1.0, 0.0])
        for a in ACC:
            w = s[1:] + 0.5 * a * T ** 2; w = np.maximum.accumulate(np.maximum(w, 0)); k = s + np.arange(9) * 1e-6
            out.append(np.stack([np.interp(w, k, q[:, i]) + np.maximum(w - s[-1], 0) * e[i] for i in (0, 1)], -1))
    return np.asarray(out, np.float32)
rg = np.random.default_rng(3); E, G = {}, {}
for q in np.unique(b):
    B, C = Z[f"B{q}"], Z[f"C{q}"]
    def pick(F, k):                                                                 # k shapes far from each other
        x = F.reshape(len(F), -1); i = [int(np.linalg.norm(x - x.mean(0), axis=1).argmin())]; m = np.linalg.norm(x - x[i[0]], axis=1)
        for _ in range(k - 1): j = int(m.argmax()); i.append(j); m = np.minimum(m, np.linalg.norm(x - x[j], axis=1))
        return np.array(i)
    E[q], G[q] = paced(B[pick(B, 25)], None)[:149], paced(C[pick(C, 100)], None)[:596]
need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]
lab = RL.OnlineLabeller(backend="pdm", workers=WK, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
meta = [{"log_name": str(log[i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{log[i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in idx]
def score(fan): y, mk, _ = lab.label(meta, fan.astype(np.float64)); assert (mk > 0).all(); return y
t = time.time(); Y = {"PL": P["terms"][idx], "B": score(np.stack([Z[f"B{q}"] for q in b])), "E": score(np.stack([E[q] for q in b])), "G": np.concatenate([score(np.stack([G[q][k * 149:(k + 1) * 149] for q in b])) for k in range(4)], 1)}; lab.close(); print("scored", round(time.time() - t), "s", flush=True)
S = {k: 100 * D.pdms(y) for k, y in Y.items()}; u, inv = np.unique(log[idx], return_inverse=True); n = np.bincount(inv); R = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
def ci(x): s = np.bincount(inv, x); q = s[R].sum(1) / n[R].sum(1); return [round(float(a), 2) for a in (x.mean(), *np.percentile(q, [2.5, 97.5]))]
out = {}
for k, s in S.items():
    j = s.argmax(1); y = np.asarray(Y[k])[np.arange(N), j]; out[k] = {"best": ci(s.max(1)), "minus PL": ci(s.max(1) - S["PL"].max(1)), "at least 95": round(float((s.max(1) >= 95).mean()), 3), "best plan's terms (no crash, on road, time gap, comfort, progress)": [round(float(a), 3) for a in y.mean(0)]}
    print("  ", k, out[k])
json.dump(out, open("/home/nvidia/hact/p/fixed2.json", "w"), indent=1); np.savez("/home/nvidia/hact/p/fixed2.npz", **{f"Y_{k}": y for k, y in Y.items()}, **{f"E{q}": x for q, x in E.items()}, **{f"G{q}": x for q, x in G.items()}); print("ZZFIXED2 done")
