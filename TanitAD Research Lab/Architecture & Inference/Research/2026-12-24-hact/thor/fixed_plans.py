"""The eight points of a stored plan are at 0.5, 1, 1.5, 2, 3, 4, 5 and 6 s. A first version (2026-12-27 17:50Z) put them half a second apart; its numbers do not hold. Control: the driven path itself must score like a person (above 90).
fixed.py N WORKERS: can plans that need no picture replace the planner's 149? CPU only, official scores (NAVSIM v1.1 PDMS terms) on N scenes of D.
Sets, all made from the driven 6 s paths of the training scenes: A = 149 paths, the same for every scene; B = 149 for the car's present speed (bins of 2 m/s); C = 596 for the speed. PL = the planner's own 149.
Printed: the best plan in each set (what a perfect pick would get), 95 % interval over recordings, and how many scenes have a plan of 1.0 (0.95)."""
import sys, os, json, glob, time
import numpy as np, torch
N, WK = int(sys.argv[1]), int(sys.argv[2]); W = "/home/nvidia/hact/work2/"; sys.path[:0] = ["/home/nvidia/hact/p/tree/stack", "/home/nvidia/hact/p/tree/stack/scripts"]; torch.set_num_threads(4)
from tanitad.refs import refcv10_labeller as RL
import hact_data as D
tr = [np.load(W + f"pack2_{s}.npz") for s in ("train", "x")]; KN = [0, 1, 2, 3, 5, 7, 9, 11]; good = np.concatenate([z["log_ok"][:, :12].all(1) for z in tr]); X = np.concatenate([z["log_xy"][:, KN] for z in tr]).astype(np.float32)[good]; V = np.concatenate([z["v0"] for z in tr]).astype(np.float32)[good]
P = np.load(W + "pack2_d.npz"); log = P["log"]; rg = np.random.default_rng(11); idx = np.sort(rg.choice(np.flatnonzero(P["log_ok"][:, :12].all(1)), N, replace=False)); v = P["v0"][idx]
def kmeans(x, k, it=25, seed=0):
    x = torch.from_numpy(x.reshape(len(x), -1)); g = torch.Generator().manual_seed(seed); c = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cdist(x, c).argmin(1); s = torch.zeros_like(c).index_add_(0, a, x); n = torch.bincount(a, minlength=k); c = torch.where(n[:, None] > 0, s / n.clamp_min(1)[:, None], c)
    i = torch.cdist(c, x).argmin(1); return x[i].numpy().reshape(k, 8, 2)      # a path somebody drove, not a mean
t = time.time(); sub = lambda m, q: q[rg.choice(len(q), min(m, len(q)), replace=False)]
A = kmeans(sub(20000, X), 149); b = np.minimum((v // 2).astype(int), 6); bt = np.minimum((V // 2).astype(int), 6); BB, CC = {}, {}
for q in np.unique(b): x = sub(8000, X[bt == q]); BB[q], CC[q] = kmeans(x, 149), kmeans(x, 596, 15)
print("sets", round(time.time() - t), "s", {int(q): int((bt == q).sum()) for q in np.unique(b)}, flush=True)
need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]
lab = RL.OnlineLabeller(backend="pdm", workers=WK, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
meta = [{"log_name": str(log[i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{log[i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in idx]
def score(fan): y, mk, _ = lab.label(meta, fan.astype(np.float64)); assert (mk > 0).all(); return 100 * D.pdms(y)
t = time.time(); S = {"PL": score(P["fan"][idx])}; print("one set", round(time.time() - t), "s; against the stored scores", float(np.abs(S["PL"] - 100 * D.pdms(P["terms"][idx])).max()), flush=True)
hum = P["log_xy"][idx][:, KN]; S["driven path"] = score(np.repeat(hum[:, None], 149, 1)); print("control, the driven path itself:", S["driven path"][:, 0].mean().round(2), flush=True); assert S["driven path"][:, 0].mean() > 88; S["A"] = score(np.repeat(A[None], N, 0)); S["B"] = score(np.stack([BB[q] for q in b])); S["C"] = np.concatenate([score(np.stack([CC[q][k * 149:(k + 1) * 149] for q in b])) for k in range(4)], 1); lab.close()
best = {k: s.max(1) for k, s in S.items()}; best["PL + B"] = np.maximum(best["PL"], best["B"]); best["PL's own pick"] = S["PL"][np.arange(N), P["pick"][idx]]
u, inv = np.unique(log[idx], return_inverse=True); n = np.bincount(inv); R = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
def ci(x): s = np.bincount(inv, x); b = s[R].sum(1) / n[R].sum(1); return [round(float(q), 2) for q in (x.mean(), *np.percentile(b, [2.5, 97.5]))]
out = {k: {"mean": ci(x), "at least 95": round(float((x >= 95).mean()), 3), "minus PL's best": ci(x - best["PL"])} for k, x in best.items()}
hu = hum; near = lambda F: float(np.linalg.norm(F - hu[:, None], axis=-1).mean(-1).min(1).mean()); out["nearest plan to the driven path, m"] = {"PL": near(P["fan"][idx]), "A": near(np.repeat(A[None], N, 0)), "B": near(np.stack([BB[q] for q in b])), "C": near(np.stack([CC[q] for q in b]))}
for k, x in out.items(): print("  ", k, x)
json.dump(dict(out, n=N, recordings=len(u)), open("/home/nvidia/hact/p/fixed.json", "w"), indent=1); np.savez("/home/nvidia/hact/p/fixed.npz", idx=idx, A=A, **{f"S_{k}": s for k, s in S.items()}, **{f"B{q}": x for q, x in BB.items()}, **{f"C{q}": x for q, x in CC.items()}); print("ZZFIXED done", round(time.time() - t), "s")
