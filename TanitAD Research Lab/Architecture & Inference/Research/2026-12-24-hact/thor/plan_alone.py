import numpy as np, os, glob, sys
sys.path[:0] = ["/home/nvidia/hact/tree_8d02b48e6efa/stack"]
from tanitad.refs import refcv10_labeller as RL
P = np.load("/home/nvidia/hact/work2/pack2_d.npz"); Z = np.load("/home/nvidia/hact/p/pickplans.npz"); n = 24; idx = Z["idx"][:n]; F = Z["H2"][:n].copy(); F[:, :20] = P["fan"][idx][:, :20]; one = np.repeat(Z["H2"][:n, 5:6], 149, 1)
need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]
lab = RL.OnlineLabeller(backend="pdm", workers=6, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
meta = [{"log_name": str(P["log"][i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{P['log'][i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in idx]
y = lab.label(meta, F.astype(np.float64))[0]; w = lab.label(meta, one.astype(np.float64))[0]; lab.close()
print("PL plans beside others", float(np.abs(y[:, :20] - P["terms"][idx][:, :20]).max()), "one plan alone", float(np.abs(w[:, 0] - Z["Y_H2"][:n, 5]).max()))
s = [np.load(f"/home/nvidia/hact/p/pickscore_{k}.npz") for k in (0, 1)]; print("model score beside others", max(float(np.nanmax(np.abs(q["H2+E"][:, :149] - q["H2"]))) for q in s), max(float(np.nanmax(np.abs(q["H2+E"][:, 149:] - q["E"]))) for q in s))
