"""own_cost.py: what it costs to label HAct 2's own 298 plans per training scene with the official score (processor only). Timing uses the planner's stored plans and copies shifted by 0.3 m sideways, 298 in all; nothing is kept."""
import glob, os, sys, time
import numpy as np
R = "/home/nvidia/hact/"; W = R + "work2/"; T = R + "tree_8feae46f70b4/stack"; sys.path[:0] = [T, T + "/scripts"]; mc = os.environ["HACT_METRIC_CACHE"]
from tanitad.refs import refcv10_labeller as RL
tot = have = 0; J = []
for s in ("train", "x"):
    z = np.load(W + f"pack2_{s}.npz"); log, tok = z["log"].astype(str), z["token"].astype(str); u = {g: {d.split("/")[-2]: d for d in glob.glob(f"{mc}/{g}/*/*/metric_cache.pkl")} for g in np.unique(log)}
    p = [u[g].get(t) for g, t in zip(log, tok)]; tot += len(p); have += sum(q is not None for q in p); print(s, len(p), "scenes,", sum(q is not None for q in p), "with the stored map and traffic", flush=True)
    if s == "train": pick = np.random.default_rng(0).permutation(np.flatnonzero([q is not None for q in p]))[:96]; J = [{"log_name": str(log[i]), "token": str(tok[i]), "path": str(p[i])} for i in pick]; fan = z["fan"][np.sort(pick)][np.argsort(np.argsort(pick))].astype(np.float64); old = z["terms"][np.sort(pick)][np.argsort(np.argsort(pick))].astype(float)
if not J: sys.exit("ZZOWNCOST no training scene has its stored map and traffic")
n = fan.shape[1]; k = 298 - n; more = fan[:, :k].copy(); more[..., 1] += 0.3; K = np.concatenate([fan, more], 1); w = 4
lab = RL.OnlineLabeller(backend="pdm", workers=w, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=K.shape[1], max_fail_frac=0.0, min_sets_for_fail_check=1)
lab.label(J[:16], K[:16]); t = time.time(); Y = np.concatenate([lab.label(J[i:i + 40], K[i:i + 40])[0] for i in (16, 56)]); dt = time.time() - t; lab.close()
same = np.abs(Y[:, :n, :3] - old[16:, :, :3]).max(-1) < 1e-3; print("control: stored checks repeated for", round(100 * same.mean(), 2), "% of the planner's plans")
print(f"ZZOWNCOST {have} of {tot} training scenes can be labelled | {dt / 80:.2f} s per scene with {w} workers beside a training | all: {dt / 80 * have / 3600:.1f} h with {w}")
