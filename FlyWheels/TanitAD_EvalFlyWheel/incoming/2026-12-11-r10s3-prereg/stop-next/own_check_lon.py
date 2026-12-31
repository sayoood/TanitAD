"""(1) why own_pdms differs from the banked 89.6729 / its seed-1 twin; (2) the gain when the goal supplies ONLY the along-path distance (the planner's own sideways position is kept), with synthetic error."""
import gzip, importlib.util, json, os, sys
import numpy as np
D = "F:/TanitAD-scratch/goalnear"; sys.path.insert(0, D)
from goal_nearest import K4, allowed, nearest
W = "C:/Users/Admin/l7ns2_work"; NV = "F:/TanitAD-scratch/laststep/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-scr-reweight/tests/_ref/taniteval/adapters/navsim_ci.py"
sys.path[:0] = [os.path.dirname(os.path.dirname(NV)), os.path.dirname(os.path.dirname(os.path.dirname(NV)))]
sp = importlib.util.spec_from_file_location("nci", NV); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
human = json.load(open("C:/Users/Admin/l6inputs/w/r10rl_in/human/sample_human_knots.json", encoding="utf-8")); logs = json.load(gzip.open("F:/TanitAD-scratch/bevtrial/navtrain_sample_inputs.json.gz", "rt", encoding="utf-8"))["tokens"]
out = {}
for sd, f in ((0, "sample/fan_R8_LEGAL.npz"), (1, "sample_s1/fan_R8_LEGAL_s1.npz")):
    z = np.load(f"{W}/fans/{f}", allow_pickle=False); fan = {k: z[k] for k in z.files}; tok = [str(t) for t in fan["token"]]; n = len(tok); ar = np.arange(n); s = fan["sel_idx"]
    P = np.stack([np.asarray(np.load(f"{W}/scores_devsample_s{sd}/{t}.npz", allow_pickle=False)["pdms"], np.float64) for t in tok]) * 100
    own = P[ar, s]; print(f"seed {sd}: own {own.mean():.4f}; best of all {P.max(1).mean():.4f}; headroom {(P.max(1)-own).mean():.4f}; emitted == anchor[sel]:", float(np.abs(fan["traj"].reshape(n, 8, -1)[..., :2] - fan["anchor_traj"][ar, s]).max()),
          "| argmax(sel_score) == sel_idx:", float((fan["sel_score"].reshape(n, -1).argmax(1) == s).mean()), "| reach-masked argmax == sel:", float((np.where(fan["reach_keep"].astype(bool), fan["sel_score"].reshape(n, -1), -1e9).argmax(1) == s).mean()),
          "| refined argmax == sel", float((fan["refined_logits"].reshape(n, -1).argmax(1) == s).mean()), "own at argmax(sel_score)", round(float(P[ar, fan["sel_score"].reshape(n, -1).argmax(1)].mean()), 4), "arm", fan["arm"], "n_cand", fan["n_candidates"])
    h = np.asarray([human[t] for t in tok], float); g = h[:, K4]; t4 = fan["anchor_traj"][:, :, K4].astype(float); ok = allowed(fan); o4 = t4[ar, s]
    v = h[:, K4] - h[:, K4 - 1]; nr = np.linalg.norm(v, axis=1, keepdims=True); u = np.where(nr > 0.2, v / np.maximum(nr, 1e-9), np.array([[1.0, 0.0]])); lg = [logs[t]["log_name"] for t in tok]; rows = []
    for e in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        gain = np.zeros(n); k = 5 if e else 1
        for d in range(k):
            lon = ((g - o4) * u).sum(1) + np.random.default_rng(200 + d).normal(0, e, n); pk, _ = nearest(t4, o4 + lon[:, None] * u, ok); gain += (P[ar, pk] - own) / k
        c = m.paired_log_cluster_bootstrap(own + gain, own, lg, aggregation=m.AGG_SINGLE_STAGE, n_boot=2000, seed=0); r = {"lon_sd_m": e, **{q: round(float(c[q]), 3) for q in ("delta", "lo", "hi")}}; rows.append(r); print("  own sideways + human distance", r, flush=True)
    out[sd] = rows
json.dump(out, open(f"{D}/lon_only.json", "w"), indent=1)
