"""goal_nearest.py -- R10S3-STOP-NEXT: is there a goal-consistent GOOD candidate in the planner's own fan?

For every token: among the candidates the planner may emit (`allowed`), take the one whose 4 s point is nearest to the HUMAN 4 s point, and compare its true PDMS with the planner's own pick.
The human point is ground truth: this is a CEILING (T0 information in the choice), never driving performance.  Reads a fan dump (`anchor_traj` [n, 149, 8, 2], `sel_idx`, keep masks), per-candidate
scores (<token>.npz with `pdms`), the human knots ({token: [[x, y] x 8]}, knots 0.5 1 1.5 2 3 4 5 6 s) and the log names.  Paired navsim_log_cluster_bootstrap (taniteval navsim_ci)."""
import argparse, gzip, importlib.util, json, os, sys
import numpy as np

K4 = 5                                                                     # knot index of 4.0 s


def allowed(fan):
    a = np.ones(fan["anchor_traj"].shape[:2], bool)
    for k in ("reach_keep", "ceil_keep", "r8_emit_keep"):
        if k in fan: a &= np.asarray(fan[k], bool)
    a[np.arange(len(a)), fan["sel_idx"]] = True                            # the planner's own pick was emitted by definition
    return a


def nearest(traj4, goal, ok):
    d = np.linalg.norm(traj4 - goal[:, None, :], axis=-1)
    return np.where(ok, d, np.inf).argmin(1), np.where(ok, d, np.inf).min(1)


def main():
    ap = argparse.ArgumentParser()
    for k in ("fan", "scores", "human", "inputs", "navsim-ci", "out"): ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--label", default=""); a = ap.parse_args()
    z = np.load(a.fan, allow_pickle=False); fan = {k: z[k] for k in z.files if k in ("token", "anchor_traj", "sel_idx", "reach_keep", "ceil_keep", "r8_emit_keep")}
    tok = [str(t) for t in fan["token"]]; human = json.load(open(a.human, encoding="utf-8")); logs = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    P = np.stack([np.asarray(np.load(os.path.join(a.scores, t + ".npz"), allow_pickle=False)["pdms"], np.float64) for t in tok]) * 100.0
    miss = [t for t in tok if t not in human]
    if miss or P.shape != fan["anchor_traj"].shape[:2] or not np.isfinite(P).all(): sys.exit(f"ZZREFUSE missing human {len(miss)} or scores {P.shape}")
    g = np.asarray([human[t][K4] for t in tok], float); t4 = fan["anchor_traj"][:, :, K4, :].astype(float); ok = allowed(fan); ar = np.arange(len(tok)); own = P[ar, fan["sel_idx"]]
    pk, d = nearest(t4, g, ok); rng = np.random.default_rng(0); perm = rng.permutation(len(tok)); pk_sh, _ = nearest(t4, g[perm], ok)
    sp = importlib.util.spec_from_file_location("nci", a.navsim_ci); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.navsim_ci)))));
    up = os.path.dirname(os.path.dirname(os.path.abspath(a.navsim_ci))); sys.path.insert(0, up); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    lg = [logs[t]["log_name"] for t in tok]
    def ci(x):
        r = m.paired_log_cluster_bootstrap(x, own, lg, aggregation=m.AGG_SINGLE_STAGE, n_boot=2000, seed=0); return {k: (round(float(r[k]), 4) if k != "n_clusters" else int(r[k])) for k in ("delta", "lo", "hi", "n_clusters")}
    best = np.where(ok, P, -1).max(1); do = np.linalg.norm(t4[ar, fan["sel_idx"]] - g, axis=-1)
    res = {"label": a.label, "n": len(tok), "own_pdms": round(float(own.mean()), 4), "goal_nearest_minus_own": ci(P[ar, pk]), "CONTROL_shuffled_goal_minus_own": ci(P[ar, pk_sh]), "CONTROL_own_minus_own": ci(own),
           "best_allowed_minus_own": ci(best), "dist_m_nearest": {q: round(float(np.percentile(d, q)), 3) for q in (50, 90, 99)}, "dist_m_own": {q: round(float(np.percentile(do, q)), 3) for q in (50, 90, 99)},
           "share_within_1m": round(float((d <= 1).mean()), 4), "mean_allowed": round(float(ok.sum(1).mean()), 1), "tier": "ceiling: the human 4 s point picks the candidate; never driving performance"}
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1); print("ZZGOALNEAR", json.dumps(res))


if __name__ == "__main__": main()
