"""r7_beside.py -- the two beside cells of card PREREG_RECOV_V1 "Read" that need no engine (they name nothing), plus the T7 - D3K cell, which is the engine's own pair T7_minus_D3K.
 (1) the carried offset at t0, T7 against T6, aged P30 grid, model kind: dpos (m) and dpsi (deg), PAIRED BY WINDOW (clip index, t0), from the runs' own `preroll_offsets_<run>.npz`.
     A model that recovers should carry LESS offset into scoring: D = T7 - T6 < 0.  Pooled over the two seeds; episode-cluster bootstrap (B 2000, rng seed 0, 95 % percentile, the same
     resampling of episodes for both seeds) -- the estimator of H-ST-OFFSETOBS-1's boot_mean, applied to the paired window differences.  Also per-seed means and the share of windows with T7 < T6.
 (2) the pose-only ADE of T7: a perfect relative planner started from T7's carried pose (offset_probe.pose_only_ade on the CPU replay record REC_T7_sK.npz), mean with the same boot_mean
     interval, next to T6's banked 8.25 m [7.30, 9.30] (RESULT_OFFSET_PROBE.json), and T6 recomputed from its own records as a control (must equal the banked value to 1e-9).
 Replay fidelity (beside C2 of the probe): replay dpos against the T7 rollout's own banked dpos, Pearson and median |d|.
The functions copy offset_probe's wrap / targets / pose_only_ade / boot_mean verbatim (offset_probe imports sklearn, which this read does not need); test_t7_read pins them to offset_probe's.
usage: python r7_beside.py --t7-t1 DIR --t6-t1 DIR --rec-t7 REC_T7_s0.npz REC_T7_s1.npz --rec-t6 REC_T6_s0.npz REC_T6_s1.npz --probe RESULT_OFFSET_PROBE.json --out BESIDE_CELLS.json"""
import argparse
import json
import os
import sys

import numpy as np

P, B, SEED = 30, 2000, 0
RUN = "I10{kind}_RR50E1P30_s{k}"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def targets(own, lg):
    d = own[:, P, :2] - lg[:, P, :2]
    c, s = np.cos(lg[:, P, 2]), np.sin(lg[:, P, 2])
    return {"e_x": c * d[:, 0] + s * d[:, 1], "e_y": -s * d[:, 0] + c * d[:, 1], "e_psi": np.degrees(wrap(own[:, P, 2] - lg[:, P, 2]))}


def pose_only_ade(Y, gt):
    a = np.radians(Y["e_psi"])
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    hx, hy = gt[:, :, 0], gt[:, :, 1]
    px, py = Y["e_x"][:, None] + c * hx - s * hy, Y["e_y"][:, None] + s * hx + c * hy
    return np.hypot(px - hx, py - hy).mean(1)


def boot_mean(x, groups, rng_seed=SEED):
    u, inv = np.unique(groups, return_inverse=True)
    k = len(u)
    n_c, sx = np.bincount(inv, minlength=k).astype(np.float64), np.bincount(inv, weights=x, minlength=k)
    rng = np.random.default_rng(rng_seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    m = (cnt @ sx) / (cnt @ n_c)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load_offsets(path):
    """model-kind rows of a preroll_offsets npz -> {(ci, t0): (dpos, dpsi_deg)}"""
    z = np.load(path)
    m = z["kind"] == "model"
    return {(int(c), int(t)): (float(d), float(h)) for c, t, d, h in zip(z["ci"][m], z["t0"][m], z["dpos"][m], z["dpsi_deg"][m])}


def carried_offset(t7_files, t6_files):
    """paired-by-window carried offset T7 - T6 (per-seed files, same order).  Returns the beside cell; refuses (assert) if the two runs do not hold the same windows."""
    ci_all, d_pos, d_psi, per_seed = [], [], [], []
    for k, (f7, f6) in enumerate(zip(t7_files, t6_files)):
        a, b = load_offsets(f7), load_offsets(f6)
        assert set(a) == set(b) and len(a) > 0, f"seed {k}: window sets differ ({len(a)} vs {len(b)})"
        ks = sorted(a)
        p7, p6 = np.array([a[x][0] for x in ks]), np.array([b[x][0] for x in ks])
        h7, h6 = np.array([a[x][1] for x in ks]), np.array([b[x][1] for x in ks])
        ci_all.append(np.array([x[0] for x in ks]))
        d_pos.append(p7 - p6)
        d_psi.append(h7 - h6)
        per_seed.append({"n": len(ks), "dpos_T7_mean": float(p7.mean()), "dpos_T6_mean": float(p6.mean()), "dpos_T7_median": float(np.median(p7)), "dpos_T6_median": float(np.median(p6)),
                         "dpsi_T7_mean_deg": float(h7.mean()), "dpsi_T6_mean_deg": float(h6.mean()), "share_T7_lower_dpos": float((p7 < p6).mean()), "share_T7_lower_dpsi": float((h7 < h6).mean())})
    ci, dp, dh = np.concatenate(ci_all), np.concatenate(d_pos), np.concatenate(d_psi)
    return {"n_windows": int(len(ci)), "n_episodes": int(len(np.unique(ci))), "per_seed": per_seed,
            "dpos_m": {"D_T7_minus_T6": float(dp.mean()), "ci": boot_mean(dp, ci), "per_seed_D": [float(x.mean()) for x in d_pos]},
            "dpsi_deg": {"D_T7_minus_T6": float(dh.mean()), "ci": boot_mean(dh, ci), "per_seed_D": [float(x.mean()) for x in d_psi]},
            "estimator": "episode-cluster bootstrap of the paired window differences, seeds pooled, B 2000, rng seed 0, 95 % percentile; names nothing"}


def pose_only(rec_files):
    """pose-only ADE (m) over the windows of the record files: mean, interval, median"""
    zs = [np.load(f) for f in rec_files]
    cat = lambda key: np.concatenate([np.asarray(z[key]) for z in zs])
    Y = targets(cat("own"), cat("logged"))
    pa = pose_only_ade(Y, cat("gt"))
    ci = cat("ci")
    return {"n_windows": int(len(pa)), "mean": float(pa.mean()), "ci": boot_mean(pa, ci), "median": float(np.median(pa))}


def replay_fidelity(rec_file, offsets_file):
    """replay dpos against the rollout's own banked model-kind dpos (probe control C2 form)"""
    z, b = np.load(rec_file), load_offsets(offsets_file)
    bd = np.array([b[(int(c), int(t))][0] for c, t in zip(z["ci"], z["t0"])])
    ad = np.abs(bd - z["dpos"])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": float(np.corrcoef(bd, z["dpos"])[0, 1]), "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()),
            "pass": bool(np.corrcoef(bd, z["dpos"])[0, 1] >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


def cells(t7_t1, t6_t1, rec_t7, rec_t6, probe_json, seeds=(0, 1)):
    off = lambda root, kind, k: f"{root}/{RUN.format(kind=kind, k=k)}/ticks/preroll_offsets_{RUN.format(kind=kind, k=k)}.npz"
    res = {"carried_offset_t0": carried_offset([off(t7_t1, "T7", k) for k in seeds], [off(t6_t1, "T6", k) for k in seeds])}
    t7 = pose_only(rec_t7)
    t6 = pose_only(rec_t6)
    banked = json.load(open(probe_json, encoding="utf-8"))["beside_pose_only_ade_m"]
    ctl = {"T6_recomputed_mean": t6["mean"], "T6_banked_mean": banked["mean"], "abs_diff_mean": abs(t6["mean"] - banked["mean"]),
           "abs_diff_ci": [abs(a - b) for a, b in zip(t6["ci"], banked["ci"])]}
    ctl["pass"] = bool(ctl["abs_diff_mean"] <= 1e-9 and max(ctl["abs_diff_ci"]) <= 1e-9)
    res["pose_only_ade_m"] = {"T7": t7, "T6_recomputed": t6, "T6_banked_H_ST_OFFSETOBS_1": banked, "control_T6_recomputed_equals_banked": ctl,
                              "note": "a perfect relative planner started from the carried pose; names nothing"}
    res["replay_fidelity_T7"] = {f"s{k}": replay_fidelity(r, off(t7_t1, "T7", k)) for k, r in zip(seeds, rec_t7)}
    res["controls_pass"] = bool(ctl["pass"] and all(v["pass"] for v in res["replay_fidelity_T7"].values()))
    res["names"] = "nothing (beside cells of PREREG_RECOV_V1)"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t7-t1", required=True)
    ap.add_argument("--t6-t1", required=True)
    ap.add_argument("--rec-t7", nargs=2, required=True)
    ap.add_argument("--rec-t6", nargs=2, required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = cells(a.t7_t1, a.t6_t1, a.rec_t7, a.rec_t6, a.probe)
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({"carried_dpos": res["carried_offset_t0"]["dpos_m"], "carried_dpsi": res["carried_offset_t0"]["dpsi_deg"], "pose_only_T7": res["pose_only_ade_m"]["T7"], "controls_pass": res["controls_pass"]}))
    return 0 if res["controls_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
