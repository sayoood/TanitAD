#!/usr/bin/env python3
"""thor_backend_check -- the BACKEND CHECK of AMENDMENT_B_THOR.md: Thor's A1X-C re-roll against the SEALED B_POD A1X-C read, per inference seed. It decides NO delta (every paired delta is Thor arm
minus Thor A1X-C); it only says whether the Thor comparator reproduces the programme's banked A1X-C within what a full re-draw of the sampler would move.

    python -I thor_backend_check.py --thor-dir <dir with navtest_seams/ + navtest_scores/ of the Thor A1X-C read> --pod-dir <.../2026-12-06-a1xc-read/results/read> --out THOR_BACKEND_CHECK.json

Layout of both dirs: ``navtest_seams/seam_R8_LEGAL[_s1].npz`` (token, poses [n,8,3], knots [n,8,2]) and ``navtest_scores/r8nt_xc_R8_LEGAL[_s1]/r8nt_xc_R8_LEGAL[_s1].csv`` (token, score in 0..1).
Per seed it reports: n, mean PDMS (x100) of each side and their difference (Thor - pod), the max abs plan difference in metres (poses and knots), and the share of tokens whose plan changed
(max abs pose difference above 1e-4 m / 0.05 m / 0.5 m; > 0.5 m is the "changed pick" count).
BAR (committed in AMENDMENT_B_THOR.md before any Thor number exists): BACKEND_COMPARABLE iff BOTH seeds have the same 12,146 tokens and |mean difference| <= BAR_PTS = 3 * SE, where SE = sd of the
per-token score difference between the BANKED pod seed-0 and seed-1 reads (two full re-draws of the sampler on one backend) / sqrt(n). Recomputed from the banked reads at every run and required to
equal the committed constant (a drifted bar refuses).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

BAR_PTS = 0.446            # 3 x sd / sqrt(12146), recomputed below from the banked reads (bar_from_banked)
BAR_TOL = 1e-3
N_TOKENS = 12146
SEEDS = ("R8_LEGAL", "R8_LEGAL_s1")
THRESH = (1e-4, 0.05, 0.5)


class Refusal(Exception):
    pass


def _scores(d, arm):
    p = os.path.join(d, "navtest_scores", f"r8nt_xc_{arm}", f"r8nt_xc_{arm}.csv")
    if not os.path.isfile(p):
        raise Refusal(f"missing {p}")
    with open(p, encoding="utf-8", newline="") as fh:
        return {r["token"]: float(r["score"]) for r in csv.DictReader(fh) if r["token"] != "average"}      # the scorer appends an "average" row


def _seam(d, arm):
    p = os.path.join(d, "navtest_seams", f"seam_{arm}.npz")
    if not os.path.isfile(p):
        raise Refusal(f"missing {p}")
    z = np.load(p, allow_pickle=False)
    return {str(t): i for i, t in enumerate(z["token"])}, z["poses"].astype(np.float64), z["knots"].astype(np.float64)


def bar_from_banked(pod_dir):
    """3 * SE of the mean of the per-token score difference between the banked pod seed 0 and seed 1 (x100 points)."""
    s0, s1 = _scores(pod_dir, SEEDS[0]), _scores(pod_dir, SEEDS[1])
    if set(s0) != set(s1) or len(s0) != N_TOKENS:
        raise Refusal("the banked pod seeds do not share the 12,146 tokens")
    d = np.array([100.0 * (s1[k] - s0[k]) for k in sorted(s0)])
    sd = float(d.std())
    return {"sd_per_token_diff_pts": sd, "se_pts": sd / math.sqrt(len(d)), "bar_pts": 3.0 * sd / math.sqrt(len(d)), "mean_diff_pts_seed1_minus_seed0": float(d.mean()), "n": len(d)}


def seed_compare(thor_dir, pod_dir, arm):
    ts, ps = _scores(thor_dir, arm), _scores(pod_dir, arm)
    tt, tp, tk = _seam(thor_dir, arm)
    pt, pp, pk = _seam(pod_dir, arm)
    same = set(ts) == set(ps) == set(tt) == set(pt) and len(ts) == N_TOKENS
    out = {"arm": arm, "same_tokens": bool(same), "n_thor": len(ts), "n_pod": len(ps)}
    if not same:
        return out
    order = sorted(ts)
    out["mean_pdms_thor_x100"] = 100.0 * float(np.mean([ts[k] for k in order]))
    out["mean_pdms_pod_x100"] = 100.0 * float(np.mean([ps[k] for k in order]))
    out["mean_diff_pts_thor_minus_pod"] = out["mean_pdms_thor_x100"] - out["mean_pdms_pod_x100"]
    ia, ib = np.array([tt[k] for k in order]), np.array([pt[k] for k in order])
    dp = np.abs(tp[ia] - pp[ib]).max(axis=(1, 2))
    dk = np.abs(tk[ia] - pk[ib]).max(axis=(1, 2))
    out["max_plan_diff_m_poses"] = float(dp.max())
    out["max_plan_diff_m_knots"] = float(dk.max())
    out["max_plan_diff_m"] = max(out["max_plan_diff_m_poses"], out["max_plan_diff_m_knots"])
    out["share_tokens_plan_changed"] = {f"gt_{t}m": float((np.maximum(dp, dk) > t).mean()) for t in THRESH}
    out["share_changed_picks_gt_0.5m"] = out["share_tokens_plan_changed"]["gt_0.5m"]
    out["share_tokens_score_changed"] = float(np.mean([abs(ts[k] - ps[k]) > 1e-9 for k in order]))
    return out


def verdict_of(per_seed, bar):
    ok = all(s.get("same_tokens") and abs(s["mean_diff_pts_thor_minus_pod"]) <= bar for s in per_seed)
    return "BACKEND_COMPARABLE" if ok else "BACKEND_DIVERGENT"


def run(thor_dir, pod_dir, out=None):
    ref = bar_from_banked(pod_dir)
    if abs(ref["bar_pts"] - BAR_PTS) > BAR_TOL:
        raise Refusal(f"the bar recomputed from the banked reads ({ref['bar_pts']:.4f}) != the committed {BAR_PTS}: the banked reads moved; the amendment must be re-drafted")
    per = [seed_compare(thor_dir, pod_dir, a) for a in SEEDS]
    rec = {"id": "THOR_BACKEND_CHECK", "decides_no_delta": True, "bar_pts": BAR_PTS, "bar_derivation": ref, "per_seed": per, "verdict": verdict_of(per, BAR_PTS),
           "f_inf_pod_banked_pts": abs(ref["mean_diff_pts_seed1_minus_seed0"]),
           "next_step": ("COMPARABLE: the Thor A1X-C reproduces the sealed pod A1X-C within a re-draw; the amendment stands and pod-era numbers keep their meaning as context (never in a delta)."
                         if verdict_of(per, BAR_PTS) == "BACKEND_COMPARABLE" else
                         "DIVERGENT: do not quote the R10-BEV verdict; diagnose the Thor comparator first (tree, config, inputs, EQ-A1XC, cuda_controls.json) and report to the MM; the amendment is void until then.")}
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
            fh.write("\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--thor-dir", required=True)
    ap.add_argument("--pod-dir", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    try:
        rec = run(a.thor_dir, a.pod_dir, a.out or None)
    except Refusal as e:
        print("ZZREFUSE_backend_check", e)
        return 2
    print(json.dumps({"verdict": rec["verdict"], "diff_pts": [s.get("mean_diff_pts_thor_minus_pod") for s in rec["per_seed"]], "bar_pts": rec["bar_pts"]}))
    return 0 if rec["verdict"] == "BACKEND_COMPARABLE" else 3


if __name__ == "__main__":
    sys.exit(main())
