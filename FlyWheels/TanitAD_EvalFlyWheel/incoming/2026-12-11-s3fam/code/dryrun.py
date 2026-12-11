#!/usr/bin/env python3
"""Dry run of s3fam on A1X-C's two banked navtest seams (read-only).  Writes dryrun/DRYRUN_RECORD.json (+ prints ZZDRY).

Part 1 (REAL inputs only): the seams exist, navtest_inputs does not (not in the banked seam folder) -> both families read UNAVAILABLE with reason and n.
Part 2 (PLUMBING ONLY, SYNTHETIC reference): to exercise every cell on 12,146 real seam rows, a SYNTHETIC reference is built FROM the seam itself (human := seam s0
poses, command := the labeller's class of that human path, log := 300 token buckets, ego velocity := first pose / 0.5 s, TGP := human 4 s pose + seeded noise).
Those numbers measure NOTHING about A1X-C: they prove the join, the columns, the estimator and the controls run at scale.

    python dryrun.py --seam-dir <bridge_navtest dir> --out <json> [--n-boot 300]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3fam as S3  # noqa: E402


def brief(r: dict) -> dict:
    if not isinstance(r, dict):
        return r
    if r.get("status") == "OK":
        keys = ("delta", "lo", "hi", "separated", "n_windows", "n_episodes", "n_dropped_nonfinite", "mean")
        return {k: r[k] for k in keys if k in r}
    return {k: r[k] for k in ("status", "n", "reason", "n_logs", "delta") if k in r}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seam-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seam-a", default="seam_R8_LEGAL.npz"); ap.add_argument("--seam-b", default="seam_R8_LEGAL_s1.npz")
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args(argv)
    d = Path(a.seam_dir)
    sa, sb = S3.read_seam(d / a.seam_a), S3.read_seam(d / a.seam_b)
    rec = {"seams": {"a": {"file": a.seam_a, "sha256": hashlib.sha256((d / a.seam_a).read_bytes()).hexdigest(), "n": len(sa["tokens"]), "tgp_field": sa["tgp_field"],
                           "n_cv_standin_dropped": sa["n_cv_standin_dropped"]},
                     "b": {"file": a.seam_b, "sha256": hashlib.sha256((d / a.seam_b).read_bytes()).hexdigest(), "n": len(sb["tokens"]), "tgp_field": sb["tgp_field"],
                           "n_cv_standin_dropped": sb["n_cv_standin_dropped"]}}}
    r1 = S3.paired_read(sa, sb, None)
    rec["part1_real_inputs_absent"] = {"status": r1["status"], "n_seam_tokens_common": r1["n_seam_tokens_common"], "unavailable": r1["unavailable"]}
    # ---- part 2: SYNTHETIC reference built from the seam (plumbing only)
    toks = sorted(set(sa["tokens"]) & set(sb["tokens"]))
    ia = S3.align(sa, toks)
    human = sa["poses"][ia]
    sf = S3.load_refe()
    hcls, _ = sf.CA.plan_classes(human)
    logs = np.array([f"synlog{int(hashlib.sha1(t.encode()).hexdigest(), 16) % 300:03d}" for t in toks])
    vel = human[:, 0, :2] / S3.DT_S
    doc = {}
    for i, t in enumerate(toks):
        oh = [0, 0, 0, 0]
        oh[int(hcls[i])] = 1
        doc[t] = {"stage": 1, "log_name": str(logs[i]), "human_future_poses": human[i].tolist(),
                  "ego_statuses": [{"ego_velocity": vel[i].tolist(), "driving_command": oh}]}
    rng = np.random.default_rng(0)
    g = human[:, S3.END, :2]
    sa2 = dict(sa, tgp=g + rng.normal(0, 1.0, g.shape), tgp_field="SYNTHETIC")
    sb2 = dict(sb, tgp=g + rng.normal(0, 0.5, g.shape), tgp_field="SYNTHETIC")
    r2 = S3.paired_read(sa2, sb2, doc, n_boot=a.n_boot, n_boot_refe=1000, controls=True)
    reads = {"strategic": {m: brief(v) for m, v in r2["families"]["strategic"].items() if not m.startswith("_")},
             "tactical_goal_setting": {m: brief(v) for m, v in r2["families"]["tactical_goal_setting"].items()}}
    arm_tgp = {k: {"n_valid": v["tgp"]["n_valid"], "tgp_err_m": brief(v["tgp"]["tgp_err_m"]), "cv_err_m": brief(v["tgp"]["cv_err_m"]),
                   "tgp_minus_cv_m": brief(v["tgp"]["tgp_minus_cv_m"]), "beats_constant_velocity": v["tgp"]["beats_constant_velocity"]} for k, v in r2["arms"].items()}
    rec["part2_PLUMBING_ONLY_SYNTHETIC_REFERENCE"] = {
        "warning": "SYNTHETIC reference built from the seam; no number here says anything about A1X-C or any arm",
        "status": r2["status"], "n_tokens": r2["n_tokens"], "n_logs": r2["n_logs"], "families_reported": r2["families_reported"],
        "direction": r2["direction"], "controls": {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "errors"}) for k, v in r2["controls"].items()},
        "what_each_cell_reads": {
            "strategic.s_dec_adherent": "plan_classes(seam poses) vs driving_command, turn-active tokens only (NaN elsewhere)",
            "strategic.s_goal_*": "seam poses [N,8,3] vs human_future_poses, pose index 7 (4.0 s), side-signed by command",
            "tactical_goal_setting": "seam field tgp_xy (absent in both real seams) vs human pose 7; baseline = ego_velocity * 4.0 s"},
        "paired_rows": reads, "per_arm_tgp_cell": arm_tgp,
        "strategic_human_ceiling": r2["strategic_human_ceiling"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=S3._j), encoding="utf-8")
    print("ZZDRY", json.dumps({"part1": r1["status"], "part2": r2["status"], "controls_all_pass": r2["controls"]["all_pass"]}))
    return 0 if r2["controls"]["all_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
