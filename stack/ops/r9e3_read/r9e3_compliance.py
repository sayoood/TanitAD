#!/usr/bin/env python3
"""r9e3_compliance.py -- the judge's ``compliance`` input: the PAIRED map-compliance rows (refcv9 - refcv8) on S6c-HOLD, one document per inference seed.  CPU, numpy + taniteval.ci.  NEW (E3-READ).

    python r9e3_compliance.py --a <R9 S6c score dir> --b <R8 S6c score dir> --seed S --out compliance_sS.json

Inputs are the ``compliance_vecs_hold.npz`` files ``s6c_hold3.py`` writes for the two arms' traces at the SAME inference seed.  The two arms' S6 rows are the banked refcv8 eval rows
(same order, same ``eid`` / ``clip`` vectors): REFUSED when they differ.  Each metric row = ``taniteval.ci.paired_episode_cluster_bootstrap`` (B 2000, seed 0, over EPISODES) on the
windows finite in BOTH arms, delta = refcv9 - refcv8, ``better`` "lower" (a rate of flagged windows).  Stamps: split "hold", tier T1, infer_seed.
Answers 'another draw of EPISODES' only (H-ESTIM-SEED-1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ("off_drivable", "edge_contact", "lane_cross")
TIER = "T1 self-action open loop on logged eval139 frames (not driving performance)"


def _ci():
    try:
        from taniteval import ci
    except ModuleNotFoundError:
        for cand in (HERE.parents[2] / "taniteval", HERE.parents[1] / "taniteval"):
            if (cand / "taniteval" / "ci.py").is_file():
                sys.path.insert(0, str(cand))
                break
        from taniteval import ci
    return ci


def build(a_npz, b_npz, seed, boot=2000) -> dict:
    A, B = np.load(a_npz, allow_pickle=False), np.load(b_npz, allow_pickle=False)
    for k in ("eid", "clip"):
        if not np.array_equal(A[k], B[k]):
            raise SystemExit(f"[r9e3-compliance] REFUSED: the arms' `{k}` vectors differ ({a_npz} vs {b_npz}): not the same S6 rows")
    ci = _ci()
    rows = {}
    for m in METRICS:
        a, b = A[m].astype(float), B[m].astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if not ok.any():
            rows[m] = {"undefined": True, "reason": "no window finite in both arms", "better": "lower"}
            continue
        r = ci.paired_episode_cluster_bootstrap(a[ok], b[ok], [e for e, k in zip(A["eid"].tolist(), ok) if k], n_boot=boot, seed=0)
        rows[m] = {"delta": r["delta"], "lo": r["lo"], "hi": r["hi"], "separated": bool(r["separated"]), "better": "lower", "n": int(r["n_windows"]), "n_episodes": int(r["n_episodes"]),
                   "a_mean": float(a[ok].mean()), "b_mean": float(b[ok].mean()), "n_dropped_nonfinite_either": int((~ok).sum()), "estimator": r["estimator"]}
        if r.get("degenerate"):
            rows[m]["degenerate"] = True
    return {"schema": "r9e3-compliance-v1", "split": "hold", "tier": TIER, "infer_seed": int(seed), "rows": rows, "delta": "refcv9 - refcv8 (a - b)",
            "estimator": "taniteval.ci.paired_episode_cluster_bootstrap, B 2000, seed 0, over EPISODES (another draw of episodes only)", "a": str(a_npz), "b": str(b_npz)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="refcv9 compliance_vecs_hold.npz (or its score dir)")
    ap.add_argument("--b", required=True, help="refcv8 compliance_vecs_hold.npz (or its score dir)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pa, pb = (Path(x) / "compliance_vecs_hold.npz" if Path(x).is_dir() else Path(x) for x in (a.a, a.b))
    doc = build(pa, pb, a.seed)
    Path(a.out).write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[r9e3-compliance] seed {a.seed}: " + ", ".join(f"{m} d={doc['rows'][m].get('delta')}" for m in METRICS) + f" -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
