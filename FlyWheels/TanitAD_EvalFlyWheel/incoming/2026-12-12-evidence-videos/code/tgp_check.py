"""tgp_check.py -- MM 4a3d05 2026-12-21: R10-H's tactical goal point (seam tgp_xy) must equal the bridge row's diag.r10_tgp_mu on every clip scene; also reports coverage and plan-end-to-goal distances. Writes ../data/tgp_check.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms as A  # noqa: E402

WANTED = json.load(open("C:/Users/Admin/refcv8_pf/navsim_video/work/wanted.json"))
toks = [t for lg in WANTED for t in WANTED[lg]]
z = np.load(A.ARMS["R10H"]["seam"], allow_pickle=False)
ix = {str(t): i for i, t in enumerate(z["token"])}
rows = A.ARMS["R10H"]["seam"].replace("seam_R8_LEGAL.npz", "rows_R8_LEGAL.jsonl")
want = set(toks)
mu = {}
with open(rows, encoding="utf-8") as f:
    for ln in f:
        r = json.loads(ln)
        if r["token"] in want:
            mu[r["token"]] = r["diag"].get("r10_tgp_mu")
bad, gaps, valid = [], [], 0
for t in toks:
    i = ix[t]
    g = z["tgp_xy"][i].astype(np.float64)
    v = bool(z["tgp_valid"][i])
    valid += v
    m = mu.get(t)
    if m is None or not v or float(np.max(np.abs(g - np.asarray(m, np.float64)))) > 1e-4:
        bad.append({"i": len(bad), "valid": v, "has_row": m is not None})
    end = z["poses"][i][-1, :2].astype(np.float64)
    gaps.append(float(np.hypot(*(end - g))))
out = {"n_clip_scenes": len(toks), "rows_found": len(mu), "tgp_valid": valid, "mismatch": len(bad),
       "plan_end_to_goal_m": {"median": round(float(np.median(gaps)), 3), "p90": round(float(np.percentile(gaps, 90)), 3), "max": round(float(np.max(gaps)), 3)},
       "all_navtest_tgp_valid": int(z["tgp_valid"].sum()), "all_navtest_n": int(len(z["token"]))}
print(json.dumps(out))
(Path(__file__).resolve().parent.parent / "data" / "tgp_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
