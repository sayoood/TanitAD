"""MM 2026-12-10, CPU only: WHY did R10-SCR lose EP (-7.6 pts)? Compare the SELECTED trajectories of R10-SCR and A1X-C on the
same navtest tokens: path length (progress proxy) and final displacement, per seed. Reads the two arms' seam npz files.
Usage: python -I diag_progress.py <arm_seam.npz> <ctrl_seam.npz> [out.json]
"""
import json
import sys

import numpy as np


def load(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


a = load(sys.argv[1])
c = load(sys.argv[2])
print("arm keys:", {k: (v.shape, str(v.dtype)) for k, v in a.items()})
print("ctl keys:", {k: (v.shape, str(v.dtype)) for k, v in c.items()})

assert (a["token"] == c["token"]).all(), "token order differs"
out = {}
for name, z in (("r10scr", a), ("a1xc", c)):
    p = z["poses"][:, :, :2].astype(np.float64)
    seg = np.diff(np.concatenate([np.zeros((p.shape[0], 1, 2)), p], axis=1), axis=1)
    L = np.linalg.norm(seg, axis=2).sum(1)
    out[name] = {"path_len_mean_m": float(L.mean()), "path_len_median_m": float(np.median(L)), "final_x_mean_m": float(p[:, -1, 0].mean()),
                 "frac_path_lt_1m": float((L < 1.0).mean()), "source_counts": {k: int(v) for k, v in zip(*np.unique(z["source"], return_counts=True))}}
    out[name]["_L"] = L
d = out["r10scr"].pop("_L") - out["a1xc"].pop("_L")
out["paired"] = {"path_len_delta_mean_m": float(d.mean()), "frac_arm_shorter_by_gt_0p5m": float((d < -0.5).mean()), "frac_arm_longer_by_gt_0p5m": float((d > 0.5).mean()),
                 "n": int(d.size)}
print(json.dumps(out, indent=1))
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)
