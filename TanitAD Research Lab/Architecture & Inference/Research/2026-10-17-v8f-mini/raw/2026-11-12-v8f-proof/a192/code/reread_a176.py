#!/usr/bin/env python3
"""reread_a176.py T1_ROOT OUT KIT_DIR -- row PROOF-256 (INT-COSTS) re-read with one clip draw shared by both bases (two_level of read2_a192.py); first reproduces the banked interval with the original function."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[3])
import hierrep_read as H, read2_a192 as R
root, out = sys.argv[1:3]; V, ref = {}, None
for a in ("INT", "CTLr", "CTL"):
    for s in (0, 1):
        D = H.load_dump(f"{root}/AC_{a}_s{s}", 141); ref = ref or D
        assert all(np.array_equal(D[k], ref[k]) for k in ("g", "ws", "eid", "clip_index", "v0"))
        c = H.comps(D["cl"], D["g"]); c["L"], c["T"] = H.classify(*H.kinematics(D["cl"])); V[a, s] = c
gl, ga = H.classify(*H.kinematics(ref["g"]))
for c in V.values(): c["lon_err_rate"] = (c["L"] != gl) * 1.; c["lat_err_rate"] = (c["T"] != ga) * 1.; c["joint_err_rate"] = ((c["L"] != gl) | (c["T"] != ga)) * 1.
_, inv = H.episode_units(ref["eid"]); n = inv.max() + 1; aw = np.ones(len(inv), bool); res = {}
for x, y in (("INT", "CTLr"), ("INT", "CTL"), ("CTLr", "CTL")):
    for k in ["ade6_m"] + [k for _, k in H.FAM_ROWS]:
        sE, cE = H.seed_arrays([V[x, s][k] for s in (0, 1)], [V[y, s][k] for s in (0, 1)], aw, inv, n); d = two = R.two_level(sE, cE, [np.ones(n, bool)], 2)[:, 0]; lo, hi, _ = H.boot_two_level(sE, cE, 2000)
        res[f"{x}-{y}:{k}"] = {"D": float((sE.sum(1) / cE.sum(1)).mean()), "d_s": (sE.sum(1) / cE.sum(1)).tolist(), "banked_form": [lo, hi], "shared": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        r = res[f"{x}-{y}:{k}"]; print(f"{x}-{y}:{k} D {r['D']:+.4f} seeds {r['d_s'][0]:+.4f} {r['d_s'][1]:+.4f} old [{lo:+.4f},{hi:+.4f}] shared [{r['shared'][0]:+.4f},{r['shared'][1]:+.4f}]", "SEP" if r["shared"][0] > 0 or r["shared"][1] < 0 else "")
json.dump(res, open(out, "w"), indent=1)
