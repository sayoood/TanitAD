#!/usr/bin/env python3
"""reread_rhk.py T1_ROOT OUT KIT_DIR x KIT_DIR -- row PROOF-206 (RHK10K, the adopted recipe against the line model; three model seeds), family rows re-read with one clip draw shared by the three seeds (two_level of read2_a192.py); first reproduces the banked interval with the original function."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[3])
import hierrep_read as H, read2_a192 as R
root, out = sys.argv[1:3]; res = {}
for x, y in (("H_RLcK", "U_RLcK"), ("H_RQ50K", "U_RQ50K"), ("H_RLcK_P30", "U_RLcK_P30")):
    V, ref = {}, None
    for a in (x, y):
        for s in (0, 1, 2):
            D = H.load_dump(f"{root}/{a}_s{s}", len(__import__("glob").glob(f"{root}/{a}_s{s}/ep*.npz"))); ref = ref or D
            assert all(np.array_equal(D[k], ref[k]) for k in ("g", "ws", "eid", "clip_index", "v0")), (a, s)
            c = H.comps(D["cl"], D["g"]); c["L"], c["T"] = H.classify(*H.kinematics(D["cl"])); V[a, s] = c
    gl, ga = H.classify(*H.kinematics(ref["g"]))
    for c in V.values(): c["lon_err_rate"] = (c["L"] != gl) * 1.; c["lat_err_rate"] = (c["T"] != ga) * 1.; c["joint_err_rate"] = ((c["L"] != gl) | (c["T"] != ga)) * 1.
    _, inv = H.episode_units(ref["eid"]); n = inv.max() + 1; aw = np.ones(len(inv), bool); print(x, "windows", len(inv), "clips", n)
    for k in ["ade6_m"] + [k for _, k in H.FAM_ROWS]:
        sE, cE = H.seed_arrays([V[x, s][k] for s in range(3)], [V[y, s][k] for s in range(3)], aw, inv, n); d = R.two_level(sE, cE, [np.ones(n, bool)], 3)[:, 0]; lo, hi, _ = H.boot_two_level(sE, cE, 2000); ds = (sE.sum(1) / cE.sum(1)).tolist()
        r = res[f"{x}-{y}:{k}"] = {"D": float(np.mean(ds)), "d_s": ds, "banked_form": [lo, hi], "shared": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        print(f"{k} D {r['D']:+.4f} seeds", [round(v, 3) for v in ds], f"old [{lo:+.4f},{hi:+.4f}] shared [{r['shared'][0]:+.4f},{r['shared'][1]:+.4f}]", "SEP" if r["shared"][0] > 0 or r["shared"][1] < 0 else "")
json.dump(res, open(out, "w"), indent=1)
