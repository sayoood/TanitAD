#!/usr/bin/env python3
"""l7ns0_mkseam -- write the seam of a L7-NS-0 re-ranker's picks (PREREG_L7NS0_RERANK.md sec. 8), reusing fan_headroom.write_oracle_seam UNCHANGED.

  python l7ns0_mkseam.py --fan fan_R8_LEGAL.npz --own-seam seam_R8_LEGAL.npz --picks picks_train0_s0.npz --bridge-py bridge.py --out seam_L7NS0_R8_LEGAL.npz

picks npz: token, pick_idx, sel_idx (written by l7ns0_rerank.py).  Refuses if any fan token has no pick, if the picks' sel_idx differs from the fan's,
or if a pick is out of range.  write_oracle_seam labels the arm ``ORACLE_<arm>``; that is relabelled ``L7NS0_<arm>`` so the families output cannot be
mistaken for the oracle's.  Needs scipy (the bridge converter): run it with the pod's ``$PY``.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fan_headroom as FH  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("fan", "own-seam", "picks", "bridge-py", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    for p in (a.fan, a.own_seam, a.picks, a.bridge_py):
        if not os.path.exists(p):
            print("ZZL7NS0SEAM_REFUSE_missing " + p)
            return 9
    fan, seam = FH.load_fan(a.fan), FH.load_seam(a.own_seam)
    z = np.load(a.picks, allow_pickle=False)
    pmap = {str(t): (int(k), int(s)) for t, k, s in zip(z["token"], z["pick_idx"], z["sel_idx"])}
    fidx = {str(t): i for i, t in enumerate(fan["token"])}
    miss = [t for t in fidx if t not in pmap]
    if miss:
        print(f"ZZL7NS0SEAM_REFUSE_picks_missing {len(miss)} fan tokens without a pick (e.g. {miss[:2]})")
        return 10
    pick = np.asarray([pmap[str(t)][0] for t in fan["token"]], np.int64)
    if (pick < 0).any() or (pick >= fan["anchor_traj"].shape[1]).any():
        print("ZZL7NS0SEAM_REFUSE_pick_out_of_range")
        return 11
    sel_p = np.asarray([pmap[str(t)][1] for t in fan["token"]], np.int64)
    if not np.array_equal(sel_p, np.asarray(fan["sel_idx"], np.int64)):
        print("ZZL7NS0SEAM_REFUSE_sel_idx_differs_from_fan")
        return 12
    conv = FH.default_converter(a.bridge_py)
    r = FH.write_oracle_seam(a.out, seam, fan, pick, conv)
    z2 = dict(np.load(a.out, allow_pickle=False))
    arm = "L7NS0_" + str(seam["arm"])
    z2["arm"] = np.asarray(arm)
    np.savez(a.out, **z2)
    print("ZZL7NS0SEAM " + str({"path": a.out, "arm": arm, "n": r["n"], "n_pick_ne_own": int((pick != fan["sel_idx"]).sum()), "sha256": FH.sha256_file(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
