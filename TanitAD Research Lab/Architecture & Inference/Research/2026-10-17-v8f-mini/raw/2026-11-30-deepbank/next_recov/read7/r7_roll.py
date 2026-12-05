"""r7_roll.py -- the four recov_v1 rollouts (T7_s0, T7_s1 x fresh, aged): lever 3's l3_roll.py UNCHANGED, driven with C.ARMS = r7_common.ROLLABLE (T6 only for the re-roll fallback).
Same argv rules and the same token-level diff against the box-2 argv of record; checkpoint = C:/Users/Admin/lever3/runs/T7_s<K>/train/ckpt_last.pt; outputs under read7/out/t1.
usage:  python r7_roll.py --dry [T7_sK AGE] | --diff | T7_sK AGE [--smoke N]   (the real run refuses below 12 GB free commit, as l3_roll does)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I does not put the script folder on the path
import r7_common as D  # noqa: F401  (sets C.ARMS and L3_OUT before l3_roll is imported)
import l3_roll as R  # noqa: E402

R.HERE = D.HERE            # tmp and ARGV_DIFF.json of THIS package; INP (the pinned inputs) stays lever 3's, read-only
if __name__ == "__main__":
    sys.exit(R.main())
