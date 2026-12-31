"""db_roll.py -- the four DEEPBANK rollouts (T6_s0, T6_s1 x fresh, aged), lever 3's l3_roll.py UNCHANGED, driven with C.ARMS = (T6_s0, T6_s1).
Same argv rules and the same diff against the box-2 argv of record; checkpoint = C:/Users/Admin/lever3/runs/T6_s<K>/train/ckpt_last.pt; outputs under deepbank/read/out/t1.
usage:  python db_roll.py --dry [T6_sK AGE] | --diff | T6_sK AGE [--smoke N]   (the --smoke / real run refuse below 12 GB free commit, as l3_roll does)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I does not put the script folder on the path
import db_common as D  # noqa: F401  (sets C.ARMS and L3_OUT before l3_roll is imported)
import l3_roll as R  # noqa: E402

R.HERE = D.HERE            # tmp and ARGV_DIFF.json of THIS package; INP (the pinned inputs) stays lever 3's, read-only
if __name__ == "__main__":
    sys.exit(R.main())
