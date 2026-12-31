"""rh_parts.py -- BESIDE, names nothing (post-hoc, after the RH read): split D_R = mean(ex_a(RH) - ex_a(BS)) into its two parts,
the aged part ra (REL_along_aged) and the fresh part fa (F_along_fresh), with the reader's own blocks, pairing and bootstrap.
Also the mean signed along error (a) on the aged and fresh runs, to see whether the readout acts as an offset.
usage: python -I -X utf8 rh_parts.py OUT_JSON"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE_RH = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/ridgehead"
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.dont_write_bytecode = True
for _p in (HERE_RH, NR + "/bsr", NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import bs_read as BR  # noqa: E402
import rh_read as RD  # noqa: E402

RD.register_kind()
out = {}
bx = [BR.blk(RD.KIND, k) for k in (0, 1)]
by = [BR.blk(RD.CTL, k) for k in (0, 1)]
for fam in ("ex_a", "ra", "fa", "ex_c", "rc", "fc"):
    out[fam + "_RH_minus_BS"] = BR.delta(bx, by, fam)
for name, bl in (("RH", bx), ("BS", by)):
    for fam in ("ra", "fa", "ex_a"):
        v = [b[fam][b["valid"]] for b in bl]
        out["mean_" + fam + "_" + name] = [float(np.nanmean(x)) for x in v]
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v)[:240])
