#!/usr/bin/env python3
"""smoke_real_schemas.py -- schema smoke of the adapters against REAL-FORMAT artifacts that exist today (no head output exists yet):
  * the REAL HC40 C1 set (F:/vdactrk_hc40_c1/hc40_dump.npz + F:/vdactrk_trk_hc40/lab/*.lab.npz + the pinned 3,482-token list) through calib_d7.load_hc40_c1
  * VDAC-TRK's DRY HC40 dump (vdactrk/hc40hook/dry/hc40.npz: real tracker parts + real B6 logits, SYNTHETIC NOISE d_k fields) through joint_read.load_vt_dump (allow_extra, HC40 route)
  * a bits dir built by the VAGT read driver itself is NOT available (none written yet): that adapter is covered by the synthetic fixtures in test_adapters.py only.
The d_k values in the dry file are noise: nothing here is a result; this proves the SCHEMA + token alignment + k_ship parity only.  Read-only on all inputs."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib_d7 as CD  # noqa: E402
import joint_read as J  # noqa: E402

DRY = J.ART + "vdactrk/hc40hook/dry/hc40.npz"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)


def main():
    c1 = CD.load_hc40_c1()
    check("real HC40 C1 set: 3,482 tokens / 40 logs, k_ship == argmax agg32, token list sha pinned", c1.N == 3482 and len(set(c1.logs)) == 40, f"C1 HC40 mean ship PDMS x100 {c1.pd_ship.mean() * 100:.4f}")
    vt = J.load_vt_dump(DRY, c1, allow_subset=False, allow_extra=True)
    check("VT dump schema (dry, real format): token set == the HC40 card list, k_ship == the real C1's pick at every token", len(vt["index"]) == c1.N, f"s_plan max abs diff vs real C1 HC40 s_plan {vt['s_plan_max_abs_diff_vs_trk_c1']:.3e}")
    dk = np.empty((c1.N, J.NPROP))
    dk[vt["index"]] = vt["dk"]["s0"]
    ok = J.vt_ok_from_dk(dk, 0.0)
    check("VT bits at m=0 from the dry dump are a [3482,64] bool matrix (the field is synthetic noise: its survive rate %.3f is NOT a result)" % ok.mean(), ok.shape == (c1.N, J.NPROP) and ok.dtype == bool)
    vt_null = np.ones_like(ok)
    pick = J.joint_pick(c1, vt_null, np.ones_like(ok), "agg32")
    check("HC40: all-pass joint under agg32 returns C1's pick on every HC40 token (CTRL-J-C1 shape, HC40)", int((pick == c1.kship).sum()) == c1.N)
    print(f"\n{sum(RESULTS)} / {len(RESULTS)} PASS")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
