"""Zero-GPU parity: do the stage-2 RL dump (hold set, seed R8_LEGAL) and the in-run probe at update 1422 (same checkpoint, same arm name) give the same picks
and the same plan on the tokens they share?  Prints counts and maxima only (no tokens)."""
import sys

import numpy as np
import r10rl_probe_read as RD

a = RD.load_dir(sys.argv[1])        # stage-2 hold_rl_s0
b = RD.load_dir(sys.argv[2])        # in-run probe_1422/dump
ta, tb = [str(t) for t in a["token"]], [str(t) for t in b["token"]]
ib = {t: i for i, t in enumerate(tb)}
both = [(i, ib[t]) for i, t in enumerate(ta) if t in ib]
print("n_stage2", len(ta), "n_inrun", len(tb), "n_shared", len(both))
if both:
    ia, jb = np.array([x for x, _ in both]), np.array([y for _, y in both])
    pa, pb = np.asarray(a["pick"])[ia], np.asarray(b["pick"])[jb]
    print("pick_equal", int((pa == pb).sum()), "of", len(both))
    for k in ("feat_plan", "feat_q"):
        if k in a and k in b:
            d = np.abs(np.asarray(a[k], np.float64)[ia] - np.asarray(b[k], np.float64)[jb])
            print(k, "max_abs_diff", float(d.max()), "n_rows_over_1e-4", int((d.reshape(len(both), -1).max(1) > 1e-4).sum()))
    print("cols_stage2_only", sorted(set(a) - set(b))[:12])
    print("cols_inrun_only", sorted(set(b) - set(a))[:12])
