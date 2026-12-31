"""shape.py -- where the navtest gain of nt-r10rl-veto-s0 comes from: scenes with a changed safety gate against scenes where only progress / comfort moved.  csv + numpy, no reader code."""
import csv
import sys

import numpy as np

TR = sys.argv[1]
C = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "TTC": "time_to_collision_within_bound", "EP": "ego_progress", "PDMS": "score"}


def load(p):
    r = sorted(csv.DictReader(open(p, encoding="utf-8")), key=lambda x: x["token"])
    r = [x for x in r if len(x["token"]) == 16]
    return [x["token"] for x in r], {k: np.array([float(x[c]) for x in r]) * 100 for k, c in C.items()}


for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    ta, a = load(f"{TR}/r10rlv_s0/navtest/rrv/scores_navtest/r8nt_rrv_{s}/r8nt_rrv_{s}.csv")
    tc, c = load(f"{TR}/a1xc/navtest/xc/scores_navtest/r8nt_xc_{s}/r8nt_xc_{s}.csv")
    assert ta == tc and len(ta) == 12146
    d = a["PDMS"] - c["PDMS"]
    n = len(d)
    gate = (a["NC"] != c["NC"]) | (a["DAC"] != c["DAC"]) | (a["TTC"] != c["TTC"])
    up, dn = d > 1e-9, d < -1e-9
    print(f"{s}: delta {d.mean():+.4f}")
    print(f"  scenes with a changed safety score (NC/DAC/TTC): {gate.sum()}, contribution {d[gate].sum() / n:+.4f}; better {int((gate & up).sum())}, worse {int((gate & dn).sum())}")
    g = ~gate
    print(f"  all other scenes: {g.sum()}, contribution {d[g].sum() / n:+.4f}; better {int((g & up).sum())}, worse {int((g & dn).sum())}, median change of the worse ones {np.median(d[g & dn]):+.3f}, 5 % quantile {np.quantile(d[g & dn], 0.05):+.3f}")
    print("  drops of more than 5 points", int((d < -5).sum()), "| gains of more than 5 points", int((d > 5).sum()), "| scenes at 0:", int((c["PDMS"] == 0).sum()), "->", int((a["PDMS"] == 0).sum()))
    ok = (a["NC"] * a["DAC"] > 0) & (c["NC"] * c["DAC"] > 0)
    print(f"  EP on scenes where both drive cleanly (NC, DAC > 0; n {ok.sum()}): {c['EP'][ok].mean():.3f} -> {a['EP'][ok].mean():.3f}")
