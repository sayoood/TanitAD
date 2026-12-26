"""Rehearsal only: the picks' true scores in the file form of the official scorer (direction: known for the first set of plans, 1 for the second). nt2_reh_rows.py WORK SCRIPTS OUT ARM..."""
import csv, os, sys
import numpy as np
WN, S, O, *arms = sys.argv[1:]; sys.path[:0] = [S + "/..", S]; os.makedirs(WN + "/official", exist_ok=True)
import hact_read as R
X = np.load("/home/nvidia/hact/work2/pack2_r1s0.npz")
for a in arms + ["PL0", "PL1", "planner"]:
    for s in ("nts0", "nts1"):
        P = np.load(f"{WN}/pack_{s}.npz"); p = R.pick(P["key"], None if a == "planner" else np.load(f"{WN}/infer/{a}_{s}.npz")["res"]); t = R.scores(P["terms"], p) / 100; n = len(p)
        assert np.array_equal(X["token"], P["token"]); d = X["ddc"][np.arange(n), p] if s == "nts0" else np.ones(n)
        with open(f"{O if a in arms else WN + '/official'}/{a}_{s}.csv", "w", newline="") as h:
            w = csv.writer(h); w.writerow(["", "token", "valid", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score"])
            for i, (k, q) in enumerate(zip(P["token"], t)): w.writerow([i, k, True, q[0], q[1], q[4], q[2], q[3], d[i], q[5]])
            w.writerow([n, "average", True, *([0.0] * 7)])
