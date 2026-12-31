#!/bin/bash
# Rehearsal: R1 laid out as if it were navtest. Its plans are the ones of the build; the "official" rows are written from its true scores, so K1 and K6 check the reader, not the devkit.
export NT_REHEARSAL=1; . /home/nvidia/hact/env_nt.sh
cp $W/tokens_r1.json $WN/tokens_nt.json; for s in 0 1; do for i in 0 1 2; do ln -sfn $W/fan_sh/r1s$s.$i $WN/fan_sh/nts$s.$i; done; touch $WN/nts$s.done; done
mkdir -p $WN/official; $PY - $W $WN $TREE <<'PY'
import csv, sys, numpy as np
W, N, T = sys.argv[1:]; sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact_read as R
def put(f, tok, t):
    with open(f, "w", newline="") as h:
        w = csv.writer(h); w.writerow(["", "token", "valid", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score"])
        for i, (k, q) in enumerate(zip(tok, t / 100)): w.writerow([i, k, True, q[0], q[1], q[4], q[2], q[3], 1.0, q[5]])
        w.writerow([len(tok), "average", True, *([0.0] * 7)])
for s in "01":
    P = np.load(f"{W}/pack_r1s{s}.npz"); put(f"{N}/official/banked_nts{s}.csv", P["token"], R.scores(P["terms"], P["pick"]))
    for t in "01":
        z = np.load(f"{W}/infer/PL{t}_r1s{s}.npz"); put(f"{N}/official/PL{t}_nts{s}.csv", P["token"], R.scores(P["terms"], R.pick(P["key"], z["res"])))
PY
