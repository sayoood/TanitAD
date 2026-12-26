"""box2_a179_queue.py -- ADD179 (ACTCONS-CAL) four-family T1-kin rollouts on box 2: the 5 pulled checkpoints, ONE rollout each, same recipe as box2_a157_queue.py (row 'a' H_R0K of ADD139, form R0, readout K, grid141),
imported unedited from box2_rhacc_queue (sha a64e7e33...). NEW file beside box2_a157_queue.py, which is unedited.
Arms (rname / ckpt family): AC_<ARM>_s<m> reads inputs/ACX_<ARM>_s<m>/ckpt_last.pt; ARM in C1P (bases 0, 1, 2), NEG3 (base 0), C0R0 (base 2 only: the sha table A179_SHA.json decides which exist; runs whose ckpt is absent from it are dropped).
The reused controls C0R0_s0, C0R0_s1, C0R0b_s0 are NOT in the table (their dumps are ADD157's, already pulled and verified). Evaluated ckpt = the trained train/ckpt_last.pt (the pinned class loads it directly). --dry lists the runs and runs nothing."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

SHA = json.load(open(os.path.join(HERE, "A179_SHA.json")))
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1, 2)
ARMS = ("C1P", "NEG3", "C0R0")
LET = "ijk"
Q.ROWS = {a: ("AC_" + n, "ACX_" + n, "R0", 0, None, "grid141", None) for a, n in zip(LET, ARMS)}
Q.ROW_ORDER = tuple(LET)


def runs_of(root):
    return [r for r in Q.build_runs(root) if r["ckpt"] in SHA]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--root", default=Q.ROOT); ap.add_argument("--no-sha", action="store_true")
    a = ap.parse_args(argv)
    runs = runs_of(a.root)
    if a.dry:
        for i, r in enumerate(runs, 1):
            print("RUN %02d %s ckpt %s grid %s" % (i, r["arm"], r["ckpt"], r["grid"])); print("CMD: " + " ".join(r["argv"]))
        miss = [Q.ckpt_path(a.root, r["ckpt"]) for r in runs if not os.path.isfile(Q.ckpt_path(a.root, r["ckpt"]))]
        print("DRY: %d runs listed, nothing executed; checkpoints missing: %d" % (len(runs), len(miss)))
        return 0
    P = Q.paths(a.root); env = Q.safe_env(a.root)
    try:
        Q.preflight(a.root, runs, check_sha=not a.no_sha)
        os.makedirs(P["runs"], exist_ok=True); os.makedirs(P["logs"], exist_ok=True)
        for r in runs:
            Q.run_one(a.root, r, env)
    except Q.Stop as e:
        Q.write_stop(P, str(e)); return 3
    print("QUEUE-COMPLETE", Q.now(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
