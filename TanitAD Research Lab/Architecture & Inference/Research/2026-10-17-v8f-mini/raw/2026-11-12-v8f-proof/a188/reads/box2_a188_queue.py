"""box2_a188_queue.py -- ADD188 four-family T1-kin rollouts on box 2: the TWO R1 runs of the card and the control C0R0Bc_s0 of ADD187 (three rollouts, one each), same recipe as box2_a186_queue.py (row H_R0K of ADD139, form R0, readout K, grid141),
imported unedited from box2_rhacc_queue. The checkpoints ARE ALREADY ON BOX 2 (the trainer's own train/ckpt_last.pt under D:/tanitad/a188/run_a188/runs/<RUN>/train/ for the two R1 runs, under D:/tanitad/a187/run_a187/runs/C0R0Bc_s0/train/ for the control): nothing is shipped back, nothing is copied;
Q.ckpt_path is pointed at that folder. Arms (rname / ckpt family): AC_<ARM>_s0 reads ACX_<ARM>_s0 = runs/<ARM>_s0/train/ckpt_last.pt; ARM in C0R0Bc, C0R1Bb, C0R1Bc (base 0 only: the sha table A188_SHA.json decides which exist; runs whose
ckpt is absent from it are dropped). The table is written on the dev box from the PULLED checkpoints (each equal to its RUN_RECORD sha) and the queue re-hashes the in-place box-2 file against it (preflight). ADD186's arms and ADD185's controls
are already pulled and are not rolled out again. --dry lists the runs and runs nothing."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

SHA = json.load(open(os.path.join(HERE, "A188_SHA.json")))
RUN_B2 = os.environ.get("A188_RUN_DIR", "D:/tanitad/a188/run_a188")          # the box-2 chain folder (b2_a188_chain.RUN)
RUN_B2_A187 = os.environ.get("A188_A187_RUN_DIR", "D:/tanitad/a187/run_a187")          # ADD187's folder: the control C0R0Bc_s0 was trained there
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1, 2)
ARMS = ("C0R0Bc", "C0R1Bb", "C0R1Bc")          # control first, then the arms in the chain's training order
LET = "ijk"
Q.ROWS = {a: ("AC_" + n, "ACX_" + n, "R0", 0, None, "grid141", None) for a, n in zip(LET, ARMS)}
Q.ROW_ORDER = tuple(LET)


def ckpt_in_place(root, key):
    """ACX_<RUN> -> <run folder>/runs/<RUN>/train/ckpt_last.pt (the trainer's checkpoint, in place on box 2)"""
    assert key.startswith("ACX_"), key
    run = key[len("ACX_"):]
    return "%s/runs/%s/train/ckpt_last.pt" % (RUN_B2_A187 if run == "C0R0Bc_s0" else RUN_B2, run)


Q.ckpt_path = ckpt_in_place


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
        print("DRY: %d runs listed, nothing executed; checkpoints missing: %d" % (len(runs), len(miss)))          # box 2 must list 3 runs, 0 missing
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
