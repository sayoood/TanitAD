"""box2_a186_queue.py -- ADD186 four-family T1-kin rollouts on box 2: the FOUR box-2 runs of the card, ONE rollout each, same recipe as box2_b2_queue.py / box2_a157_queue.py (row H_R0K of ADD139, form R0, readout K, grid141),
imported unedited from box2_rhacc_queue (sha a64e7e33...). The checkpoints ARE ALREADY ON BOX 2 (the trainer's own train/ckpt_last.pt under D:/tanitad/a186/run_a186/runs/<RUN>/train/): nothing is shipped back, nothing is copied;
Q.ckpt_path is pointed at that folder. Arms (rname / ckpt family): AC_<ARM>_s0 reads ACX_<ARM>_s0 = runs/<ARM>_s0/train/ckpt_last.pt; ARM in V2E, V2Eb, V2F, V2Fb (base 0 only: the sha table A186_SHA.json decides which exist; runs whose
ckpt is absent from it are dropped). The table is written on the dev box from the PULLED checkpoints (each equal to its RUN_RECORD sha) and the queue re-hashes the in-place box-2 file against it (preflight). The controls C0R0B_s0 / C0R0Bb_s0 are ADD185's:
their dumps are already pulled and are not rolled out again. --dry lists the runs and runs nothing."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

SHA = json.load(open(os.path.join(HERE, "A186_SHA.json")))
RUN_B2 = os.environ.get("A186_RUN_DIR", "D:/tanitad/a186/run_a186")          # the box-2 chain folder (b2_a186_chain.RUN)
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1, 2)
ARMS = ("V2E", "V2Eb", "V2F", "V2Fb")          # the training order of the chain
LET = "ijkl"
Q.ROWS = {a: ("AC_" + n, "ACX_" + n, "R0", 0, None, "grid141", None) for a, n in zip(LET, ARMS)}
Q.ROW_ORDER = tuple(LET)


def ckpt_in_place(root, key):
    """ACX_<RUN> -> <run folder>/runs/<RUN>/train/ckpt_last.pt (the trainer's checkpoint, in place on box 2)"""
    assert key.startswith("ACX_"), key
    return "%s/runs/%s/train/ckpt_last.pt" % (RUN_B2, key[len("ACX_"):])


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
        print("DRY: %d runs listed, nothing executed; checkpoints missing: %d" % (len(runs), len(miss)))          # box 2 must list 4 runs, 0 missing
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
