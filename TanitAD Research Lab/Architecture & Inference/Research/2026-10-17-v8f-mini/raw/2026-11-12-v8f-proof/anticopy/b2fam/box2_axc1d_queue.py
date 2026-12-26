"""box2_axc1d_queue.py -- AXC1D (ADD178) four-family T1-kin rollouts on box 2: 2 runs (AXC1D_s0, AXC1D_s1), same recipe as box2_axrk4_queue.py and box2_acfam_queue.py (row 'a' H_R0K of ADD139,
form R0, readout K, grid141), imported unedited from box2_acfam_queue's parent module box2_rhacc_queue (sha a64e7e33...). NEW file beside box2_axrk4_queue.py and box2_acfam_queue.py, which are unedited.
Evaluated ckpt = the i1-stripped export (as AXRK/AX1/AXRK4 in the earlier queues); sha table AXC1D_SHA.json beside this file (written by mk_axc1d_sha.py --write from the pulled stripped checkpoints). --dry lists the runs and runs nothing."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

SHA = json.load(open(os.path.join(HERE, "AXC1D_SHA.json")))
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1)
Q.ROWS = {"h": ("AC_AXC1D", "ACX_AXC1D", "R0", 0, None, "grid141", None)}
Q.ROW_ORDER = ("h",)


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
