"""box2_acfam_queue.py -- ADD156 / ADD174 four-family T1-kin rollouts on box 2: the 11 pulled checkpoints, ONE rollout each, run ON box 2.
Reuses box2_rhacc_queue.py (card ADD139, sha a64e7e33...; imported unedited from its own folder) and replaces ONLY its tables:
  rows  : form R0, readout K = --acc-gain 0 (the row 'a' H_R0K recipe of ADD139: --replan-steps 10 (2.0 s), --nav deadreckon --scene logged --schedule periodic --limit causal, --readout causal_g, --kappa-max 0.2, --path-exec)
  arms  : AC_<ARM>_s<m> reads ckpt inputs/ACX_<ARM>_s<m>/ckpt_last.pt (sha table: ACFAM_SHA.json beside this file; the evaluated file: flag-off runs = cfg-export of the trained ckpt, aux runs = i1-stripped)
  order : pod order, RKHI, CTL, AXRK, AX1, CTLb, RKLO (s0 first, then s1); CTLb has s0 only.
Same stop rules, safe mode, pinned shas and done files as the base queue. --dry lists the runs and runs nothing. Markers on stdout: QUEUE-COMPLETE / QUEUE-PAUSED (chain_rhacc.sh)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

SHA = json.load(open(os.path.join(HERE, "ACFAM_SHA.json")))
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1)
Q.ROWS = {a: ("AC_" + n, "ACX_" + n, "R0", 0, None, "grid141", None) for a, n in zip("bcdefg", ("RKHI", "CTL", "AXRK", "AX1", "CTLb", "RKLO"))}
Q.ROW_ORDER = tuple("bcdefg")


def runs_of(root):
    return [r for r in Q.build_runs(root) if r["ckpt"] in SHA]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--root", default=Q.ROOT); ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0)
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
        todo = runs[:a.max_runs] if a.max_runs > 0 else runs
        for r in todo:
            Q.run_one(a.root, r, env)
    except Q.Stop as e:
        Q.write_stop(P, str(e)); return 3
    print("QUEUE-COMPLETE" if len(todo) == len(runs) else "QUEUE-PAUSED after %d of %d runs" % (len(todo), len(runs)), Q.now(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
