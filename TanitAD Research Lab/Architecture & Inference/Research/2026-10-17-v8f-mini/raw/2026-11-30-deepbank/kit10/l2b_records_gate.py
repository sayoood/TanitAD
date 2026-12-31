#!/usr/bin/env python3
"""l2b_records_gate.py [--wait-s N] -- the chain's G-SUITE / G-EVAL / G-CKPT gate: waits (polling every 60 s, at most N s, default 0 = no wait) until kit10/records/gsuite_l2b.json, geval_l2b.json and gckpt_l2b.json
exist, then REFUSES (rc 1) unless each reads pass true, names the manifest sha256 of tree_l2b ON DISK NOW (and TREE_OK_L2B.json's), and G-SUITE reads 0 regressions / new-test failures / missing tests with its
deliberate-regression arm red. Reads only; writes nothing."""
import json, os, sys, time, importlib.util
KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REC = KIT10 + "/records"
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
FILES = {"G-SUITE": "gsuite_l2b.json", "G-EVAL": "geval_l2b.json", "G-CKPT": "gckpt_l2b.json"}


def problems(rec_dir=REC, tree=TREE, msha=None):
    if msha is None:
        spec = importlib.util.spec_from_file_location("chk_l2b_rg", KIT10 + "/dscale10k_check_l2b.py")
        m = importlib.util.module_from_spec(spec)
        sys.argv = ["x"]
        sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
        spec.loader.exec_module(m)
        msha = m.tree_manifest_sha(tree)
    bad = []
    for key, fn in FILES.items():
        p = f"{rec_dir}/{fn}"
        if not os.path.isfile(p):
            bad.append(f"{key}: no record {p}")
            continue
        r = json.load(open(p, encoding="utf-8"))
        got = r.get("tree_manifest_sha256", r.get("new_tree_manifest_sha256"))
        if r.get("pass") is not True:
            bad.append(f"{key}: record does not read pass")
        if got != msha:
            bad.append(f"{key}: names manifest {str(got)[:12]}, the tree on disk is {msha[:12]}")
        if key == "G-SUITE":
            if r.get("n_regressions") != 0 or r.get("new_test_failures") or r.get("missing_in_new"):
                bad.append("G-SUITE: regressions / new-test failures / missing tests")
            if (r.get("regression_arm") or {}).get("reads_as_regression") is not True:
                bad.append("G-SUITE: the deliberate-regression arm did not read red")
            if r.get("written_by") != "l2b_suite.py compare":
                bad.append(f"G-SUITE: written_by {r.get('written_by')!r}")
    return bad


def main():
    wait = int(sys.argv[sys.argv.index("--wait-s") + 1]) if "--wait-s" in sys.argv else 0
    t0 = time.time()
    while True:
        miss = [fn for fn in FILES.values() if not os.path.isfile(f"{REC}/{fn}")]
        if not miss or time.time() - t0 >= wait:
            break
        time.sleep(60)
    bad = problems()
    for b in bad:
        print("PROBLEM", b)
    print("ZZ L2B RECORDS GATE", "PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
