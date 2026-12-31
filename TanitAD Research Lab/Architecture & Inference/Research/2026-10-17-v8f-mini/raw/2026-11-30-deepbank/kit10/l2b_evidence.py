#!/usr/bin/env python3
"""l2b_evidence.py -- the evidence file of one L2B arm for dscale10k_check_l2b.py (CPU, stdlib + the checker's tree_manifest_sha). Port of kit9/t9_evidence.py.
  * G-EVAL, G-CKPT, G-SUITE are the FRESH records produced on tree_l2b by kit10/l2b_records.py (eval, ckptproc, resume, assemble) and kit10/l2b_suite.py (compare): kit10/records/geval_l2b.json, gckpt_l2b.json,
    gsuite_l2b.json. Each must say pass and name the SAME tree manifest sha256 as the tree now on disk (a record of another tree, or of this tree before an edit, is refused). Nothing is reused from kit7.
  * reach and clock stay INHERITED from the arm's UE stage-A evidence (the head adds no loss term and no label); G-LIVE of the along head is the trainer's selfcheck (C-L2B-PINS).
  * hyg: the inherited block is kept only because the checker's G-HYG needs a record, but it is SUPERSEDED BY MEASUREMENT for this arm: its hygiene is MEASURED in C-L2B-PINS (l2b_hyg_problems) from the arm's own
    GPU-smoke selfcheck: levers.params == T6's six groups {adapter 275712, cond 25088, S 1321737, T 1463868, O 2120216, WM 2007874} + ALONG 262657, n_params_trainable 7,477,152 (= 7,214,495 + 262,657).
    The inherited equality to B_s0's 7,214,495 does not describe this arm.
usage: l2b_evidence.py --arm L2B_sK --tree TREE --ue-evidence EVIDENCE_UE_sK.json --out EVIDENCE.json"""
import argparse, hashlib, importlib.util, json, os, sys

KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REC = KIT10 + "/records"
KEEP = ("hyg", "reach", "clock")


def tree_sha(tree):
    spec = importlib.util.spec_from_file_location("chk_l2b_ev", KIT10 + "/dscale10k_check_l2b.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(tree)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--ue-evidence", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default=REC)
    a = ap.parse_args(argv)
    ue = json.load(open(a.ue_evidence, encoding="utf-8"))
    bad = [f"the UE evidence has no {k}" for k in KEEP if k not in ue]
    msha = tree_sha(a.tree)
    ev = {k: ue[k] for k in KEEP if k in ue}
    for key, fn in (("G-EVAL", "geval_l2b.json"), ("G-CKPT", "gckpt_l2b.json"), ("G-SUITE", "gsuite_l2b.json")):
        p = os.path.join(a.records, fn)
        if not os.path.isfile(p):
            bad.append(f"no {key} record {p}: produced by kit10/l2b_records.py / l2b_suite.py on tree_l2b, never by hand and never reused from another tree")
            continue
        raw = open(p, "rb").read()
        r = json.loads(raw)
        sha_field = r.get("tree_manifest_sha256", r.get("new_tree_manifest_sha256"))
        if r.get("pass") is not True:
            bad.append(f"{key} record {fn} does not read pass")
        if sha_field != msha:
            bad.append(f"{key} record {fn} names tree manifest {str(sha_field)[:12]}, the tree on disk is {msha[:12]}")
        if key == "G-SUITE" and (r.get("n_regressions") or r.get("new_test_failures") or r.get("missing_in_new")):
            bad.append("G-SUITE reads regressions / new-test failures / missing tests")
        ev[key] = {"pass": True, "record_file": fn, "record_sha256": hashlib.sha256(raw).hexdigest(), "tree_manifest_sha256": msha, "origin": "FRESH on tree_l2b (dev box, kit10)",
                   **({"mode": "l2b-fresh-suite-both-trees-on-F", "n_regressions": 0} if key == "G-SUITE" else {})}
    if bad:
        for b in bad:
            print("PROBLEM", b)
        return 1
    ev["arm_of_inherited"] = ue.get("arm")
    ev["inherited"] = {"blocks": list(KEEP), "hyg_superseded_by": "C-L2B-PINS (l2b_hyg_problems, measured from the arm's own selfcheck)", "evidence_class": "INHERITED for reach and clock (UE stage-A evidence; the head adds no loss term and no label); hyg is SUPERSEDED BY MEASUREMENT: the arm's own selfcheck in C-L2B-PINS (params == T6 groups + ALONG 262657, n_trainable 7,477,152); the inherited hyg block is not evidence for this arm", "from": a.ue_evidence,
                       "from_sha256": hashlib.sha256(open(a.ue_evidence, "rb").read()).hexdigest()}
    ev["tree_manifest_sha256"] = msha
    json.dump(ev, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("ZZ L2B-EVIDENCE WRITTEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
