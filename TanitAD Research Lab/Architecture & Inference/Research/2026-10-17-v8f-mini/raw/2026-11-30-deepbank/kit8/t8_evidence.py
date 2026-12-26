#!/usr/bin/env python3
"""t8_evidence.py -- the evidence file of one T8 arm for dscale10k_check_t8.py (CPU, stdlib + the checker's tree_manifest_sha).
Port of kit7/t7_evidence.py (itself a port of rh_evidence.py).
  DECISION (2026-12-06, MEASURED): T8 runs on the IDENTICAL tree_recov as T7, so G-EVAL, G-CKPT and G-SUITE are REUSED from kit7/records/ (read only) -- never copied, never edited -- and only while each
  record's tree manifest sha256 equals the manifest of the tree on disk now (a record of another tree, or of this tree before an edit, is refused). Identity of the tested tree is the whole reason: the three
  checks test the tree (loader build, checkpoint round trip, the suite on both trees), not an argv. Differences from rh_evidence, toward MORE fresh evidence:
  * G-EVAL, G-CKPT, G-SUITE are the records produced on tree_recov by t7_records.py / t7_suite.py (kit7/records/geval_t7.json, gckpt_t7.json, gsuite_t7.json). Each must say pass and name the SAME tree manifest sha256 as
    the tree now on disk (a record of another tree, or of this tree before an edit, is refused).
  * hyg, reach, clock stay INHERITED from the arm's UE stage-A evidence, as for every stage-B arm (RH, D3K, T6): model, loss and clock code are blob-identical in tree_recov (the 25 changed files are data/,
    the trainer, and tests; models/ untouched). Recorded under `inherited`. The stage-B G-LIVE of THIS argv is the trainer's own selfcheck, read by the C-T8-PINS / G-DAGGER checks.
usage: t8_evidence.py --arm T8_sK --tree TREE --ue-evidence EVIDENCE_UE_sK.json --out EVIDENCE.json"""
import argparse, hashlib, importlib.util, json, os, sys

KIT8 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REC = "F:/TanitAD-scratch/rollhist/deepbank/kit7/records"      # kit7's records, read only (the T7 run on the same tree)
KEEP = ("hyg", "reach", "clock")


def tree_sha(tree):
    spec = importlib.util.spec_from_file_location("chk_t8_ev", KIT8 + "/dscale10k_check_t8.py")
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
    for key, fn in (("G-EVAL", "geval_t7.json"), ("G-CKPT", "gckpt_t7.json"), ("G-SUITE", "gsuite_t7.json")):
        p = os.path.join(a.records, fn)
        if not os.path.isfile(p):
            bad.append(f"no {key} record {p}: produced by kit7/t7_records.py / t7_suite.py on tree_recov, never by hand and never reused from 97fe0a56")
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
        ev[key] = {"pass": True, "record_file": fn, "record_sha256": hashlib.sha256(raw).hexdigest(), "tree_manifest_sha256": msha, "origin": "REUSED from the T7 run on the identical tree_recov (kit7/records, manifest sha equal to the disk tree's, dev box)",
                   **({"mode": "t7-suite-both-trees-reused-for-t8", "n_regressions": 0} if key == "G-SUITE" else {})}
    if bad:
        for b in bad:
            print("PROBLEM", b)
        return 1
    ev["arm_of_inherited"] = ue.get("arm")
    ev["inherited"] = {"blocks": list(KEEP), "evidence_class": "INHERITED (UE stage-A evidence; model, loss and clock code blob-identical in tree_recov, not re-measured here)", "from": a.ue_evidence,
                       "from_sha256": hashlib.sha256(open(a.ue_evidence, "rb").read()).hexdigest()}
    ev["tree_manifest_sha256"] = msha
    json.dump(ev, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("ZZ T8-EVIDENCE WRITTEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
