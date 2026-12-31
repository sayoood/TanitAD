#!/usr/bin/env python3
"""bs_tree.py -- tree identity for the B-s arms (CPU, seconds). tree_bs == tree_l2b blob by blob (the whole tree: stack, taniteval, TanitAD Research Lab; __pycache__ skipped) EXCEPT exactly three files (PREREG_L2_BS_AM1 added stack/tests/test_v8f_t2bank.py, see T2BTEST below):
stack/scripts/v8f_mini_train.py (patched, sha256 53c953b9...) and stack/tests/test_v8f_along_sup.py (new, sha256 9be49cfa...). (The kit12 brief names the two shas the other way round; the files' own bytes decide
and next_recov/bs/TREE_BS_DIFF.json agrees with this.) tree_l2b's own manifest must still equal c81acc5a... (kit10/kit11 records); tree_bs's manifest (the SAME function the checker uses) must differ.
Writes kit12/records/TREE_OK_BS.json (tree_bs manifest + the two shas)."""
import hashlib, importlib.util, json, os, sys, time
sys.dont_write_bytecode = True
KIT12 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT12)
SRC = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
DST = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"
TRAINER, NEWTEST = "stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup.py"
# PREREG_L2_BS_AM1 (MM 2026-12-10, before any B-s data): G-SUITE found one regression, test_v8f_t2bank::test_reachability_from_the_caller_source
# pinned the caller line `declared_vs_built(..., t2b)` verbatim and B-s appends `, asup`. The test now pins the same call by regex with an
# optional `, asup` (t2b must still be passed). So tree_bs differs from tree_l2b in THREE files; the trainer and the new test are unchanged.
T2BTEST = "stack/tests/test_v8f_t2bank.py"
T2BTEST_SHA = {"before": "8df32500023236400c50a3c6760c744727e56cb73473cdf285e6776c0e56c436", "after": "cce01ef38e51c52479bedf201cea3a2f02f21d5e3b101cb56546d9d068af2dba"}
DIFF_JSON = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/TREE_BS_DIFF.json"
L2B_MANIFEST_PREFIX = "c81acc5a"


def full_shas():
    d = json.load(open(DIFF_JSON, encoding="utf-8"))
    return {f["path"]: f["after"] for f in d["files"] if f["changed"]}


def walk(r):
    o = {}
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            p = os.path.join(dp, f)
            o[os.path.relpath(p, r).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return o


def manifest(root):
    spec = importlib.util.spec_from_file_location("chk_bs_tree", KIT12 + "/dscale10k_check_bs.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(root)


def main(src=SRC, dst=DST, out=None):
    want = full_shas()
    a, b = walk(src), walk(dst)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "src": src, "dst": dst, "n_src": len(a), "n_dst": len(b), "differing_files": diff, "expected_files": sorted([TRAINER, NEWTEST, T2BTEST]),
           "only_in_dst": sorted(set(b) - set(a)), "only_in_src": sorted(set(a) - set(b)), "diff_json": DIFF_JSON, "diff_json_after": want,
           "code_file_sha256": {k: b.get(k) for k in (TRAINER, NEWTEST, T2BTEST)}, "src_trainer_sha256": a.get(TRAINER),
           "t2btest_sha256": {"src": a.get(T2BTEST), "dst": b.get(T2BTEST), "pinned": T2BTEST_SHA, "why": "PREREG_L2_BS_AM1"},
           "manifest_sha256": manifest(dst), "src_manifest_sha256": manifest(src), "src_manifest_expected_prefix": L2B_MANIFEST_PREFIX}
    res["ok"] = bool(diff == sorted([TRAINER, NEWTEST, T2BTEST]) and res["only_in_src"] == [] and res["only_in_dst"] == [NEWTEST]
                     and all(want.get(k) and b.get(k) == want.get(k) for k in (TRAINER, NEWTEST))
                     and (b.get(TRAINER) or "").startswith("53c953b9") and (b.get(NEWTEST) or "").startswith("9be49cfa")
                     and a.get(T2BTEST) == T2BTEST_SHA["before"] and b.get(T2BTEST) == T2BTEST_SHA["after"]
                     and res["src_manifest_sha256"].startswith(L2B_MANIFEST_PREFIX) and res["manifest_sha256"] != res["src_manifest_sha256"])
    out = out or KIT12 + "/records/TREE_OK_BS.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res)[:1800])
    print("ZZ BS TREE", "OK" if res["ok"] else "FAIL")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:4] if len(sys.argv) >= 4 else ())))
