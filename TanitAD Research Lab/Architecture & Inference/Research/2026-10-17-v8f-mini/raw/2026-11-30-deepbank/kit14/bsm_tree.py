#!/usr/bin/env python3
"""bsm_tree.py -- tree identity for the BSM arms (CPU, seconds; HAND-WRITTEN for kit14). tree_bsm == tree_bs blob by blob (the whole tree: stack, taniteval, TanitAD Research Lab; __pycache__ skipped) EXCEPT exactly two files:
stack/scripts/v8f_mini_train.py (patched, sha256 53c953b9... -> bc3376ac...; PURE INSERTIONS) and stack/tests/test_v8f_along_sup_code.py (new, sha256 0e92a13f...). The model file v8f_mini.py (976803ae...) and the older tests
test_v8f_along_sup.py / test_v8f_along_head.py / test_v8f_t2bank.py are byte-identical to tree_bs's. tree_bs's own manifest must still equal b9ea2046... (kit12's TREE_OK_BS.json) and tree_bsm's manifest (the SAME function the checker
uses) must differ. The two shas come from next_recov/bsm/TREE_BSM_DIFF.json (the MM's record of the diff) and are compared with the files' own bytes.
Writes kit14/records/TREE_OK_BSM.json (the tree_bsm manifest + the two shas + the full blob manifest of both trees' differing entries). usage: bsm_tree.py [SRC DST OUT]"""
import hashlib, importlib.util, json, os, sys, time
sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT14)
SRC = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"
DST = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
TRAINER, NEWTEST = "stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py"
TRAINER_BEFORE, TRAINER_AFTER_PREFIX, NEWTEST_PREFIX = "53c953b997a660520806b15c12d7ca84ea5238724cb1ace7d58bbbc99aae9909", "bc3376ac", "0e92a13f"
UNCHANGED = {"stack/tanitad/models/v8f_mini.py": "976803ae", "stack/tests/test_v8f_along_sup.py": "9be49cfa", "stack/tests/test_v8f_along_head.py": "917eb227", "stack/tests/test_v8f_t2bank.py": "cce01ef3"}
DIFF_JSON = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/TREE_BSM_DIFF.json"
SRC_MANIFEST_PREFIX = "b9ea2046"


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
    spec = importlib.util.spec_from_file_location("chk_bsm_tree", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(root)


def main(src=SRC, dst=DST, out=None):
    want = full_shas()
    a, b = walk(src), walk(dst)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "src": src, "dst": dst, "n_src": len(a), "n_dst": len(b), "differing_files": diff, "expected_files": sorted([TRAINER, NEWTEST]),
           "only_in_dst": sorted(set(b) - set(a)), "only_in_src": sorted(set(a) - set(b)), "diff_json": DIFF_JSON, "diff_json_after": want,
           "code_file_sha256": {k: b.get(k) for k in (TRAINER, NEWTEST)}, "src_trainer_sha256": a.get(TRAINER),
           "unchanged_files_sha256": {k: {"src": a.get(k), "dst": b.get(k), "prefix": v} for k, v in UNCHANGED.items()},
           "manifest_sha256": manifest(dst), "src_manifest_sha256": manifest(src), "src_manifest_expected_prefix": SRC_MANIFEST_PREFIX}
    res["ok"] = bool(diff == sorted([TRAINER, NEWTEST]) and res["only_in_src"] == [] and res["only_in_dst"] == [NEWTEST]
                     and all(want.get(k) and b.get(k) == want.get(k) for k in (TRAINER, NEWTEST))
                     and (b.get(TRAINER) or "").startswith(TRAINER_AFTER_PREFIX) and (b.get(NEWTEST) or "").startswith(NEWTEST_PREFIX)
                     and a.get(TRAINER) == TRAINER_BEFORE
                     and all(a.get(k) == b.get(k) and (b.get(k) or "").startswith(v) for k, v in UNCHANGED.items())
                     and res["src_manifest_sha256"].startswith(SRC_MANIFEST_PREFIX) and res["manifest_sha256"] != res["src_manifest_sha256"])
    out = out or KIT14 + "/records/TREE_OK_BSM.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res)[:1800])
    print("ZZ BSM TREE", "OK" if res["ok"] else "FAIL")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:4] if len(sys.argv) >= 4 else ())))
