#!/usr/bin/env python3
"""t8_tree.py -- tree identity check for T8 (CPU, seconds): C:/Users/Admin/deepbank/tree_recov == F:/TanitAD-scratch/rollhist/recov/tree_recov blob by blob, the card's edited-file sha256 prefixes, no extra
file (kit7/t7_tree.py's check_recov, imported read only), AND the tree manifest sha256 equals the one kit7's reused G-EVAL / G-CKPT / G-SUITE records name. Writes kit8/records/TREE_OK_T8.json (never kit7's).
usage: t8_tree.py"""
import json, os, sys, time, importlib.util
sys.dont_write_bytecode = True
KIT8 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m


def main():
    T7 = _load("t7_tree_ro", KIT7 + "/t7_tree.py")
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "recov": T7.check_recov()}
    ck = _load("chk_t8_tree", KIT8 + "/dscale10k_check_t8.py")
    msha = ck.tree_manifest_sha(T7.RECOV_C)
    recs = {}
    for fn in ("geval_t7.json", "gckpt_t7.json", "gsuite_t7.json"):
        r = json.load(open(f"{KIT7}/records/{fn}", encoding="utf-8"))
        recs[fn] = {"pass": r.get("pass"), "manifest": r.get("tree_manifest_sha256", r.get("new_tree_manifest_sha256"))}
    res["manifest_sha256"] = msha
    res["records"] = recs
    res["records_name_this_tree"] = all(v["pass"] is True and v["manifest"] == msha for v in recs.values())
    os.makedirs(KIT8 + "/records", exist_ok=True)
    json.dump(res, open(KIT8 + "/records/TREE_OK_T8.json", "w"), indent=1)
    print(json.dumps(res)[:1500])
    ok = res["recov"]["ok"] and res["records_name_this_tree"]
    print("ZZ T8 TREE", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
