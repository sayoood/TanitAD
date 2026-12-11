#!/usr/bin/env python3
"""l2b_tree.py -- tree identity for the L2B arms (CPU, seconds). patch_l2b.py --check PASS; tree_l2b == tree_recov blob by blob EXCEPT exactly the 3 patched files (no extra, no missing);
the tree manifest sha256 (the SAME function as kit9's t9_tree.py: dscale10k_check_t9.tree_manifest_sha). Writes kit10/records/TREE_OK_L2B.json."""
import hashlib, importlib.util, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
SRC = "C:/Users/Admin/deepbank/tree_recov"
DST = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
SRC_F = "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"
THREE = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py"]


def walk(r):
    o = {}
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            p = os.path.join(dp, f)
            o[os.path.relpath(p, r).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return o


def manifest(root):
    spec = importlib.util.spec_from_file_location("chk_t9_ro", KIT9 + "/dscale10k_check_t9.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(root)


def main():
    p = subprocess.run([PY, "-I", KIT10 + "/patch_l2b.py", "--check", SRC, DST], capture_output=True, text=True, encoding="utf-8", errors="replace")
    a, b, c = walk(SRC), walk(DST), walk(SRC_F)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "patch_check_rc": p.returncode, "patch_check_tail": (p.stdout + p.stderr).strip()[-300:],
           "src": SRC, "dst": DST, "n_src": len(a), "n_dst": len(b), "differing_files": diff, "expected_three": THREE,
           "recov_f_equals_recov": a == c, "patch_sha256": hashlib.sha256(open(KIT10 + "/patch_l2b.py", "rb").read()).hexdigest(),
           "code_file_sha256": {k: b.get(k) for k in THREE}, "src_code_file_sha256": {k: a.get(k) for k in THREE[:2]},
           "manifest_sha256": manifest(DST), "src_manifest_sha256": manifest(SRC)}
    res["ok"] = p.returncode == 0 and diff == sorted(THREE) and res["recov_f_equals_recov"] and res["manifest_sha256"] != res["src_manifest_sha256"]
    os.makedirs(KIT10 + "/records", exist_ok=True)
    json.dump(res, open(KIT10 + "/records/TREE_OK_L2B.json", "w"), indent=1)
    print(json.dumps(res)[:1800])
    print("ZZ L2B TREE", "OK" if res["ok"] else "FAIL")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
