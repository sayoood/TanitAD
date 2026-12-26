#!/usr/bin/env python3
"""bhd_tree.py -- tree identity for the BHD arms (CPU, seconds). kit10/patch_l2b.py --check (read only) PASS against tree_recov_f; tree_l2b == tree_recov_f blob by blob EXCEPT exactly the 3 patched files (no extra, no missing);
tree_recov_f is the file-by-file sha256-verified copy of the (deleted 2026-12-08) C: tree_recov (kit10/records/move_c_trees.json); the tree manifest sha256 (the SAME function the checker uses) must equal
c81acc5a... (the manifest kit10's G-SUITE / G-EVAL / G-CKPT records name). Writes kit11/records/TREE_OK_BHD.json."""
import hashlib, importlib.util, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT10 = "F:/TanitAD-scratch/rollhist/deepbank/kit10"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
SRC = "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"
DST = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
THREE = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py"]
MANIFEST_PREFIX = "c81acc5a"


def walk(r):
    o = {}
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            p = os.path.join(dp, f)
            o[os.path.relpath(p, r).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return o


def manifest(root):
    spec = importlib.util.spec_from_file_location("chk_bhd_tree", KIT11 + "/dscale10k_check_bhd.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(root)


def main(src=SRC, dst=DST, out=None):
    p = subprocess.run([PY, "-I", KIT10 + "/patch_l2b.py", "--check", src, dst], capture_output=True, text=True, encoding="utf-8", errors="replace")
    a, b = walk(src), walk(dst)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "patch_check_rc": p.returncode, "patch_check_tail": (p.stdout + p.stderr).strip()[-300:],
           "src": src, "dst": dst, "n_src": len(a), "n_dst": len(b), "differing_files": diff, "expected_three": THREE,
           "patch_sha256": hashlib.sha256(open(KIT10 + "/patch_l2b.py", "rb").read()).hexdigest(),
           "code_file_sha256": {k: b.get(k) for k in THREE}, "manifest_sha256": manifest(dst), "src_manifest_sha256": manifest(src), "manifest_expected_prefix": MANIFEST_PREFIX}
    res["ok"] = bool(p.returncode == 0 and diff == sorted(THREE) and res["manifest_sha256"].startswith(MANIFEST_PREFIX) and res["manifest_sha256"] != res["src_manifest_sha256"])
    out = out or KIT11 + "/records/TREE_OK_BHD.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res)[:1800])
    print("ZZ BHD TREE", "OK" if res["ok"] else "FAIL")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
