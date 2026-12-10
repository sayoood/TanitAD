"""shim_gate_tests.py -- kit7 / kit8 / kit9 gate tests can no longer run as written: they hard-code C:/Users/Admin/deepbank/tree_recov and tree_db, both deleted on 2026-12-08 after a file-by-file sha256 check
(kit10/records/move_c_trees.json: copies F:/.../tree_recov_f and F:/.../c_moved/tree_db). This script makes SHIMMED COPIES of the three test files under kit11/shim_tests/ (own files; kit7/8/9 are not touched) with exactly these
text replacements: the `KITn = os.path.dirname(...)` line -> the literal kitn path, TREE_RECOV -> F:/TanitAD-scratch/kit11_tmp/shim/tree_recov (a copy of tree_recov_f, basename tree_recov), TREE_DB -> F:/.../c_moved/tree_db.
Nothing else changes. The chain-level comparison is DIFFERENTIAL: each shimmed file is run twice, against its own kit's checker (control) and against the BHD checker, and the failing test-name sets must be identical (and the
BHD run must not fail anything the control passes).  usage: shim_gate_tests.py [--copy-tree]"""
import os, shutil, sys, time
K = "F:/TanitAD-scratch/rollhist/deepbank"
OUT = K + "/kit11/shim_tests"
SHIM_TREE = "F:/TanitAD-scratch/kit11_tmp/shim/tree_recov"
os.makedirs(OUT, exist_ok=True)
for n in (7, 8, 9):
    s = open(f"{K}/kit{n}/test_t{n}_gate.py", encoding="utf-8", newline="").read()
    old = f'KIT{n} = os.path.dirname(os.path.abspath(__file__)).replace("\\\\", "/")'
    assert s.count(old) == 1, (n, s.count(old))
    s = s.replace(old, f'KIT{n} = "{K}/kit{n}"')
    for a, b in (('TREE_RECOV = "C:/Users/Admin/deepbank/tree_recov"', f'TREE_RECOV = "{SHIM_TREE}"'), ('TREE_DB = "C:/Users/Admin/deepbank/tree_db"', f'TREE_DB = "{K}/c_moved/tree_db"')):
        assert s.count(a) == 1, (n, a)
        s = s.replace(a, b)
    open(f"{OUT}/test_t{n}_gate.py", "w", encoding="utf-8", newline="").write(s)
    print("wrote", f"{OUT}/test_t{n}_gate.py")
if "--copy-tree" in sys.argv:
    if os.path.isdir(SHIM_TREE):
        print("shim tree exists; kept")
    else:
        shutil.copytree(K + "/tree_recov_f", SHIM_TREE, ignore=shutil.ignore_patterns("__pycache__"))
        print("copied tree_recov_f ->", SHIM_TREE)
