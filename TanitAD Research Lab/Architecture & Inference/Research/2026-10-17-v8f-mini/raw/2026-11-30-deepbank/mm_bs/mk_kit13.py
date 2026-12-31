"""mk_kit13.py -- kit13 = kit12 with the arm names BS4_sK, W 4.0 and its own paths (PREREG_L2_BS4). Mechanical, counted replacements on a fresh copy; no check is
removed. The tree (tree_bs), the checker kind "BS" and the trainer are unchanged. G-SUITE / tree / bank records are carried over byte for byte (bound to the tree manifest);
G-EVAL / G-CKPT records are NOT copied: bs_records.py runs them again on the BS4 argv. Refuses an existing kit13."""
import os, re, shutil
D = "F:/TanitAD-scratch/rollhist/deepbank"
A, B = D + "/kit12", D + "/kit13"
assert not os.path.exists(B)
os.makedirs(B + "/records/arms")
FILES = [f for f in sorted(os.listdir(A)) if f.endswith((".py", ".cmd"))]
FILES = [f for f in FILES if f not in ("patch_checker_bs.py", "bank_kin3_check.py", "bs_suite.py", "run_bs_suite.cmd", "after_suite.py", "run_after_suite.cmd")]
RULES = [(r"kit12", "kit13"), (r"KIT12", "KIT13"), (r"BS_s(?=[01K{\[(])", "BS4_s"), (r"PI_GO_BS(?![0-9A-Za-z_])", "PI_GO_BS4"), (r"PREREG_L2_BS(?![0-9A-Za-z_])", "PREREG_L2_BS4"),
         (r"done_bs(?![0-9A-Za-z_])", "done_bs4"), (r"bs_logs", "bs4_logs"), (r"bs_chain\.rc", "bs4_chain.rc"), (r"bs_test_bt", "bs4_test_bt"), (r"bs_mut_tmp", "bs4_mut_tmp"), (r"ZZ BS CHAIN", "ZZ BS4 CHAIN"),
         (r'"w_along_sup": 1\.0', '"w_along_sup": 4.0'), (r'"--w-along-sup", "1\.0"', '"--w-along-sup", "4.0"'), (r'("BS_W"(?:, |\) == ))"1\.0"', r'\1"4.0"'), (r"--w 1\.0", "--w 4.0"),
         (r"w_along_sup=1\.0", "w_along_sup=4.0")]
tot = {p: 0 for p, _ in RULES}
for f in FILES:
    s = open(f"{A}/{f}", encoding="utf-8", newline="").read()
    for p, r in RULES:
        s, n = re.subn(p, r, s)
        tot[p] += n
    open(f"{B}/{f}", "w", encoding="utf-8", newline="").write(s)
for p, n in tot.items():
    print(f"{n:4d}  {p}")
for f in ("TREE_OK_BS.json", "gsuite_bs.json", "bank_kin3_arc_s0.json", "bank_kin3_arc_s1.json", "taniteval_copy_check.json"):
    shutil.copy2(f"{A}/records/{f}", f"{B}/records/{f}")
print("files", len(FILES))
for f in FILES:
    for i, l in enumerate(open(f"{B}/{f}", encoding="utf-8"), 1):
        if re.search(r'(?<![0-9.])1\.0(?![0-9])', l) and re.search(r"BS_W|along_sup|w-along|\bW\b", l):
            print("CHECK", f, i, l.strip()[:210])
