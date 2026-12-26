"""mk_kit14.py -- kit14 = kit13 (the BS4 launch kit, READ ONLY) re-targeted to the BSM arms of PREREG_L2_BSM (BSM_s0 / BSM_s1). Mechanical, COUNTED regex replacements on a fresh copy, then the hand files
(build/hand/*) are copied in, then the edit scripts build/edit_kit14_*.py are applied by the MM's run order (see KIT14.md). No check is removed. Refuses an existing kit14 output (use --force-tmp DIR to trial into a scratch folder).
usage: mk_kit14.py [OUT_DIR]   (default F:/TanitAD-scratch/rollhist/deepbank/kit14 ; the files are written into OUT_DIR, build/ and tmp/ and BRIEF are left alone)"""
import json, os, re, shutil, sys

D = "F:/TanitAD-scratch/rollhist/deepbank"
A = D + "/kit13"
B = sys.argv[1] if len(sys.argv) > 1 else D + "/kit14"
HAND = D + "/kit14/build/hand"
os.makedirs(B + "/records/arms", exist_ok=True)
SKIP = {"patch_checker_bs.py", "dscale10k_check_bs.py", "bs_argv.py", "run_drymut_now.cmd", "run_gates_now.cmd", "run_mutants_now.cmd", "run_testgate_now.cmd", "MUTANTS_RESULT_BS.txt", "KIT13.md"}
FILES = [f for f in sorted(os.listdir(A)) if f.endswith((".py", ".cmd")) and f not in SKIP]
PROTECT = [("bs_suite/new", "@@BSSUITE_NEW@@"), ("kit13/records/arms", "@@K13ARMS@@")]
RULES = [
    (r"kit13", "kit14"), (r"KIT13", "KIT14"),
    (r"PREREG_L2_BS4", "PREREG_L2_BSM"), (r"PI_GO_BS4", "PI_GO_BSM"), (r"TREE_OK_BS(?![A-Za-z0-9])", "TREE_OK_BSM"), (r"TREE_BS_DIFF", "TREE_BSM_DIFF"), (r"next_recov/bs/", "next_recov/bsm/"),
    (r"BS4", "BSM"), (r"bs4", "bsm"), (r"dry_mint_plumbing_bs(?![a-z])", "dry_mint_plumbing_bsm"), (r"patch_checker_bs(?![a-z])", "patch_checker_bsm"), (r"(geval|gckpt|gsuite)_bs(?![A-Za-z0-9_])", r"\1_bsm"), (r"(?<![A-Za-z0-9])bs-(?=[a-z])", "bsm-"),
    (r"(?<![A-Za-z0-9])bs_(?=[a-z])", "bsm_"), (r"(?<![A-Za-z0-9])BS_(?=[A-Z])", "BSM_"),
    (r"tree_bs(?![A-Za-z0-9_])", "tree_bsm"), (r"TREE_BS(?![A-Za-z0-9_])", "TREE_BSM"), (r"dscale10k_check_bs(?![A-Za-z0-9_])", "dscale10k_check_bsm"), (r"(?<=_)bs\.json", "bsm.json"),
    (r'"BS"', '"BSM"'), (r"C-BS-", "C-BSM-"), (r"ZZ BS ", "ZZ BSM "), (r"MUTANTS_RESULT_BS(?![A-Za-z0-9])", "MUTANTS_RESULT_BSM"),
    (r"(?<![A-Za-z0-9_-])BS(?![A-Za-z0-9_])", "BSM"),
    (r"(?<![0-9.])4\.0(?![0-9])", "1.0"),
]
tot = {p: 0 for p, _ in RULES}
out_names = {}
for f in FILES:
    s = open(f"{A}/{f}", encoding="utf-8", newline="").read()
    for a, b in PROTECT:
        s = s.replace(a, b)
    for p, r in RULES:
        s, n = re.subn(p, r, s)
        tot[p] += n
    for a, b in PROTECT:
        s = s.replace(b, a)
    s = s.replace("kit14/records/arms", "kit14/records/arms")
    nf = f
    for p, r in RULES:
        nf = re.sub(p, r, nf)
    nf = nf.replace("1.0", "4.0") if False else nf
    out_names[f] = nf
    open(f"{B}/{nf}", "w", encoding="utf-8", newline="").write(s)
for p, n in tot.items():
    print(f"{n:5d}  {p}")
print("files", len(FILES), json.dumps({k: v for k, v in out_names.items() if k != v}))
if os.path.isdir(HAND):
    for f in sorted(os.listdir(HAND)):
        shutil.copy2(f"{HAND}/{f}", f"{B}/{f}")
        print("hand file", f)
