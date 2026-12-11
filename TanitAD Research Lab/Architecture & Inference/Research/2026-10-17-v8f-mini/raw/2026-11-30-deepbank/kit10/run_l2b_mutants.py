"""run_l2b_mutants.py -- mutation run of test_l2b_gate.py: each mutant is a copy of dscale10k_check_l2b.py (or of l2b_arm_run.py for the C3 rules) with ONE pin of the L2B gate deleted or loosened (exact string
replacement, asserted to apply once); the whole test file is run against it (env L2B_CHECKER_PATH / L2B_ARM_RUN_PATH) and must go RED. RED means: pytest rc 1 AND a summary line naming failures. The unmutated files
must be green (rc 0, a "passed" summary). Every run records the pytest SUMMARY LINE and the STDERR TAIL; a mutant whose summary line is empty is NO-SUMMARY and does not count as caught.
Results: kit10/MUTANTS_RESULT_L2B.txt. Own temp (mutant copies, pytest basetemps) is deleted at the end, by literal path, and logged.
usage: run_l2b_mutants.py [--tmp DIR] [--workers N] [--only NAME,NAME]"""
import concurrent.futures, os, shutil, subprocess, sys, time

KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/l2b_mut_tmp"
WORKERS = 3
ONLY = None
av = sys.argv[1:]
while av:
    f = av.pop(0)
    if f == "--tmp":
        TMP = av.pop(0).replace("\\", "/")
    elif f == "--workers":
        WORKERS = int(av.pop(0))
    elif f == "--only":
        ONLY = set(av.pop(0).split(","))
CHK = KIT10 + "/dscale10k_check_l2b.py"
ARM = KIT10 + "/l2b_arm_run.py"
# name -> (target file, old, new)
MUTANTS = {
    "M1_head_pin_removed": (CHK, '    if a.get("--along-head") != ["on"]:\n        bad.append(f"L2B --along-head reads', '    if False:\n        bad.append(f"L2B --along-head reads'),
    "M2_head_off_accepted": (CHK, '    if a.get("--along-head") != ["on"]:\n        bad.append(f"L2B --along-head reads', '    if a.get("--along-head") not in (["on"], ["off"]):\n        bad.append(f"L2B --along-head reads'),
    "M3_pins_not_required": (CHK, 'REQUIRED_L2B = ("C-L2B-PINS",)', 'REQUIRED_L2B = ()'),
    "M4_dose_pin_removed": (CHK, '    if a.get("--dagger-p") != [L2B_P]:\n        bad.append(f"L2B --dagger-p reads', '    if False:\n        bad.append(f"L2B --dagger-p reads'),
    "M5_no_label_flag_rule_removed": (CHK, 'L2B_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb", "--dagger-label")', 'L2B_NO_FLAGS = ()'),
    "M6_tree_name_not_checked": (CHK, '    if os.path.basename(root.rstrip("/\\\\")) != L2B_TREE_BASENAME:\n        bad.append(', '    if False:\n        bad.append('),
    "M7_code_file_full_pins_removed": (CHK, '    for rel, full in L2B_TREE_PINS.items():', '    for rel, full in {}.items():'),
    "M8_code_file_prefix_pins_removed": (CHK, '    for rel, pre in L2B_TREE_PREFIX_PINS.items():', '    for rel, pre in {}.items():'),
    "M9_bank_path_pin_removed": (CHK, '    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:', '    if False:'),
    "M10_bank_sha_pin_removed": (CHK, '    if shd != want_sha or shp != want_sha:', '    if False:'),
    "M11_ticks_pin_not_applied_to_l2b": (CHK, '    if kind not in ("T6", "T7", "T8", "T9", "L2B"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9"):\n        return []\n    if b is None:'),
    "M12_along_lever_unchecked": (CHK, '    if not ah or any(x != "on" for x in ah):', '    if False:'),
    "M13_zero_init_lever_unchecked": (CHK, '    if not az or any(x is not True for x in az):', '    if False:'),
    "M14_probe_identity_bar_loosened": (CHK, '    if not (_l2b_num(v) and v == L2B_ID_MAX):', '    if not (_l2b_num(v) and v <= 1e-2):'),
    "M15_probe_control_bars_loosened": (CHK, '        if not (_l2b_num(v) and v == 0.0):', '        if not (_l2b_num(v) and v <= 1e-6):'),
    "M16_probe_loss_grad_bar_loosened": (CHK, '    if not (_l2b_num(v) and v > 0.0):', '    if not (_l2b_num(v) and v >= 0.0):'),
    "M17_probe_bias_bar_loosened": (CHK, '    if not (_l2b_num(v) and v <= L2B_BIAS_X_TOL):', '    if not (_l2b_num(v) and v <= 1.0):'),
    "M18_declared_vs_built_unchecked": (CHK, '    if sc.get("declared_vs_built") != "PASS":\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = ', '    if False:\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = '),
    "M31_hyg_clause_removed": (CHK, '    bad += l2b_hyg_problems(sc)', '    pass'),
    "M32_along_constant_changed": (CHK, 'assert L2B_ALONG_PARAMS == 4 * 256 * 256 + 256 + 256 + 1', 'L2B_ALONG_PARAMS = 262656'),
    "M19_probe_pass_unchecked": (CHK, '    if pr.get("pass") is not True:\n        bad.append("along_head_probe does not read pass")', '    if False:\n        bad.append("along_head_probe does not read pass")'),
    "M20_c5_record_allowed": (CHK, '    if c5 is not None:\n        bad.append("an L2B arm carries no C5', '    if False:\n        bad.append("an L2B arm carries no C5'),
    "M21_default_label_only_unchecked": (CHK, '    if lab - {"human"}:', '    if False:'),
    "M22_pair_dispatch_removed": (CHK, '    if arm in RH_ARMS and RH_ARMS[arm][0] == "L2B":                                      # L2B: the L2B <-> T6 pair\n        return l2b_pair_problems(toks, pair_toks, arm, token)\n', ''),
    "M23_pair_flag_set_unchecked": (CHK, '    if only_a != ["--along-head"] or only_b:', '    if False:'),
    "M24_template_allows_no_head": (CHK, '({"--along-head"} if kind == "L2B" else set())', 'set()'),
    "M25_kind_not_registered": (CHK, 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9")'),
    "M26_mint_put_renamed": (CHK, '            put("C-L2B-PINS", l2b_pins_problems(', '            put("C-L2B-PINS-X", l2b_pins_problems('),
    "M27_c3_check_removed_from_arm_run": (ARM, '        bad += c3_problems_from(ck["model"], ck["opt"], names)', '        pass'),
    "M28_c3_nonzero_weight_unchecked": (ARM, '        if not nz:\n            bad.append(', '        if False:\n            bad.append('),
    "M29_c3_optimiser_state_unchecked": (ARM, '        if i not in st and str(i) not in st:', '        if False:'),
    "M30_summary_along_head_unchecked": (ARM, '    if s.get("along_head") != "on":', '    if False:'),
}


def run(chk_path, arm_path, tag):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, L2B_CHECKER_PATH=chk_path, L2B_ARM_RUN_PATH=arm_path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT10 + "/test_l2b_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = out[-1] if out else ""
    err = [ln for ln in r.stderr.splitlines() if ln.strip()][-3:]
    return r.returncode, summary, " | ".join(e.strip()[:160] for e in err)


def one(name):
    target, old, new = MUTANTS[name]
    s0 = open(target, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s0 else "\n"
    s0 = s0.replace("\r\n", "\n")
    c = s0.count(old)
    assert c == 1, f"{name}: pattern found {c} times"
    m = s0.replace(old, new)
    p = f"{TMP}/{name}.py"
    open(p, "w", encoding="utf-8", newline="").write(m.replace("\n", nl) if nl == "\r\n" else m)
    chk, arm = (p, ARM) if target == CHK else (CHK, p)
    rc, summ, err = run(chk, arm, name)
    red = rc == 1 and "failed" in summ
    verdict = "RED (as required)" if red else ("NO-SUMMARY (NOT counted as caught)" if not summ else "GREEN (NOT caught)" if rc == 0 else f"rc {rc} without a failure summary (NOT counted as caught)")
    return name, red, f"{name}: rc {rc} -> {verdict}  summary: {summ!r}  stderr tail: {err!r}"


def main():
    os.makedirs(TMP, exist_ok=True)
    lines = []
    rc, summ, err = run(CHK, ARM, "green")
    gok = rc == 0 and "passed" in summ and "failed" not in summ
    lines.append(f"GREEN (unmutated checker and arm_run): rc {rc}  summary: {summ!r}  stderr tail: {err!r}")
    ok = gok
    names = [n for n in MUTANTS if not ONLY or n in ONLY]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        def safe(n):
            try:
                return one(n)
            except Exception as e:  # noqa: BLE001
                return n, False, f"{n}: ERROR while building or running the mutant (NOT counted as caught): {e!r}"
        res = list(ex.map(safe, names))
    for name, red, line in res:
        lines.append(line)
        ok = ok and red
    lines.append(f"ZZ L2B MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {sum(r[1] for r in res)} of {len(res)} RED")
    open(KIT10 + "/MUTANTS_RESULT_L2B.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_l2b_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
