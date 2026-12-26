"""run_bhd_mutants.py -- mutation run of test_bhd_gate.py: each mutant is a copy of dscale10k_check_bhd.py (or of bhd_arm_run.py for the C3 / label rules) with ONE pin of the BHD gate deleted or loosened (exact string
replacements, each asserted to apply once); the whole test file is run against it (env BHD_CHECKER_PATH / BHD_ARM_RUN_PATH) and must go RED. RED means: pytest rc 1 AND a summary line naming failures. The unmutated files
must be green (rc 0, a "passed" summary). Every run records the pytest SUMMARY LINE and the STDERR TAIL; a mutant whose summary line is empty is NO-SUMMARY and does not count as caught.
Results: kit11/MUTANTS_RESULT_BHD.txt. Own temp (mutant copies, pytest basetemps) is deleted at the end, by literal path, and logged.
usage: run_bhd_mutants.py [--tmp DIR] [--workers N] [--only NAME,NAME] [--check-anchors]"""
import concurrent.futures, os, shutil, subprocess, sys, time

KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/bhd_mut_tmp"
WORKERS = 3
ONLY = None
CHECK_ONLY = False
av = sys.argv[1:]
while av:
    f = av.pop(0)
    if f == "--tmp":
        TMP = av.pop(0).replace("\\", "/")
    elif f == "--workers":
        WORKERS = int(av.pop(0))
    elif f == "--only":
        ONLY = set(av.pop(0).split(","))
    elif f == "--check-anchors":
        CHECK_ONLY = True
CHK = KIT11 + "/dscale10k_check_bhd.py"
ARM = KIT11 + "/bhd_arm_run.py"
TREE_LOOPS = ('(tree_recov\'s trainer under the BHD name is refused)")\n    for rel, full in L2B_TREE_PINS.items():\n        fp = os.path.join(root, *rel.split("/"))\n        if not os.path.isfile(fp) or sha_file(fp) != full:\n'
              '            bad.append(f"{rel} under the tree does not hash to the card\'s {full[:12]}...")\n    for rel, pre in L2B_TREE_PREFIX_PINS.items():')
BANK_SHA = ('BHD --dagger-bank {bk!r} / the pair\'s {bkp!r} is not T6\'s {want_bk!r}")\n    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]\n    if shd != want_sha or shp != want_sha:')
# name -> (target file, [(old, new), ...]); every old must occur exactly once in the target
MUTANTS = {
    "B01_head_pin_removed": (CHK, [('    if a.get("--along-head") != ["on"]:\n        bad.append(f"BHD --along-head reads', '    if False:\n        bad.append(f"BHD --along-head reads')]),
    "B02_head_off_accepted": (CHK, [('    if a.get("--along-head") != ["on"]:\n        bad.append(f"BHD --along-head reads', '    if a.get("--along-head") not in (["on"], ["off"]):\n        bad.append(f"BHD --along-head reads')]),
    "B03_pins_not_required": (CHK, [('REQUIRED_BHD = ("C-BHD-PINS",)', 'REQUIRED_BHD = ()')]),
    "B04_dose_pin_removed": (CHK, [('    if a.get("--dagger-p") != [BHD_P]:\n        bad.append(f"BHD --dagger-p reads', '    if False:\n        bad.append(f"BHD --dagger-p reads')]),
    "B05_label_pin_removed": (CHK, [('    if a.get("--dagger-label") != [BHD_LABEL]:\n        bad.append(f"BHD --dagger-label reads', '    if False:\n        bad.append(f"BHD --dagger-label reads')]),
    "B06_no_flag_rule_removed": (CHK, [('BHD_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")', 'BHD_NO_FLAGS = ()')]),
    "B07_tree_name_not_checked": (CHK, [('    if os.path.basename(root.rstrip("/\\\\")) != L2B_TREE_BASENAME:\n        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov\'s trainer under the BHD',
                                         '    if False:\n        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov\'s trainer under the BHD')]),
    "B08_code_file_full_pins_removed": (CHK, [(TREE_LOOPS, TREE_LOOPS.replace("for rel, full in L2B_TREE_PINS.items():", "for rel, full in {}.items():"))]),
    "B09_code_file_prefix_pins_removed": (CHK, [(TREE_LOOPS, TREE_LOOPS.replace("for rel, pre in L2B_TREE_PREFIX_PINS.items():", "for rel, pre in {}.items():"))]),
    "B10_bank_path_pin_removed": (CHK, [('    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:\n        bad.append(f"BHD --dagger-bank', '    if False:\n        bad.append(f"BHD --dagger-bank')]),
    "B11_bank_sha_pin_removed": (CHK, [(BANK_SHA, BANK_SHA.replace("    if shd != want_sha or shp != want_sha:", "    if False:"))]),
    "B12_ticks_pin_not_applied_to_bhd": (CHK, [('    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9", "L2B"):\n        return []\n    if b is None:')]),
    "B13_hyg_clause_removed": (CHK, [('hyg=bhd_hyg_problems)', 'hyg=lambda sc: [])')]),
    "B14_hyg_n_trainable_constant_wrong": (CHK, [('BHD_N_TRAINABLE = BHD_BASE_N_TRAINABLE + L2B_ALONG_PARAMS', 'BHD_N_TRAINABLE = BHD_BASE_N_TRAINABLE')]),
    "B15_label_rules_removed_from_selfcheck": (CHK, [('        bad += bhd_label_problems(sc)', '        pass')]),
    "B16_label_lever_unchecked_both_rules": (CHK, [('    if lab != {BHD_LABEL}:', '    if False:'), ('    if lab - ({"human"} if allow_label is None else {allow_label}):', '    if False:')]),
    "B17_eligibility_unchecked": (CHK, [('    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):\n        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")',
                                         '    if False:\n        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")')]),
    "B18_label_rows_changed_unchecked": (CHK, [('    if not (isinstance(rc, int) and rc > 0):\n        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")\n    return bad\n\n\ndef bhd_selfcheck_problems(sc) -> list:',
                                               '    if False:\n        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")\n    return bad\n\n\ndef bhd_selfcheck_problems(sc) -> list:')]),
    "B19_c5_ticks_unchecked": (CHK, [('    for t in BHD_C5_TICKS:\n        v = rep_t.get(str(t))', '    for t in ():\n        v = rep_t.get(str(t))')]),
    "B20_c5_not_bound_to_selfcheck": (CHK, [('bad.append(f"C5 record\'s label reads {c5.get(\'label\')!r}, expected {BHD_LABEL!r}")\n    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:',
                                             'bad.append(f"C5 record\'s label reads {c5.get(\'label\')!r}, expected {BHD_LABEL!r}")\n    if False:')]),
    "B21_c5_record_not_required": (CHK, [('    if not isinstance(c5, dict):\n        return [f"no C5 record ({BHD_C5_FILE}', '    if not isinstance(c5, dict):\n        return []  # [f"no C5 record ({BHD_C5_FILE}')]),
    "B22_c5_selfcheck_ok_unchecked": (CHK, [('    if c5.get("selfcheck_ok") is not True:\n        bad.append("C5: the trainer\'s own selfcheck inside the recorder did not pass")\n    return bad\n\n\ndef bhd_share_problems',
                                             '    if False:\n        bad.append("C5: the trainer\'s own selfcheck inside the recorder did not pass")\n    return bad\n\n\ndef bhd_share_problems')]),
    "B23_c5_not_called_by_pins": (CHK, [('    bad += bhd_c5_problems(c5, arm, sc_sha)\n    return bad', '    return bad')]),
    "B24_pair_dispatch_removed": (CHK, [('    if arm in RH_ARMS and RH_ARMS[arm][0] == "BHD":                                      # BHD: the BHD <-> T9 pair\n        return bhd_pair_problems(toks, pair_toks, arm, token)\n', '')]),
    "B25_pair_flag_set_unchecked": (CHK, [('    if only_a != ["--along-head"] or only_b:\n        bad.append(f"flags only on the BHD side', '    if False:\n        bad.append(f"flags only on the BHD side')]),
    "B26_template_allows_no_head": (CHK, [('({"--along-head"} if kind in ("L2B", "BHD") else set())', '({"--along-head"} if kind == "L2B" else set())')]),
    "B27_template_allows_no_label": (CHK, [('kind in ("RL", "RK", "T7", "T8", "T9", "BHD")', 'kind in ("RL", "RK", "T7", "T8", "T9")')]),
    "B28_dose_not_own_in_template": (CHK, [('({"--dagger-p"} if kind in ("RHp3", "T9", "BHD") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9") else set())')]),
    "B29_dose_template_equality_applies": (CHK, [('        if kind in ("T9", "BHD"):\n            pass ', '        if kind == "T9":\n            pass ')]),
    "B30_kind_not_registered": (CHK, [('L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B")')]),
    "B31_mint_put_renamed": (CHK, [('            put("C-BHD-PINS", bhd_pins_problems(', '            put("C-BHD-PINS-X", bhd_pins_problems(')]),
    "B32_argv_pins_not_in_template_path": (CHK, [('        if kind == "BHD":\n            bad += bhd_argv_pins(a, seed)\n', '')]),
    # the shared head rules (defined once, in l2b_selfcheck_problems; BHD rides them)
    "H01_along_lever_unchecked": (CHK, [('    if not ah or any(x != "on" for x in ah):', '    if False:')]),
    "H02_zero_init_lever_unchecked": (CHK, [('    if not az or any(x is not True for x in az):', '    if False:')]),
    "H03_probe_identity_bar_loosened": (CHK, [('    if not (_l2b_num(v) and v == L2B_ID_MAX):', '    if not (_l2b_num(v) and v <= 1e-2):')]),
    "H04_probe_control_bars_loosened": (CHK, [('        if not (_l2b_num(v) and v == 0.0):', '        if not (_l2b_num(v) and v <= 1e-6):')]),
    "H05_probe_loss_grad_bar_loosened": (CHK, [('    if not (_l2b_num(v) and v > 0.0):', '    if not (_l2b_num(v) and v >= 0.0):')]),
    "H06_probe_bias_bar_loosened": (CHK, [('    if not (_l2b_num(v) and v <= L2B_BIAS_X_TOL):', '    if not (_l2b_num(v) and v <= 1.0):')]),
    "H07_declared_vs_built_unchecked": (CHK, [('    if sc.get("declared_vs_built") != "PASS":\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = ',
                                              '    if False:\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = ')]),
    "H08_probe_pass_unchecked": (CHK, [('    if pr.get("pass") is not True:\n        bad.append("along_head_probe does not read pass")', '    if False:\n        bad.append("along_head_probe does not read pass")')]),
    "H09_hyg_along_constant_changed": (CHK, [('assert L2B_ALONG_PARAMS == 4 * 256 * 256 + 256 + 256 + 1', 'L2B_ALONG_PARAMS = 262656')]),
    "H10_base_group_constant_changed": (CHK, [('BHD_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868,', 'BHD_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321738, "T": 1463867,')]),
    # the arm runner
    "A01_c3_check_removed_from_arm_run": (ARM, [('        bad += c3_problems_from(ck["model"], ck["opt"], names)', '        pass')]),
    "A02_c3_nonzero_weight_unchecked": (ARM, [('        if not nz:\n            bad.append(', '        if False:\n            bad.append(')]),
    "A03_c3_optimiser_state_unchecked": (ARM, [('        if i not in st and str(i) not in st:', '        if False:')]),
    "A04_summary_along_head_unchecked": (ARM, [('    if s.get("along_head") != "on":', '    if False:')]),
    "A05_strict_load_result_dropped": (ARM, [('        bad += strict_bad\n', '')]),
    "A06_strict_load_made_lax": (ARM, [('model.load_state_dict(ck["model"], strict=True)', 'model.load_state_dict(ck["model"], strict=False)')]),
    "A07_share_rule_dropped": (ARM, [('    bad += share_problems(s)', '    pass')]),
    "A08_share_threshold_zero": (ARM, [('SHARE_MIN = 0.30 ', 'SHARE_MIN = 0.0 ')]),
    "A09_eligibility_unchecked": (ARM, [('    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):\n        bad.append(f"eligibility not unchanged in the record', '    if False:\n        bad.append(f"eligibility not unchanged in the record')]),
    "A10_label_unchecked": (ARM, [('    if sl.get("label") != "speed_v1":', '    if False:')]),
    "A11_label_cache_block_unchecked": (ARM, [('    if "label_cache" in sl:\n        bad.append("the record carries', '    if False:\n        bad.append("the record carries')]),
}


def run(chk_path, arm_path, tag):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, BHD_CHECKER_PATH=chk_path, BHD_ARM_RUN_PATH=arm_path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/test_bhd_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = out[-1] if out else ""
    err = [ln for ln in r.stderr.splitlines() if ln.strip()][-3:]
    return r.returncode, summary, " | ".join(e.strip()[:160] for e in err)


def build(name):
    target, pairs = MUTANTS[name]
    s0 = open(target, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s0 else "\n"
    m = s0.replace("\r\n", "\n")
    for old, new in pairs:
        c = m.count(old)
        assert c == 1, f"{name}: pattern found {c} times: {old[:90]!r}"
        m = m.replace(old, new)
    return target, (m.replace("\n", nl) if nl == "\r\n" else m)


def one(name):
    target, text = build(name)
    p = f"{TMP}/{name}.py"
    open(p, "w", encoding="utf-8", newline="").write(text)
    chk, arm = (p, ARM) if target == CHK else (CHK, p)
    rc, summ, err = run(chk, arm, name)
    red = rc == 1 and "failed" in summ
    verdict = "RED (as required)" if red else ("NO-SUMMARY (NOT counted as caught)" if not summ else "GREEN (NOT caught)" if rc == 0 else f"rc {rc} without a failure summary (NOT counted as caught)")
    return name, red, f"{name}: rc {rc} -> {verdict}  summary: {summ!r}  stderr tail: {err!r}"


def main():
    if CHECK_ONLY:
        bad = []
        for n in MUTANTS:
            try:
                build(n)
            except AssertionError as e:
                bad.append(str(e))
        print("\n".join(bad) or f"all {len(MUTANTS)} anchors apply exactly once")
        return 1 if bad else 0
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
    lines.append(f"ZZ BHD MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {sum(r[1] for r in res)} of {len(res)} RED")
    open(KIT11 + "/MUTANTS_RESULT_BHD.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_bhd_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
