"""run_t9_mutants.py -- mutation run of test_t9_gate.py: each mutant is a copy of dscale10k_check_t9.py (or of t9_arm_run.py for the share rule) with ONE pin of the T9 gate deleted (exact string replacement, asserted to apply
once); the whole test file is run against it (env T9_CHECKER_PATH / T9_ARM_RUN_PATH) and must go RED. RED means: pytest rc 1 AND a summary line naming failures. The unmutated files must be green (rc 0, a "passed" summary).
Every run records the pytest SUMMARY LINE and the STDERR TAIL (kit8's runner captured stdout only and logged six mutants with an empty summary): a mutant whose summary line is empty is reported as NO-SUMMARY and does not
count as caught. Results: kit9/MUTANTS_RESULT_T9.txt. Own temp (the mutant copies and the pytest basetemps) is deleted at the end, by literal path, and logged.
usage: run_t9_mutants.py [--tmp DIR] [--workers N] [--only NAME,NAME]"""
import concurrent.futures, os, shutil, subprocess, sys, time

KIT9 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/t9_mut_tmp"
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
CHK = KIT9 + "/dscale10k_check_t9.py"
ARM = KIT9 + "/t9_arm_run.py"
# name -> (target file, old, new)
MUTANTS = {
    "M1_label_pin_removed": (CHK, '    if a.get("--dagger-label") != [T9_LABEL]:\n        bad.append(f"T9 --dagger-label reads', '    if False:\n        bad.append(f"T9 --dagger-label reads'),
    "M2_pins_not_required": (CHK, 'REQUIRED_T9 = ("C-T9-PINS",)', 'REQUIRED_T9 = ()'),
    "M3_no_cache_flag_rule_removed": (CHK, 'T9_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")', 'T9_NO_FLAGS = ()'),
    "M4_tree_name_not_checked": (CHK, '    if os.path.basename(root.rstrip("/\\\\")) != T7_TREE_BASENAME:\n        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db\'s trainer under the T9 name', '    if False:\n        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db\'s trainer under the T9 name'),
    "M5_pair_flag_sets_unchecked": (CHK, '    if only_a or only_b:\n        bad.append(f"flags only on the T9 side', '    if False:\n        bad.append(f"flags only on the T9 side'),
    "M6_eligibility_unchanged_unchecked": (CHK, '    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):\n        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r} (speed_v1 leaves the eligible index as it is)")\n    ne_ =', '    if False:\n        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r} (speed_v1 leaves the eligible index as it is)")\n    ne_ ='),
    "M7_T9_dose_pin_0.5_removed": (CHK, '    if a.get("--dagger-p") != [T9_P]:\n        bad.append(f"T9 --dagger-p reads', '    if False:\n        bad.append(f"T9 --dagger-p reads'),
    "M8_c5_per_tick_unchecked": (CHK, '        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):\n            bad.append(f"C5: speed_v1 replaced', '        if False:\n            bad.append(f"C5: speed_v1 replaced'),
    "M9_c5_selfcheck_binding_unchecked": (CHK, '    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:\n        bad.append(f"C5 record\'s selfcheck_sha256', '    if False:\n        bad.append(f"C5 record\'s selfcheck_sha256'),
    "M10_c5_consistency_unchecked": (CHK, '    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or', '    if False and cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or'),
    "M11_bank_pin_removed": (CHK, '    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):\n        bad.append(f"T9 --dagger-bank', '    if False:\n        bad.append(f"T9 --dagger-bank'),
    "M12_probe_reach_unchecked": (CHK, '    if not (isinstance(rc, int) and rc > 0):\n        bad.append(f"dagger_probe.rl_label_rows_changed', '    if False:\n        bad.append(f"dagger_probe.rl_label_rows_changed'),
    "M13_ticks_pin_not_applied_to_t9": (CHK, '    if kind not in ("T6", "T7", "T8", "T9"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8"):\n        return []\n    if b is None:'),
    "M14_c5_label_unchecked": (CHK, '    if c5.get("label") != T9_LABEL:\n        bad.append(f"C5 record\'s label', '    if False:\n        bad.append(f"C5 record\'s label'),
    "M15_T8_dose_pin_0.1_removed": (CHK, '    if a.get("--dagger-p") != [T8_P]:\n        bad.append(f"T8 --dagger-p reads', '    if False:\n        bad.append(f"T8 --dagger-p reads'),
    "M16_share_rule_0.30_removed_from_arm_run": (ARM, '    bad += share_problems(s)\n', ''),
    "M17_pair_same_dose_unchecked": (CHK, '    if a.get("--dagger-p") == b.get("--dagger-p"):\n        bad.append(f"the pair has the same --dagger-p', '    if False:\n        bad.append(f"the pair has the same --dagger-p'),
    "M18_pair_dose_0.1_unchecked": (CHK, '    if b.get("--dagger-p") != ["0.1"]:\n        bad.append(f"the T8 pair\'s --dagger-p reads', '    if False:\n        bad.append(f"the T8 pair\'s --dagger-p reads'),
    "M19_share_bar_in_checker_removed": (CHK, '    if r / n < T9_SHARE_MIN:', '    if False:'),
    "M20_pair_dispatch_removed": (CHK, '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T9":                                       # DOSE: the T9 <-> T8 pair\n        return t9_pair_problems(toks, pair_toks, arm, token)\n', ''),
    "M21_share_bar_in_arm_run_lowered": (ARM, 'SHARE_MIN = 0.30 ', 'SHARE_MIN = 0.05 '),
}


LAST = {"M6_eligibility_unchanged_unchecked", "M8_c5_per_tick_unchecked", "M9_c5_selfcheck_binding_unchecked", "M10_c5_consistency_unchecked", "M12_probe_reach_unchecked"}


def run(chk_path, arm_path, tag):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, T9_CHECKER_PATH=chk_path, T9_ARM_RUN_PATH=arm_path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT9 + "/test_t9_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    if name in LAST:                      # the same pin text exists in the T8 block and the T9 block (the T9 block was derived from T8's): mutate the T9 block, the LAST occurrence
        assert c == 2, f"{name}: pattern found {c} times, expected 2 (T8 block + T9 block)"
        i = s0.rindex(old)
        m = s0[:i] + new + s0[i + len(old):]
    else:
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
    lines.append(f"ZZ T9 MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {sum(r[1] for r in res)} of {len(res)} RED")
    open(KIT9 + "/MUTANTS_RESULT_T9.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_t9_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
