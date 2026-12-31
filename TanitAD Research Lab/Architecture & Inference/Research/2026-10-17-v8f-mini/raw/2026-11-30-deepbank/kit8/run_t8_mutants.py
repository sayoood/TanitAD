"""run_t8_mutants.py -- mutation run of test_t8_gate.py: each mutant is a copy of dscale10k_check_t8.py with ONE pin of the T8 gate deleted (exact string replacement, asserted to apply once);
the whole test file is run against it (env T8_CHECKER_PATH) and must go RED (non-zero exit). The unmutated checker must be green. Results: kit8/MUTANTS_RESULT_T8.txt.
Own temp (the mutant copies and the pytest basetemps) is deleted at the end, by literal path, and logged."""
import os, shutil, subprocess, sys, time

KIT8 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/t8_mut_tmp"
if len(sys.argv) > 1 and sys.argv[1] == "--tmp":                      # a trial run outside the chain's own scratch (the caller deletes it)
    TMP = sys.argv[2].replace("\\", "/")
SRC = KIT8 + "/dscale10k_check_t8.py"
MUTANTS = {
    "M1_label_pin_removed": ('    if a.get("--dagger-label") != [T8_LABEL]:\n        bad.append(f"T8 --dagger-label reads', '    if False:\n        bad.append(f"T8 --dagger-label reads'),
    "M2_pins_not_required": ('REQUIRED_T8 = ("C-T8-PINS",)', 'REQUIRED_T8 = ()'),
    "M3_no_cache_flag_rule_removed": ('T8_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")', 'T8_NO_FLAGS = ()'),
    "M4_tree_name_not_checked": ('    if os.path.basename(root.rstrip("/\\\\")) != T7_TREE_BASENAME:\n        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db\'s trainer under the T8 name', '    if False:\n        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db\'s trainer under the T8 name'),
    "M5_pair_flags_unchecked": ('    if only_a != ["--dagger-label"]:', '    if False:'),
    "M6_eligibility_unchanged_unchecked": ('    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):', '    if False:'),
    "M7_dose_pin_removed": ('    if a.get("--dagger-p") != [T8_P]:\n        bad.append(f"T8 --dagger-p reads', '    if False:\n        bad.append(f"T8 --dagger-p reads'),
    "M8_c5_per_tick_unchecked": ('        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):\n            bad.append(f"C5: speed_v1 replaced', '        if False:\n            bad.append(f"C5: speed_v1 replaced'),
    "M9_c5_selfcheck_binding_unchecked": ('    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:', '    if False:'),
    "M10_c5_consistency_unchecked": ('    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or', '    if False and cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or'),
    "M11_bank_pin_removed": ('    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):\n        bad.append(f"T8 --dagger-bank', '    if False:\n        bad.append(f"T8 --dagger-bank'),
    "M12_probe_reach_unchecked": ('    if not (isinstance(rc, int) and rc > 0):\n        bad.append(f"dagger_probe.rl_label_rows_changed', '    if False:\n        bad.append(f"dagger_probe.rl_label_rows_changed'),
    "M13_ticks_pin_not_applied_to_t8": ('    if kind not in ("T6", "T7", "T8"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7"):\n        return []\n    if b is None:'),
    "M14_c5_label_unchecked": ('    if c5.get("label") != T8_LABEL:', '    if False:'),
}


def run(path, tag):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, T8_CHECKER_PATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT8 + "/test_t8_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-1:]
    return r.returncode, tail[0] if tail else ""


def main():
    os.makedirs(TMP, exist_ok=True)
    src = open(SRC, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in src else "\n"
    s0 = src.replace("\r\n", "\n")
    lines = []
    rc, tail = run(SRC, "green")
    lines.append(f"GREEN (unmutated checker): rc {rc}  {tail}")
    ok = rc == 0
    for name, (old, new) in MUTANTS.items():
        assert s0.count(old) == 1, f"{name}: pattern found {s0.count(old)} times"
        m = s0.replace(old, new)
        p = f"{TMP}/{name}.py"
        open(p, "w", encoding="utf-8", newline="").write(m.replace("\n", nl) if nl == "\r\n" else m)
        rc, tail = run(p, name)
        lines.append(f"{name}: rc {rc} -> {'RED (as required)' if rc != 0 else 'GREEN (NOT caught)'}  {tail}")
        ok = ok and rc != 0
    lines.append("ZZ T8 MUTANTS " + ("ALL RED, control green" if ok else "NOT ALL CAUGHT"))
    open(KIT8 + "/MUTANTS_RESULT_T8.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_t8_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
