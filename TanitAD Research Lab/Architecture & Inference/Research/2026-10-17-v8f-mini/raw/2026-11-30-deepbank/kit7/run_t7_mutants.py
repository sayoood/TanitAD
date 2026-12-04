"""run_t7_mutants.py -- mutation run of test_t7_gate.py: each mutant is a copy of dscale10k_check_t7.py with ONE pin of the T7 gate deleted (exact string replacement, asserted to apply once);
the whole test file is run against it (env T7_CHECKER_PATH) and must go RED (non-zero exit). The unmutated checker must be green. Results: kit7/MUTANTS_RESULT.txt.
Own temp (the mutant copies and the pytest basetemps) is deleted at the end, by literal path, and logged."""
import os, shutil, subprocess, sys, time

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/t7_mut_tmp"
SRC = KIT7 + "/dscale10k_check_t7.py"
MUTANTS = {
    "M1_label_pin_removed": ('    if a.get("--dagger-label") != [T7_LABEL]:\n        bad.append(f"T7 --dagger-label reads', '    if False:\n        bad.append(f"T7 --dagger-label reads'),
    "M2_pins_not_required": ('REQUIRED_T7 = ("C-T7-PINS",)', 'REQUIRED_T7 = ()'),
    "M3_cache_not_bound": ('"--tac-src-clips", "--dagger-label-cache")', '"--tac-src-clips")'),
    "M4_tree_name_not_checked": ('    if os.path.basename(root.rstrip("/\\\\")) != T7_TREE_BASENAME:', '    if False:'),
    "M5_pair_flags_unchecked": ('    if only_a != ["--dagger-label", RK_CACHE_FLAG]:', '    if False:'),
    "M6_cache_sha_unchecked": ('    if csha is None or cs != {csha}:', '    if False:'),
    "M7_widening_unchecked": ('    if not (isinstance(ne, int) and isinstance(na, int) and na > ne):', '    if False:'),
    "M8_dose_pin_removed": ('    if a.get("--dagger-p") != [T7_P]:\n        bad.append(f"T7 --dagger-p reads', '    if False:\n        bad.append(f"T7 --dagger-p reads'),
}


def run(path, tag):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, T7_CHECKER_PATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT7 + "/test_t7_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    lines.append("ZZ T7 MUTANTS " + ("ALL RED, control green" if ok else "NOT ALL CAUGHT"))
    open(KIT7 + "/MUTANTS_RESULT.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_t7_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
