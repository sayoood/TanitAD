"""run_dose_mutants.py -- mutation run of test_dose.py: each mutant is a copy of the dose/*.py files with ONE pin deleted (exact string replacement, asserted to apply once), placed in a sibling scratch folder
next_recov/_dose_mut_tmp/<name>/ (the tests resolve ../speeddb and ../trainfit relative to their folder); the whole test file runs against it and must go RED (rc 1 AND a summary naming failures). The unmutated copy must be green.
Records the pytest summary line AND the stderr tail of every run (never an empty summary logged as a result). Results: dose/MUTANTS_RESULT_DOSE.txt. Own scratch deleted at the end by literal path, logged."""
import os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
TMP = "C:/Users/Admin/t9kit_tmp/dose_mut"          # pytest basetemps only; the mutant copies are siblings of dose/ (next_recov/_dm_<name>) so ../speeddb and ../trainfit resolve
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
MUT = {
    "D1_c5_share_bar_removed": ("dose_read.py", '                if r_ / n_ < SHARE_MIN:', '                if False:'),
    "D2_c5_share_bar_lowered": ("dose_read.py", 'SHARE_MIN = 0.30 ', 'SHARE_MIN = 0.05 '),
    "D3_c5_tick_pin_removed": ("dose_read.py", '                if not (isinstance(rep.get(t), (int, float)) and rep[t] > 0):', '                if False:'),
    "D4_lowers_bar_loosened": ("dose_read.py", '    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):', '    if hi < BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):'),
    "D5_lowers_both_seeds_unchecked": ("dose_read.py", '    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):', '    if hi < -BAR and D["D"] < -F:'),
    "D6_fresh_guard_worse_not_listed": ("dose_read.py", '        if c.get("verdict") == "WORSE":\n            worse.append(row)', '        if False:\n            worse.append(row)'),
    "D7_fresh_guard_strategic_cells_ignored": ("dose_read.py", '            if c.get("verdict") == "WORSE":\n                worse.append({"cell": f"STRATEGIC', '            if False:\n                worse.append({"cell": f"STRATEGIC'),
    "D8_fresh_guard_missing_engine_passes": ("dose_read.py", 'return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no', 'return {"status": "NONE-SEPARATED-WORSE", "why": "BESIDE_FAMILIES.json has no'),
    "D9_secondary_bar_uses_wrong_e6": ("dose_trainfit_read.py", 'E6_CARD = 12.48 ', 'E6_CARD = 20.0 '),
    "D10_secondary_copy_diff_blind": ("dose_trainfit_read.py", '        if exp != new:', '        if False:'),
    "D11_driver_skips_secondary": ("run_dose.py", '"--arms", "T6,T9"', '"--arms", "T6,T8"'),
}


def run(d):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={TMP}/bt_{os.path.basename(d)}", d + "/test_dose.py"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=d)
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    err = " | ".join([ln.strip()[:160] for ln in r.stderr.splitlines() if ln.strip()][-3:])
    return r.returncode, out[-1] if out else "", err


def make(name, edit=None):
    d = f"{NR}/_dm_{name}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(HERE):
        if f.endswith(".py") and f != "run_dose_mutants.py":
            shutil.copy(f"{HERE}/{f}", f"{d}/{f}")
    if edit:
        fn, old, new = edit
        s = open(f"{d}/{fn}", encoding="utf-8").read()
        assert s.count(old) == 1, f"{name}: pattern found {s.count(old)} times"
        open(f"{d}/{fn}", "w", encoding="utf-8").write(s.replace(old, new))
    return d


def main():
    os.makedirs(TMP, exist_ok=True)
    lines = []
    rc, summ, err = run(make("green"))
    gok = rc == 0 and "passed" in summ and "failed" not in summ
    lines.append(f"GREEN (unmutated copy): rc {rc}  summary: {summ!r}  stderr tail: {err!r}")
    ok, n_red = gok, 0
    for name, edit in MUT.items():
        rc, summ, err = run(make(name, edit))
        red = rc == 1 and "failed" in summ
        n_red += red
        ok = ok and red
        lines.append(f"{name}: rc {rc} -> {'RED (as required)' if red else 'NOT CAUGHT'}  summary: {summ!r}  stderr tail: {err!r}")
    lines.append(f"ZZ DOSE MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {n_red} of {len(MUT)} RED")
    open(HERE + "/MUTANTS_RESULT_DOSE.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for p in [f"{NR}/_dm_{n}" for n in ["green"] + list(MUT)] + [TMP]:        # literal paths of this run's own scratch
        if os.path.isdir(p):
            assert os.path.basename(p).startswith("_dm_") or p == TMP, p
            sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
            shutil.rmtree(p, ignore_errors=True)
            with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_dose_mutants own mutant copy / pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
