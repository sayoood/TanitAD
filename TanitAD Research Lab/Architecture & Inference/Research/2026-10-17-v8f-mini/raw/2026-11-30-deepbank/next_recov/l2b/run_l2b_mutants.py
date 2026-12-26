"""run_l2b_mutants.py -- mutation run of test_l2b_read.py: each mutant is a copy of the l2b/*.py files with ONE pin deleted (exact string replacement, asserted to apply once), placed in a sibling scratch folder
next_recov/_lm_<name>/ (the tests resolve ../statepart, ../read7, ../dose relative to their folder); the whole test file runs against it and must go RED (rc 1 AND a summary naming failures).  The unmutated copy must be green.
The copies read the real banked data but write nothing outside their own folder; the copy's READ_TREE_L2B.json is copied too.  Records the pytest summary line AND the stderr tail of every run.  Results:
l2b/MUTANTS_RESULT_L2B.txt.  Own scratch deleted at the end by literal path, logged to DELETIONS.log.  Memory: waits for free commit >= 6 GiB before each pytest run."""
import ctypes
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
TMP = HERE + "/pt_tmp/mut"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
MUT = {
    "M1_lowers_upper_bar_loosened": ("l2b_read.py", '    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):', '    if hi < BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):'),
    "M2_lowers_both_seeds_unchecked": ("l2b_read.py", '    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):', '    if hi < -BAR and D["D"] < -F:'),
    "M3_lowers_floor_dropped": ("l2b_read.py", '    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):', '    if hi < -BAR and all(x < 0 for x in D["per_seed_D"]):'),
    "M4_S_formula_sign": ("l2b_read.py", 'float(1.0 - dX.mean() / dB.mean())', 'float(1.0 + dX.mean() / dB.mean())'),
    "M5_S_interval_not_paired": ("l2b_read.py", '    s = 1.0 - mX[ok] / mB[ok]', '    s = 1.0 - mX[ok] / np.random.default_rng(1).permutation(mB[ok])'),
    "M6_camera_threshold_lowered": ("l2b_read.py", '    elif s_cam["ci95"][0] > 0.5:', '    elif s_cam["ci95"][0] > 0.0:'),
    "M7_band_clause_dropped": ("l2b_read.py", '    elif s_off["ci95"][0] > 0.5:', '    elif False:'),
    "M8_wording_trained_with_dropped": ("l2b_read.py", 'the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27); ', ''),
    "M9_c1_tolerance_loosened": ("l2b_read.py", "C1_TOL = 1e-3 ", "C1_TOL = 1.0 "),
    "M10_c1_count_unchecked": ("l2b_read.py", 'res["pass"] = bool(all_eq and len(kc) == n_expected and', 'res["pass"] = bool(all_eq and'),
    "M11_c2_identity_bar_loosened": ("l2b_read.py", 'if not p["identity_max_abs"] == 0.0:', 'if not p["identity_max_abs"] <= 1e-6:'),
    "M12_c2_trusts_record_pass": ("l2b_read.py", 'return {"pass": not bad, "problems": bad, "numbers"', 'return {"pass": (not bad) or p.get("pass") is True, "problems": bad, "numbers"'),
    "M13_c2_control_prior_unchecked": ("l2b_read.py", 'if not p["control_prior_grad"] == 0.0:', 'if False:'),
    "M14_c3_state_check_dropped": ("l2b_read.py", '    if no_state:', '    if False:'),
    "M15_c3_zero_weight_unchecked": ("l2b_read.py", 'if w is None or not wsum > 0.0:', 'if w is None:'),
    "M16_c4_keys_not_compared": ("l2b_read.py", 'r = {"n_arm": len(a), "n_T6": len(c), "equal": a == c,', 'r = {"n_arm": len(a), "n_T6": len(c), "equal": True,'),
    "M17_fresh_guard_worse_not_listed": ("l2b_read.py", '        if c.get("verdict") == "WORSE":\n            worse.append(row)', '        if False:\n            worse.append(row)'),
    "M18_fresh_guard_missing_engine_passes": ("l2b_read.py", 'return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no', 'return {"status": "NONE-SEPARATED-WORSE", "why": "BESIDE_FAMILIES.json has no'),
    "M19_argv_diff_blind_to_extra_flags": ("l2b_roll.py", '    elif len(ours) != n_ref:', '    elif False:'),
    "M20_argv_mode_flag_unchecked": ("l2b_roll.py", '            if t != mode_flag[1] or o != mode_flag[2]:', '            if False:'),
    "M21_argv_other_flags_allowed": ("l2b_roll.py", '        ok = flag in ok_flags', '        ok = True'),
    "M22_driver_skips_arm_wait": ("run_l2b_read.py", '        if not miss:\n            break', '        if True:\n            break'),
    "M23_prereg_pin_unchecked": ("l2b_read.py", '        r["pass"] = r["found"] == r["expected"]', '        r["pass"] = True'),
    "M24_am3_c1_gates_again": ("l2b_read.py", 'NOT_GATING = ("C1",)', 'NOT_GATING = ()'),
    "M25_am3_c1full_not_required": ("l2b_read.py", 'return bool("C1_full" in ctl and all(', 'return bool(all('),
}


def free_gib():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def run(d):
    t = time.time()
    while free_gib() < 6.5 and time.time() - t < 7200:
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", TMP=HERE + "/pt_tmp", TEMP=HERE + "/pt_tmp")
    r = subprocess.run([PY, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={TMP}/bt_{os.path.basename(d)}", d + "/test_l2b_read.py"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=d, stdin=subprocess.DEVNULL)
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    err = " | ".join([ln.strip()[:160] for ln in r.stderr.splitlines() if ln.strip()][-3:])
    return r.returncode, out[-1] if out else "", err


def make(name, edit=None):
    d = f"{NR}/_lm_{name}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(HERE):
        if (f.endswith(".py") and f != "run_l2b_mutants.py") or f == "READ_TREE_L2B.json":
            shutil.copy(f"{HERE}/{f}", f"{d}/{f}")
    if edit:
        fn, old, new = edit
        s = open(f"{d}/{fn}", encoding="utf-8").read()
        assert s.count(old) == 1, f"{name}: pattern found {s.count(old)} times"
        open(f"{d}/{fn}", "w", encoding="utf-8").write(s.replace(old, new))
    return d


def main():
    only = sys.argv[1:]
    os.makedirs(TMP, exist_ok=True)
    lines = []
    rc, summ, err = run(make("green"))
    gok = rc == 0 and "passed" in summ and "failed" not in summ
    lines.append(f"GREEN (unmutated copy): rc {rc}  summary: {summ!r}  stderr tail: {err!r}")
    ok, n_red = gok, 0
    names = [n for n in MUT if not only or n in only]
    for name in names:
        rc, summ, err = run(make(name, MUT[name]))
        red = rc == 1 and "failed" in summ
        n_red += red
        ok = ok and red
        lines.append(f"{name}: rc {rc} -> {'RED (as required)' if red else 'NOT CAUGHT'}  summary: {summ!r}  stderr tail: {err!r}")
        shutil.rmtree(f"{NR}/_lm_{name}", ignore_errors=True)
    lines.append(f"ZZ L2B MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {n_red} of {len(names)} RED")
    open(HERE + "/MUTANTS_RESULT_L2B.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for p in [f"{NR}/_lm_{n}" for n in ["green"] + list(MUT)] + [TMP]:
        if os.path.isdir(p):
            assert os.path.basename(p).startswith("_lm_") or p == TMP, p
            sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
            shutil.rmtree(p, ignore_errors=True)
            with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_l2b_mutants own mutant copy / pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
