"""run_bs4_read_mutants.py -- mutation run of test_bs4_read.py: each mutant is a copy of the bs4r/*.py files with ONE pin deleted (exact string replacement, asserted to apply once), placed in bs4r/tmp/mut/_lm_<name>/ with BS4_NR set to next_recov
(so the tests still resolve ../statepart, ../read7, ../dose, ../l2b); the whole test file runs against it and must go RED (rc 1 AND a summary naming failures).  The unmutated copy must be green.
The copies read the real banked data and write nothing outside their own folder.  Records the pytest summary line AND the stderr tail of every run.  Results: bs4r/MUTANTS_RESULT_BS4.txt.  Own scratch deleted at the end by literal path, logged to DELETIONS.log.
Memory: waits for free commit >= 6.5 GiB before each pytest run.  usage: python -I run_bs4_read_mutants.py [NAME ...]"""
import ctypes
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
MUTROOT = HERE + "/tmp/mut"
BT = "C:/Users/Admin/deepbank/bs4r_bt"                  # pytest basetemps and TMP: C: (F: is nearly full)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DELLOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
R, RL, RUN, EN, HF = "bs4_read.py", "bs4_roll.py", "run_bs4_read.py", "bs4_engine.py", "headfit.py"
LOW = 'if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):'
MUT = {
    "M01_lowers_upper_bar_loosened": (R, "    " + LOW, '    if hi < BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):'),
    "M02_lowers_both_seeds_unchecked": (R, "    " + LOW, '    if hi < -BAR and D["D"] < -F:'),
    "M03_lowers_floor_dropped": (R, "    " + LOW, '    if hi < -BAR and all(x < 0 for x in D["per_seed_D"]):'),
    "M04_S_formula_sign": (R, "float(1.0 - dX.mean() / dB.mean())", "float(1.0 + dX.mean() / dB.mean())"),
    "M05_S_interval_not_paired": (R, "    s = 1.0 - mX[ok] / mB[ok]", "    s = 1.0 - mX[ok] / np.random.default_rng(1).permutation(mB[ok])"),
    "M06_camera_threshold_lowered": (R, '    elif s_cam["ci95"][0] > 0.5:', '    elif s_cam["ci95"][0] > 0.0:'),
    "M07_band_clause_dropped": (R, '    elif s_off["ci95"][0] > 0.5:', "    elif False:"),
    "M08_wording_trained_with_dropped": (R, "the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27); ", ""),
    "M09_c1_tolerance_loosened": (R, "C1_TOL = 5e-5 ", "C1_TOL = 5.0 "),
    "M10_c1_reference_numbers_unchecked": (R, "    pre_ok = bool(len(ref_ps) == len(prereg_ps) == 2 and", "    pre_ok = True or bool(len(ref_ps) == len(prereg_ps) == 2 and"),
    "M11_c2_identity_bar_loosened": (R, 'if not p["identity_max_abs"] == 0.0:', 'if not p["identity_max_abs"] <= 1e-6:'),
    "M12_c2_trusts_record_pass": (R, 'return {"pass": not bad, "problems": bad, "numbers"', 'return {"pass": (not bad) or p.get("pass") is True, "problems": bad, "numbers"'),
    "M13_c2_control_prior_unchecked": (R, 'if not p["control_prior_grad"] == 0.0:', "if False:"),
    "M14_c3_state_check_dropped": (R, "    if no_state:", "    if False:"),
    "M15_c3_zero_weight_unchecked": (R, "if w is None or not wsum > 0.0:", "if w is None:"),
    "M16_c4_keys_not_compared": (R, '"equal": a == c and a == r0,', '"equal": True,'),
    "M17_c4_T6_not_compared": (R, '"equal": a == c and a == r0,', '"equal": a == c,'),
    "M18_fresh_guard_worse_not_listed": (R, '        if c.get("verdict") == "WORSE":\n            worse.append(row)', '        if False:\n            worse.append(row)'),
    "M19_fresh_guard_missing_engine_passes": (R, 'return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no', 'return {"status": "NONE-SEPARATED-WORSE", "why": "BESIDE_FAMILIES.json has no'),
    "M20_argv_diff_blind_to_extra_flags": (RL, "    elif len(ours) != n_ref:", "    elif False:"),
    "M21_argv_mode_flag_unchecked": (RL, "            if t != mode_flag[1] or o != mode_flag[2]:", "            if False:"),
    "M22_argv_other_flags_allowed": (RL, "        ok = flag in ok_flags", "        ok = True"),
    "M23_driver_skips_arm_wait": (RUN, "        if not miss:\n            break", "        if True:\n            break"),
    "M24_driver_ignores_missing_chain_rc": (RUN, '([a.chain_rc] if cs == "missing" else [])', "[]"),
    "M25_prereg_pin_unchecked": (R, 'r["pass"] = bool(r["found"] == r["expected"] and filed == r["expected"])', 'r["pass"] = True'),
    "M26_prereg_sha_constant_changed": (R, "da9f8c0d5c5e46ad", "da9f8c0d5c5e46ae"),
    "M27_control_side_swapped_to_T6": (R, 'ARM_KIND, CTL_KIND = "BS4", "T9r"', 'ARM_KIND, CTL_KIND = "BS4", "T6"'),
    "M28_excess_sign_flipped": (R, "        d = x[fam][ix] - y[fam][jy]", "        d = y[fam][jy] - x[fam][ix]"),
    "M29_blind_read_runs_under_any_name": (R, '    if name == "S-LOWERS":\n        dB, gB', "    if True:\n        dB, gB"),
    "M30_head_speaks_threshold_moved": (R, "SPEAKS, SILENT = 0.25, 0.05", "SPEAKS, SILENT = 0.20, 0.05"),
    "M31_head_silent_threshold_moved": (R, "SPEAKS, SILENT = 0.25, 0.05", "SPEAKS, SILENT = 0.25, 0.06"),
    "M32_raises_bar_moved": (R, '    if lo > BAR:\n        return "S-RAISES"', '    if lo > 0:\n        return "S-RAISES"'),
    "M33_no_effect_bar_moved": (R, "    if lo > -BAR and hi < BAR:", "    if lo > -2 * BAR and hi < 2 * BAR:"),
    "M34_driver_blind_rollouts_unconditional": (RUN, '    if nm == "S-LOWERS":', "    if True:"),
    "M35_driver_f_floor_ignored": (RUN, "if g < F_FLOOR_GIB else None", "if False else None"),
    "M36_dose_argv_record_unchecked": (RL, 'assert a[df["pos"]] == df["t6"], f"dose diff', 'assert True, f"dose diff'),
    "M37_T9r_checkpoint_allowed_to_differ": (RL, 'OK_T9R_VS_DOSE = ("--tag", "--tree") + PATH_FLAGS', 'OK_T9R_VS_DOSE = ("--ckpt", "--tag", "--tree") + PATH_FLAGS'),
    "M38_ratio_inverted": (R, 'return float(dvhat_abs_p50) / med if med > 0 else float("nan")', 'return float(dvhat_abs_p50) * med if med > 0 else float("nan")'),
    "M39_dvhat_run_status_unchecked": (R, 'bad = [] if (d.get("rc") == 0 and d.get("n_calls", 0) > 0 and d.get("max_windows_clips") == max_windows) else [f"dvhat', 'bad = [] if True else [f"dvhat'),
    "M40_driver_p0_unchecked": (RUN, "    return bool(h == want and filed == want and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed", "    return True, h, filed"),
    "M41_c1_needs_only_one_seed": (R, "all(abs(x) < tol for x in diffs)", "any(abs(x) < tol for x in diffs)"),
    "M42_c5_not_gating": (R, 'REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")', 'REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4")'),
    "M43_c1_not_gating": (R, 'REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")', 'REQUIRED_CONTROLS = ("P0", "C2", "C3", "C4", "C5")'),
    "M44_head_speaks_needs_one_seed": (R, "    if all(x >= SPEAKS for x in r):", "    if any(x >= SPEAKS for x in r):"),
    "M45_argv_tree_unchecked": (RL, '    if "--tree" not in body or body[body.index("--tree") + 1] != READ_TREE:', "    if False:"),
    "M46_driver_relaunch_overwrites_history": (RUN, "    if os.path.isfile(REC):\n        try:\n            rec = json.load", "    if False:\n        try:\n            rec = json.load"),
    "M47_driver_continues_after_failed_c1": (RUN, '        if c1.get("pass") is not True:\n            return finish("STOP_C1_FAILED', '        if False:\n            return finish("STOP_C1_FAILED'),
    "M48_dvhat_windows_changed": (RUN, '"--max-windows", "20"', '"--max-windows", "40"'),
    "M49_control_side_swapped_to_BHD": (R, 'ARM_KIND, CTL_KIND = "BS4", "T9r"', 'ARM_KIND, CTL_KIND = "BS4", "BHD"'),
    "M50_c1_manifest_check_bypassed": (R, '    return {"pass": bool(rc == 0), "rc": rc,', '    return {"pass": True, "rc": rc,'),
    "M51_c1_manifest_ignored_in_verdict": (R, '"pass": bool(man_ok and reproduced and pre_ok and ref_pass)', '"pass": bool(reproduced and pre_ok and ref_pass)'),
    "M52_c1_default_manifest_stubbed": (R, "man if man is not None else manifest_check()", 'man if man is not None else {"pass": True}'),
    "M53_c1_pooled_D_unchecked": (R, " and abs(d_pool) < tol)", ")"),
    "M54_c2_asup_not_required": (R, '            r["pass"] = bool(r["pass"] and not ap)', '            r["pass"] = bool(r["pass"])'),
    "M55_c2_asup_zero_control_loosened": (R, "        if not (_num(v) and v == 0.0):", "        if not (_num(v) and v <= 1e-3):"),
    "M56_c2_asup_not_bound_to_selfcheck": (R, '    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:', "    if False:"),
    "M57_c2_asup_label_tolerance_loosened": (R, '"bs-asup-v1", 1e-5', '"bs-asup-v1", 1.0'),
    "M58_c3_along_sup_checks_removed": (R, '    r["pass"] = bool(r.get("pass") and not lp and not lv)', '    r["pass"] = bool(r.get("pass"))'),
    "M59_c3_log_rows_unchecked": (R, "    if n_rows == 0:\n        bad.append(\"train_log: `along_sup_n`", "    if False:\n        bad.append(\"train_log: `along_sup_n`"),
    "M60_c3_lever_unchecked": (R, "    return [] if got == want else", "    return [] if True else"),
    "M61_c3_nonfinite_term_allowed": (R, "            if not (_num(v) and v >= 0.0):", "            if False:"),
    "M62_driver_may_roll_T9r": (RL, '    if arm.startswith("T9r"):\n        raise SystemExit("REFUSED: T9r', '    if False:\n        raise SystemExit("REFUSED: T9r'),
    "M64_p0_am1_sha_constant_changed": (R, "22fa0c27409e37c2", "22fa0c27409e37c3"),
    "M65_p0_am1_uses_the_main_sha_file": (R, "PREREG_AM1_FILE: PREREG_AM1_SHA_FILE}", "PREREG_AM1_FILE: PREREG_SHA_FILE}"),
    "M66_driver_p0_am1_ignored": (RUN, " and h2 == am1_want and filed2 == am1_want and h3 == base_want", " and h3 == base_want"),
    # ---- new in PREREG_L2_BS4
    "M67_driver_p0_base_ignored": (RUN, " and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed", " and h2 == am1_want and filed2 == am1_want), h, filed"),
    "M68_p0_bs4_sha_constant_changed": (R, "56b77cac325b22361", "56b77cac325b22362"),
    "M69_p0_base_uses_the_main_sha_file": (R, "PREREG_BASE_FILE: PREREG_BASE_SHA_FILE,", "PREREG_BASE_FILE: PREREG_SHA_FILE,"),
    "M70_arm_weight_is_the_old_one": (R, 'BS4_W, BS4_K = 4.0, "swap"', 'BS4_W, BS4_K = 1.0, "swap"'),
    "M71_c3_lever_accepts_any_weight": (R, '    want = {"w_along_sup": float(w), "along_sup_windows": k}', '    want = {"w_along_sup": (got or {}).get("w_along_sup", float(w)), "along_sup_windows": k}'),
    "M72_bs_along_excess_not_gated": (R, '"ex_a")) if bs_ok else no_bs\n    bs["BS4_minus_BS_cross_track"]', '"ex_a"))\n    bs["BS4_minus_BS_cross_track"]'),
    "M73_bs_families_not_gated": (R, 'families_view(bs["four_families_BS4_minus_T9r"], "BS4_minus_BS")) if bs_ok else no_bs', 'families_view(bs["four_families_BS4_minus_T9r"], "BS4_minus_BS"))'),
    "M74_block_check_accepts_different": (R, 'rec = {"equal": bool(rc == 0 and str(out).strip().startswith("EQUAL"))', 'rec = {"equal": bool(rc == 0)'),
    "M75_block_equal_takes_any_truthy": (R, '.get("equal") is True\n    except (OSError, ValueError, AttributeError):', '.get("equal")\n    except (OSError, ValueError, AttributeError):'),
    "M76_families_view_unfiltered": (R, "if str(k).endswith(suffix)} if isinstance(d, dict) else None", "if True} if isinstance(d, dict) else None"),
    "M77_fresh_guard_ignores_its_pair": (R, "    pair = pair or FRESH_PAIR\n", "    pair = FRESH_PAIR\n"),
    "M78_headfit_same_rows_not_compared": (R, '"same_rows": bool(a["rows_sha256"] == b["rows_sha256"])', '"same_rows": True'),
    "M79_headfit_slope_regressed_the_wrong_way": (HF, '"g_fit": float(np.sum(h * y) / yy) if yy > 0', '"g_fit": float(np.sum(h * y) / float(np.sum(h * h))) if yy > 0'),
    "M80_headfit_skill_denominator_wrong": (HF, "den = float(np.mean(smooth_l1(0.0 * h - y)))", "den = float(np.mean(np.abs(y)))"),
    "M81_headfit_controls_always_pass": (HF, '"pass": bool(z["skill"] == 0.0 and z["g_fit"] == 0.0 and t["skill"] == 1.0 and t["g_fit"] == 1.0)}', '"pass": True}'),
    "M82_headfit_rows_hash_ignores_labels": (HF, "        h.update(np.ascontiguousarray(np.asarray(y, np.float32)).tobytes())", "        pass"),
    "M83_headfit_compare_ignores_n": (HF, 'same = bool(ra["rows_sha256"] == rb["rows_sha256"] and ra["n"] == rb["n"])', 'same = bool(ra["rows_sha256"] == rb["rows_sha256"])'),
    "M84_headfit_smooth_l1_beta_changed": (HF, "return np.where(a < 1.0, 0.5 * a * a, a - 0.5)", "return np.where(a < 2.0, 0.5 * a * a, a - 0.5)"),
    "M85_driver_reads_the_whole_old_log": (RUN, "            t = log_since(lf, off)", "            t = log_since(lf, 0)"),
    "M86_driver_blind_reads_the_whole_old_log": (RUN, 't = log_since(HERE + f"/blind_{nm}_s{k}.log", off)', 't = log_since(HERE + f"/blind_{nm}_s{k}.log", 0)'),
    "M87_log_since_ignores_the_offset": (RUN, "            f.seek(off)\n", "            f.seek(0)\n"),
    "M88_engine_bs_pair_gate_truthy": (EN, '.get("equal") is True\n    except (OSError, ValueError, AttributeError):', '.get("equal")\n    except (OSError, ValueError, AttributeError):'),
    "M89_engine_bs_pair_always_on": (EN, 'BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)', 'BS_ON = True'),
    "M90_aged_headfit_claimed_computed": (R, '"aged_windows": {"status": "not computed",', '"aged_windows": {"status": "computed",'),
    "M91_driver_headfit_step_dropped": (RUN, '[PY, "-I", HERE + "/headfit.py", arm]', '[PY, "-I", HERE + "/bs4_roll.py", "--diff"]'),
    "M92_driver_block_check_step_dropped": (RUN, '[PY, "-I", HERE + "/bs4_read.py", "--bs-check-only"]', '[PY, "-I", HERE + "/bs4_roll.py", "--diff"]'),
    "M63_c5_control_read_from_wrong_root": (RL, "{t9r_root or T9R_T1}/{run_key('T9r', age, k)}/argv.txt", "{t1_root}/{run_key('T9r', age, k)}/argv.txt"),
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", TMP=BT + "/tmp", TEMP=BT + "/tmp", BS4_NR=NR)
    r = subprocess.run([PY, "-I", "-m", "pytest", "-q", "-x", "-rf", "-p", "no:cacheprovider", f"--basetemp=C:/Users/Admin/deepbank/bs4r_bt/mut_{os.path.basename(d)}", d + "/test_bs4_read.py"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=d, stdin=subprocess.DEVNULL)
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    err = " | ".join([ln.strip()[:160] for ln in r.stderr.splitlines() if ln.strip()][-3:])
    fails = [ln.strip()[:110] for ln in out if ln.startswith('FAILED')]
    mem = any('not run (wait, rerun)' in ln for ln in r.stdout.splitlines())          # a memory-wait failure is not the mutant's: inconclusive
    summ = (out[-1] if out else "") + (' | ' + '; '.join(fails) if fails else '') + (' | MEMFAIL' if mem else '')
    return r.returncode, summ, err


def make(name, edit=None):
    d = f"{MUTROOT}/_lm_{name}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(HERE):
        if f.endswith(".py") and f != "run_bs4_read_mutants.py":
            shutil.copy(f"{HERE}/{f}", f"{d}/{f}")
    if os.path.isdir(HERE + "/diag") and not os.path.isdir(d + "/diag"):
        shutil.copytree(HERE + "/diag", d + "/diag")
    if edit:
        fn, old, new = edit
        s = open(f"{d}/{fn}", encoding="utf-8").read()
        assert s.count(old) == 1, f"{name}: pattern found {s.count(old)} times"
        open(f"{d}/{fn}", "w", encoding="utf-8").write(s.replace(old, new))
    return d


def main():
    only = sys.argv[1:]
    os.makedirs(MUTROOT, exist_ok=True)
    os.makedirs(BT + "/tmp", exist_ok=True)
    out_f = HERE + "/MUTANTS_RESULT_BS4.txt" if not only else HERE + "/MUTANTS_RESULT_BS4_partial.txt"
    lines = []
    rc, summ, err = run(make("green"))
    gok = rc == 0 and "passed" in summ and "failed" not in summ
    lines.append(f"GREEN (unmutated copy): rc {rc}  summary: {summ!r}  stderr tail: {err!r}")
    print(lines[-1], flush=True)
    ok, n_red = gok, 0
    names = [n for n in MUT if not only or n in only]
    for name in names:
        rc, summ, err = run(make(name, MUT[name]))
        red = rc == 1 and "failed" in summ and "MEMFAIL" not in summ
        n_red += red
        ok = ok and red
        lines.append(f"{name}: rc {rc} -> {'RED (as required)' if red else 'NOT CAUGHT'}  summary: {summ!r}  stderr tail: {err!r}")
        print(lines[-1], flush=True)
        shutil.rmtree(f"{MUTROOT}/_lm_{name}", ignore_errors=True)
        shutil.rmtree(f"{BT}/mut__lm_{name}", ignore_errors=True)
        open(out_f, "w").write("\n".join(lines) + "\n")
    lines.append(f"ZZ BS4-READ MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {n_red} of {len(names)} RED")
    open(out_f, "w").write("\n".join(lines) + "\n")
    print(lines[-1])
    if os.path.isdir(MUTROOT):
        assert MUTROOT == HERE + "/tmp/mut"
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(MUTROOT) for f in fn)
        shutil.rmtree(MUTROOT, ignore_errors=True)
        with open(DELLOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {MUTROOT} {sz} B (run_bs4_read_mutants own mutant copies / pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
