"""run_bsm_read_mutants.py -- mutation run of test_bsm_read.py: each mutant is a copy of the bsmr/*.py files with ONE pin deleted (exact string replacement, asserted to apply once), placed in bsmr/tmp/mut/_lm_<name>/ with BSM_NR set to next_recov
(so the tests still resolve ../statepart, ../read7, ../dose, ../l2b); the whole test file runs against it and must go RED (rc 1 AND a summary naming failures).  The unmutated copy must be green.
The copies read the real banked data and write nothing outside their own folder.  Records the pytest summary line AND the stderr tail of every run.  Results: bsmr/MUTANTS_RESULT_BSM.txt.  Own scratch deleted at the end by literal path, logged to DELETIONS.log.
Memory: waits for free commit >= 6.5 GiB before each pytest run.  usage: python -I run_bsm_read_mutants.py [NAME ...]"""
import ctypes
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
MUTROOT = HERE + "/tmp/mut"
BT = "C:/Users/Admin/deepbank/bsmr_bt"                  # pytest basetemps and TMP: C: (F: is nearly full)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
DELLOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
R, RL, RUN, EN, HF = "bsm_read.py", "bsm_roll.py", "run_bsm_read.py", "bsm_engine.py", "headfit.py"
CCW = "bsm_codecarry.py"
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
    "M27_control_side_swapped_to_T6": (R, 'ARM_KIND, CTL_KIND = "BSM", "T9r"', 'ARM_KIND, CTL_KIND = "BSM", "T6"'),
    "M28_excess_sign_flipped": (R, "        d = x[fam][ix] - y[fam][jy]", "        d = y[fam][jy] - x[fam][ix]"),
    "M29_blind_read_runs_under_any_name": (R, '    if name == "M-CLEARS":\n        dB, gB', "    if True:\n        dB, gB"),
    "M30_head_speaks_threshold_moved": (R, "SPEAKS, SILENT = 0.25, 0.05", "SPEAKS, SILENT = 0.20, 0.05"),
    "M31_head_silent_threshold_moved": (R, "SPEAKS, SILENT = 0.25, 0.05", "SPEAKS, SILENT = 0.25, 0.06"),
    "M32_raises_bar_moved": (R, '    if lo > BAR:\n        return "M-RAISES"', '    if lo > 0:\n        return "M-RAISES"'),
    "M33_no_effect_bar_moved": (R, "    if lo > -BAR and hi < BAR:", "    if lo > -2 * BAR and hi < 2 * BAR:"),
    "M34_driver_blind_rollouts_unconditional": (RUN, '    if nm == "M-CLEARS":', "    if True:"),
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
    "M49_control_side_swapped_to_BHD": (R, 'ARM_KIND, CTL_KIND = "BSM", "T9r"', 'ARM_KIND, CTL_KIND = "BSM", "BHD"'),
    "M50_c1_manifest_check_bypassed": (R, '    return {"pass": bool(rc == 0), "rc": rc,', '    return {"pass": True, "rc": rc,'),
    "M51_c1_manifest_ignored_in_verdict": (R, '"pass": bool(man_ok and bs_ok and reproduced and pre_ok and ref_pass)', '"pass": bool(bs_ok and reproduced and pre_ok and ref_pass)'),
    "M52_c1_default_manifest_stubbed": (R, "man if man is not None else manifest_check()", 'man if man is not None else {"pass": True}'),
    "M53_c1_pooled_D_unchecked": (R, " and abs(d_pool) < tol)", ")"),
    "M54_c2_asup_not_required": (R, '            r["pass"] = bool(r["pass"] and not ap and not cp)', '            r["pass"] = bool(r["pass"] and not cp)'),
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
    # ---- new in PREREG_L2_BSM
    "M67_driver_p0_base_ignored": (RUN, " and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed", " and h2 == am1_want and filed2 == am1_want), h, filed"),
    "M68_p0_bsm_sha_constant_changed": (R, "8d24c57c06650a572", "8d24c57c06650a573"),
    "M69_p0_base_uses_the_main_sha_file": (R, "PREREG_BASE_FILE: PREREG_BASE_SHA_FILE,", "PREREG_BASE_FILE: PREREG_SHA_FILE,"),
    "M70_arm_weight_is_the_old_one": (R, 'BSM_W, BSM_K, BSM_CODE = 1.0, "swap", "own"', 'BSM_W, BSM_K, BSM_CODE = 4.0, "swap", "own"'),
    "M71_c3_lever_accepts_any_weight": (R, '    want = {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": code}', '    want = {"w_along_sup": (got or {}).get("w_along_sup", float(w)), "along_sup_windows": k, "along_sup_code": code}'),
    "M72_bs_along_excess_not_gated": (R, '"ex_a")) if bs_ok else no_bs\n    bs["BSM_minus_BS_cross_track"]', '"ex_a"))\n    bs["BSM_minus_BS_cross_track"]'),
    "M73_bs_families_not_gated": (R, 'families_view(bs["four_families_BSM_minus_T9r"], "BSM_minus_BS")) if bs_ok else no_bs', 'families_view(bs["four_families_BSM_minus_T9r"], "BSM_minus_BS"))'),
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
    "M91_driver_headfit_step_dropped": (RUN, '[PY, "-I", HERE + "/headfit.py", arm]', '[PY, "-I", HERE + "/bsm_roll.py", "--diff"]'),
    "M92_driver_block_check_step_dropped": (RUN, '[PY, "-I", HERE + "/bsm_read.py", "--bs-check-only"]', '[PY, "-I", HERE + "/bsm_roll.py", "--diff"]'),
    # ---- NEW in PREREG_L2_BSM: the fresh clause, the three name tables, the controls and counters, g_head, the BS4 / RW kinds, the head fit split, the driver
    "M101_fresh_bound_inclusive": (R, '    return bool(DF["ci95"][1] < F)', '    return bool(DF["ci95"][1] <= F)'),
    "M102_clears_ignores_the_fresh_clause": (R, '        return "M-CLEARS" if fresh_non_inferior(DF, F) else "M-TRADES"', '        return "M-CLEARS"'),
    "M103_missing_fresh_clause_not_refused": (R, '        if not (isinstance(DF, dict) and "ci95" in DF):\n', '        if False:\n'),
    "M104_blocked_not_first": (R, '    if not ok:\n        return "BLOCKED"\n    lo, hi = D["ci95"]\n', '    if False:\n        return "BLOCKED"\n    lo, hi = D["ci95"]\n'),
    "M105_mask_helps_floor_exclusive": (R, 'if DMA["D"] <= -F and hi < 0', 'if DMA["D"] < -F and hi < 0'),
    "M106_mask_helps_ignores_fresh_part": (R, '        return "MASK-HELPS" if DMAF["ci95"][1] < F else "MASK-TRADES"', '        return "MASK-HELPS"'),
    "M107_mask_none_not_the_whole_interval": (R, '    if lo > -F and hi < F:\n        return "MASK-NONE"', '    if lo > -F or hi < F:\n        return "MASK-NONE"'),
    "M108_mask_hurts_one_seed_enough": (R, 'all(x > 0 for x in DMA["per_seed_D"])', 'any(x > 0 for x in DMA["per_seed_D"])'),
    "M109_head_reads_one_seed_enough": (R, '    if all(x >= HEAD_READS for x in g):', '    if any(x >= HEAD_READS for x in g):'),
    "M110_g_head_controls_ignored": (R, '        bad_c = [k for k in ("C0", "C1", "C2") if cc.get(k) is not True]\n', '        bad_c = []\n'),
    "M111_c1_bs_block_ignored": (R, '"pass": bool(man_ok and bs_ok and reproduced', '"pass": bool(man_ok and reproduced'),
    "M112_c2_code_probe_not_required": (R, 'r["pass"] = bool(r["pass"] and not ap and not cp)', 'r["pass"] = bool(r["pass"] and not ap)'),
    "M113_absent_code_probe_passes": (R, '    if p is None:\n        return [f"no along_sup_code probe', '    if False:\n        return [f"no along_sup_code probe'),
    "M114_tf_lines_needed_zero": (R, 'N_LOG_LINES, MIN_TF_LINES = 60, 50', 'N_LOG_LINES, MIN_TF_LINES = 60, 0'),
    "M115_tf_zero_counts_as_positive": (R, 'if _num(r.get("along_sup_tf")) and r["along_sup_tf"] > 0:', 'if _num(r.get("along_sup_tf")) and r["along_sup_tf"] >= 0:'),
    "M116_tf_rule_dropped": (R, '    if n_tf < MIN_TF_LINES:', '    if False:'),
    "M117_code_lever_always_matches": (R, '    got = ((s or {}).get("levers") or {}).get("along_sup")\n', '    got = dict(((s or {}).get("levers") or {}).get("along_sup") or {}, along_sup_code=code)\n'),
    "M118_fresh_clause_reads_the_aged_part": (R, '        DF = delta(bB, bC, "fa")', '        DF = delta(bB, bC, "ra")'),
    "M119_secondary_1_parts_swapped": (R, '    DMA, DMAF = delta(bB, bBS, "ra"), delta(bB, bBS, "fa")', '    DMA, DMAF = delta(bB, bBS, "fa"), delta(bB, bBS, "ra")'),
    "M120_mask_trades_not_routed_like_none": (R, 'if mask in ("MASK-NONE", "MASK-HURTS", "MASK-TRADES", "UNRESOLVED") or head == "HEAD-FLAT":', 'if mask in ("MASK-NONE", "MASK-HURTS", "UNRESOLVED") or head == "HEAD-FLAT":'),
    "M121_bs_gate_dropped_on_secondary_1": (R, 'secondary_1(bB, [blk("BS", k) for k in (0, 1)])) if bs_ok else no_bs', 'secondary_1(bB, [blk("BS", k) for k in (0, 1)]))'),
    "M122_rgw_kind_wrong_root": (R, 'SP.DUMP_ROOT["RGW"] = RW_DIR + "/out/t1"', 'SP.DUMP_ROOT["RGW"] = RW_DIR + "/out/t2"'),
    "M123_bs4_kind_reads_the_bs_replay": (R, 'f"{BS4_DIR}/replay/REC_BS4_s{k}.npz"', 'f"{BS4_DIR}/replay/REC_BS_s{k}.npz"'),
    "M124_c1_bs_check_bypassed": (R, 'bs=bs if bs is not None else bs_block_check())', 'bs=bs if bs is not None else {"equal": True})'),
    "M125_own_row_mask_inverted": (HF, '    return (r == o).reshape(r.shape[0], -1).all(axis=1)', '    return (r != o).reshape(r.shape[0], -1).all(axis=1)'),
    "M126_split_parts_swapped": (HF, 'for name, m in (("own_code_rows", o), ("teacher_forced_rows", ~o)):', 'for name, m in (("own_code_rows", ~o), ("teacher_forced_rows", o)):'),
    "M127_headfit_always_tree_bs": (HF, 'DB + ("/tree_bsm" if arm.startswith("BSM") else "/tree_bs")', 'DB + "/tree_bs"'),
    "M128_driver_codecarry_read_dropped": (RUN, '[PY, "-I", HERE + "/bsm_codecarry.py", "read"]', '[PY, "-I", HERE + "/bsm_roll.py", "--diff"]'),
    "M129_driver_floor_without_margin": (RUN, '        return a.start_gib if a.start_gib is not None else STEP_PEAK_GIB[kind] + MARGIN_GIB', '        return a.start_gib if a.start_gib is not None else STEP_PEAK_GIB[kind]'),
    "M130_along_sup_ratio_inverted": (R, 'b["along_sup_n_mean"] / a["along_sup_n_mean"]', 'a["along_sup_n_mean"] / b["along_sup_n_mean"]'),
    "M131_codecarry_wrapper_reads_the_wrong_key_file": (CCW, 'np.load(f"{out_dir}/KEY_{a}_key.npz")', 'np.load(f"{out_dir}/{a}_code.npz")'),
    "M132_g_head_name_flat_bar_raised": (R, 'HEAD_READS, HEAD_FLAT = 0.10, 0.06', 'HEAD_READS, HEAD_FLAT = 0.10, 0.07'),
    "M133_fresh_bar_is_not_F": (R, 'MASK_F = F_CARD ', 'MASK_F = 0.5 '),
    "M63_c5_control_read_from_wrong_root": (RL, "{t9r_root or T9R_T1}/{run_key('T9r', age, k)}/argv.txt", "{t1_root}/{run_key('T9r', age, k)}/argv.txt"),
    "M126_code_probe_tol_rule_dropped": (R, '    tol_ok = _num(p["tol"]) and 0.0 < p["tol"] <= CODE_PROBE_TOL_MAX\n', '    tol_ok = True\n'),
    "M127_code_probe_p_gt_rule_dropped": (R, '    if not (_num(p["p_gt"]) and p["p_gt"] == CODE_PROBE_P_GT):', '    if False:'),
    "M128_code_probe_missing_keys_pass": (R, '    if missing:\n        return [f"along_sup_code probe: keys', '    if False:\n        return [f"along_sup_code probe: keys'),
    "M129_code_probe_one_row_kind_enough": (R, '    for k in ("n_labelled", "n_own_rows", "n_label_rows"):\n', '    for k in ("n_labelled", "n_own_rows"):\n'),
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", TMP=BT + "/tmp", TEMP=BT + "/tmp", BSM_NR=NR)
    r = subprocess.run([PY, "-I", "-m", "pytest", "-q", "-x", "-rf", "-p", "no:cacheprovider", f"--basetemp=C:/Users/Admin/deepbank/bsmr_bt/mut_{os.path.basename(d)}", d + "/test_bsm_read.py"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=d, stdin=subprocess.DEVNULL)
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
        if f.endswith(".py") and f != "run_bsm_read_mutants.py":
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
    out_f = HERE + "/MUTANTS_RESULT_BSM.txt" if not only else HERE + "/MUTANTS_RESULT_BSM_partial.txt"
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
    lines.append(f"ZZ BSM-READ MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {n_red} of {len(names)} RED")
    open(out_f, "w").write("\n".join(lines) + "\n")
    print(lines[-1])
    if os.path.isdir(MUTROOT):
        assert MUTROOT == HERE + "/tmp/mut"
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(MUTROOT) for f in fn)
        shutil.rmtree(MUTROOT, ignore_errors=True)
        with open(DELLOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {MUTROOT} {sz} B (run_bsm_read_mutants own mutant copies / pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
