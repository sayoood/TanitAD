"""edit_m1.py -- run_bsm_read_mutants.py: the five inherited mutants whose pinned text changed in the port (M51, M54, M68, M70, M71) and the new mutants of the BSM logic (M101..M133); one test line for the driver floor."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed
H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/"
M = H + "run_bsm_read_mutants.py"
ed.sub(M, '''"M51_c1_manifest_ignored_in_verdict": (R, '"pass": bool(man_ok and reproduced and pre_ok and ref_pass)', '"pass": bool(reproduced and pre_ok and ref_pass)'),''',
       '''"M51_c1_manifest_ignored_in_verdict": (R, '"pass": bool(man_ok and bs_ok and reproduced and pre_ok and ref_pass)', '"pass": bool(bs_ok and reproduced and pre_ok and ref_pass)'),''')
ed.sub(M, '''"M54_c2_asup_not_required": (R, '            r["pass"] = bool(r["pass"] and not ap)', '            r["pass"] = bool(r["pass"])'),''',
       '''"M54_c2_asup_not_required": (R, '            r["pass"] = bool(r["pass"] and not ap and not cp)', '            r["pass"] = bool(r["pass"] and not cp)'),''')
ed.sub(M, '''"M68_p0_bs4_sha_constant_changed": (R, "56b77cac325b22361", "56b77cac325b22362"),''', '''"M68_p0_bsm_sha_constant_changed": (R, "8d24c57c06650a572", "8d24c57c06650a573"),''')
ed.sub(M, '''"M70_arm_weight_is_the_old_one": (R, 'BSM_W, BSM_K = 4.0, "swap"', 'BSM_W, BSM_K = 1.0, "swap"'),''', '''"M70_arm_weight_is_the_old_one": (R, 'BSM_W, BSM_K, BSM_CODE = 1.0, "swap", "own"', 'BSM_W, BSM_K, BSM_CODE = 4.0, "swap", "own"'),''')
ed.sub(M, '''"M71_c3_lever_accepts_any_weight": (R, '    want = {"w_along_sup": float(w), "along_sup_windows": k}', '    want = {"w_along_sup": (got or {}).get("w_along_sup", float(w)), "along_sup_windows": k}'),''',
       '''"M71_c3_lever_accepts_any_weight": (R, '    want = {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": code}', '    want = {"w_along_sup": (got or {}).get("w_along_sup", float(w)), "along_sup_windows": k, "along_sup_code": code}'),''')
ed.sub(M, 'R, RL, RUN, EN, HF = "bsm_read.py", "bsm_roll.py", "run_bsm_read.py", "bsm_engine.py", "headfit.py"\n', 'R, RL, RUN, EN, HF = "bsm_read.py", "bsm_roll.py", "run_bsm_read.py", "bsm_engine.py", "headfit.py"\nCCW = "bsm_codecarry.py"\n')
NEW = '''    # ---- NEW in PREREG_L2_BSM: the fresh clause, the three name tables, the controls and counters, g_head, the BS4 / RW kinds, the head fit split, the driver
    "M101_fresh_bound_inclusive": (R, '    return bool(DF["ci95"][1] < F)', '    return bool(DF["ci95"][1] <= F)'),
    "M102_clears_ignores_the_fresh_clause": (R, '        return "M-CLEARS" if fresh_non_inferior(DF, F) else "M-TRADES"', '        return "M-CLEARS"'),
    "M103_missing_fresh_clause_not_refused": (R, '        if not (isinstance(DF, dict) and "ci95" in DF):\\n', '        if False:\\n'),
    "M104_blocked_not_first": (R, '    if not ok:\\n        return "BLOCKED"\\n    lo, hi = D["ci95"]\\n', '    if False:\\n        return "BLOCKED"\\n    lo, hi = D["ci95"]\\n'),
    "M105_mask_helps_floor_exclusive": (R, 'if DMA["D"] <= -F and hi < 0', 'if DMA["D"] < -F and hi < 0'),
    "M106_mask_helps_ignores_fresh_part": (R, '        return "MASK-HELPS" if DMAF["ci95"][1] < F else "MASK-TRADES"', '        return "MASK-HELPS"'),
    "M107_mask_none_not_the_whole_interval": (R, '    if lo > -F and hi < F:\\n        return "MASK-NONE"', '    if lo > -F or hi < F:\\n        return "MASK-NONE"'),
    "M108_mask_hurts_one_seed_enough": (R, 'all(x > 0 for x in DMA["per_seed_D"])', 'any(x > 0 for x in DMA["per_seed_D"])'),
    "M109_head_reads_one_seed_enough": (R, '    if all(x >= HEAD_READS for x in g):', '    if any(x >= HEAD_READS for x in g):'),
    "M110_g_head_controls_ignored": (R, '        bad_c = [k for k in ("C0", "C1", "C2") if cc.get(k) is not True]\\n', '        bad_c = []\\n'),
    "M111_c1_bs_block_ignored": (R, '"pass": bool(man_ok and bs_ok and reproduced', '"pass": bool(man_ok and reproduced'),
    "M112_c2_code_probe_not_required": (R, 'r["pass"] = bool(r["pass"] and not ap and not cp)', 'r["pass"] = bool(r["pass"] and not ap)'),
    "M113_absent_code_probe_passes": (R, '    if p is None:\\n        return [f"no along_sup_code probe', '    if False:\\n        return [f"no along_sup_code probe'),
    "M114_tf_lines_needed_zero": (R, 'N_LOG_LINES, MIN_TF_LINES = 60, 50', 'N_LOG_LINES, MIN_TF_LINES = 60, 0'),
    "M115_tf_zero_counts_as_positive": (R, 'if _num(r.get("along_sup_tf")) and r["along_sup_tf"] > 0:', 'if _num(r.get("along_sup_tf")) and r["along_sup_tf"] >= 0:'),
    "M116_tf_rule_dropped": (R, '    if n_tf < MIN_TF_LINES:', '    if False:'),
    "M117_code_lever_always_matches": (R, '    got = ((s or {}).get("levers") or {}).get("along_sup")\\n', '    got = dict(((s or {}).get("levers") or {}).get("along_sup") or {}, along_sup_code=code)\\n'),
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
'''
ed.sub(M, '    "M63_c5_control_read_from_wrong_root":', NEW + '    "M63_c5_control_read_from_wrong_root":')
T = H + "test_bsm_read.py"
ed.sub(T, '    assert src.count("a.start_gib") == 2 and "default=None" in src', '    assert "return a.start_gib if a.start_gib is not None else STEP_PEAK_GIB[kind] + MARGIN_GIB" in src and src.count("a.start_gib") == 2 and "default=None" in src')
print("edit_m1 done")
