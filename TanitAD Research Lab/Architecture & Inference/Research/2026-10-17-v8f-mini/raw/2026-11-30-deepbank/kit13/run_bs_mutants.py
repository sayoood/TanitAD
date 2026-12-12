"""run_bs_mutants.py -- mutation run of test_bs_gate.py: each mutant is a copy of dscale10k_check_bs.py (or of bs_arm_run.py for the C3 / label rules) with ONE pin of the BS gate deleted or loosened (exact string
replacements, each asserted to apply once); the whole test file is run against it (env BS_CHECKER_PATH / BS_ARM_RUN_PATH) and must go RED. RED means: pytest rc 1 AND a summary line naming failures. The unmutated files
must be green (rc 0, a "passed" summary). Every run records the pytest SUMMARY LINE and the STDERR TAIL; a mutant whose summary line is empty is NO-SUMMARY and does not count as caught.
Targets: the checker, bs_arm_run.py, bs_records_gate.py (RGF, env BS_RECORDS_GATE_PATH), run_bs_chain.py (CHN, env BS_CHAIN_PATH) and one extra kit file (EXTRA, env BS_EXTRA_KIT_FILE).
Results: kit13/MUTANTS_RESULT_BS.txt. Own temp (mutant copies, pytest basetemps) is deleted at the end, by literal path, and logged.
usage: run_bs_mutants.py [--tmp DIR] [--workers N] [--only NAME,NAME] [--check-anchors]"""
import concurrent.futures, os, shutil, subprocess, sys, time

KIT13 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TMP = "C:/Users/Admin/deepbank/bs4_mut_tmp"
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
    elif f in ("-h", "--help"):
        print("usage: run_bs_mutants.py [--tmp DIR] [--workers N] [--only NAME,NAME] [--check-anchors]")
        sys.exit(0)
CHK = KIT13 + "/dscale10k_check_bs.py"
ARM = KIT13 + "/bs_arm_run.py"
RGF = KIT13 + "/bs_records_gate.py"
CHN = KIT13 + "/run_bs_chain.py"
EXTRA = "EXTRA"                                  # a whole extra kit file (text), scanned by the test through env BS_EXTRA_KIT_FILE
TREE_LOOPS = ('(tree_l2b / tree_recov\'s trainer under the BS name is refused)")\n    for rel, full in BS_TREE_PINS.items():\n        fp = os.path.join(root, *rel.split("/"))\n        if not os.path.isfile(fp) or sha_file(fp) != full:\n'
              '            bad.append(f"{rel} under the tree does not hash to the card\'s {full[:12]}...")\n    for rel, pre in L2B_TREE_PREFIX_PINS.items():')
BANK_SHA = ('BS --dagger-bank {bk!r} / the pair\'s {bkp!r} is not T6\'s {want_bk!r}")\n    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]\n    if shd != want_sha or shp != want_sha:')
# name -> (target file, [(old, new), ...]); every old must occur exactly once in the target
MUTANTS = {
    "B01_head_pin_removed": (CHK, [('    if a.get("--along-head") != ["on"]:\n        bad.append(f"BS --along-head reads', '    if False:\n        bad.append(f"BS --along-head reads')]),
    "B02_head_off_accepted": (CHK, [('    if a.get("--along-head") != ["on"]:\n        bad.append(f"BS --along-head reads', '    if a.get("--along-head") not in (["on"], ["off"]):\n        bad.append(f"BS --along-head reads')]),
    "B03_pins_not_required": (CHK, [('REQUIRED_BS = ("C-BS-PINS",)', 'REQUIRED_BS = ()')]),
    "B04_dose_pin_removed": (CHK, [('    if a.get("--dagger-p") != [BS_P]:\n        bad.append(f"BS --dagger-p reads', '    if False:\n        bad.append(f"BS --dagger-p reads')]),
    "B05_label_pin_removed": (CHK, [('    if a.get("--dagger-label") != [BS_LABEL]:\n        bad.append(f"BS --dagger-label reads', '    if False:\n        bad.append(f"BS --dagger-label reads')]),
    "B06_no_flag_rule_removed": (CHK, [('BS_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")', 'BS_NO_FLAGS = ()')]),
    "B07_tree_name_not_checked": (CHK, [('    if os.path.basename(root.rstrip("/\\\\")) != BS_TREE_BASENAME:\n        bad.append(f"the trainer tree {root!r} is not {BS_TREE_BASENAME} (tree_l2b / tree_recov\'s trainer under the BS',
                                         '    if False:\n        bad.append(f"the trainer tree {root!r} is not {BS_TREE_BASENAME} (tree_l2b / tree_recov\'s trainer under the BS')]),
    "B08_code_file_full_pins_removed": (CHK, [(TREE_LOOPS, TREE_LOOPS.replace("for rel, full in BS_TREE_PINS.items():", "for rel, full in {}.items():"))]),
    "B09_code_file_prefix_pins_removed": (CHK, [(TREE_LOOPS, TREE_LOOPS.replace("for rel, pre in L2B_TREE_PREFIX_PINS.items():", "for rel, pre in {}.items():"))]),
    "B10_bank_path_pin_removed": (CHK, [('    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:\n        bad.append(f"BS --dagger-bank', '    if False:\n        bad.append(f"BS --dagger-bank')]),
    "B11_bank_sha_pin_removed": (CHK, [(BANK_SHA, BANK_SHA.replace("    if shd != want_sha or shp != want_sha:", "    if False:"))]),
    "B12_ticks_pin_not_applied_to_bs": (CHK, [('    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD"):\n        return []\n    if b is None:')]),
    "B13_hyg_clause_removed": (CHK, [('hyg=bs_hyg_problems)', 'hyg=lambda sc: [])')]),
    "B14_hyg_n_trainable_constant_wrong": (CHK, [('BS_N_TRAINABLE = BS_BASE_N_TRAINABLE + L2B_ALONG_PARAMS', 'BS_N_TRAINABLE = BS_BASE_N_TRAINABLE')]),
    "B15_label_rules_removed_from_selfcheck": (CHK, [('        bad += bs_label_problems(sc)', '        pass')]),
    "B16_label_lever_unchecked_both_rules": (CHK, [('    if lab != {BS_LABEL}:', '    if False:'), ('    if lab - ({"human"} if allow_label is None else {allow_label}):', '    if False:')]),
    "B17_eligibility_unchecked": (CHK, [('BS builds with no cache")\n    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")\n    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):',
                                         'BS builds with no cache")\n    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")\n    if False:')]),
    "B18_label_rows_changed_unchecked": (CHK, [('    if not (isinstance(rc, int) and rc > 0):\n        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")\n    return bad\n\n\ndef bs_along_sup_lever_problems',
                                               '    if False:\n        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")\n    return bad\n\n\ndef bs_along_sup_lever_problems')]),
    "B19_c5_ticks_unchecked": (CHK, [('    for t in BS_C5_TICKS:\n        v = rep_t.get(str(t))', '    for t in ():\n        v = rep_t.get(str(t))')]),
    "B20_c5_not_bound_to_selfcheck": (CHK, [('bad.append(f"C5 record\'s label reads {c5.get(\'label\')!r}, expected {BS_LABEL!r}")\n    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:',
                                             'bad.append(f"C5 record\'s label reads {c5.get(\'label\')!r}, expected {BS_LABEL!r}")\n    if False:')]),
    "B21_c5_record_not_required": (CHK, [('    if not isinstance(c5, dict):\n        return [f"no C5 record ({BS_C5_FILE}', '    if not isinstance(c5, dict):\n        return []  # [f"no C5 record ({BS_C5_FILE}')]),
    "B22_c5_selfcheck_ok_unchecked": (CHK, [('    if c5.get("selfcheck_ok") is not True:\n        bad.append("C5: the trainer\'s own selfcheck inside the recorder did not pass")\n    return bad\n\n\ndef bs_share_problems',
                                             '    if False:\n        bad.append("C5: the trainer\'s own selfcheck inside the recorder did not pass")\n    return bad\n\n\ndef bs_share_problems')]),
    "B23_c5_not_called_by_pins": (CHK, [('    bad += bs_c5_problems(c5, arm, sc_sha)\n    bad += bs_asup_problems(asup, arm, sc_sha)\n    return bad', '    bad += bs_asup_problems(asup, arm, sc_sha)\n    return bad')]),
    "B24_pair_dispatch_removed": (CHK, [('        return bs_pair_problems(toks, pair_toks, arm, token)\n', '        pass\n')]),
    "B25_pair_flag_set_unchecked": (CHK, [('    if only_a != sorted(BS_NEW_FLAGS) or only_b:\n        bad.append(f"flags only on the BS side', '    if False:\n        bad.append(f"flags only on the BS side')]),
    "B26_template_allows_no_head": (CHK, [('({"--along-head"} if kind in ("L2B", "BHD", "BS") else set())', '({"--along-head"} if kind in ("L2B", "BHD") else set())')]),
    "B27_template_allows_no_label": (CHK, [('kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BS")', 'kind in ("RL", "RK", "T7", "T8", "T9", "BHD")')]),
    "B28_dose_not_own_in_template": (CHK, [('({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BS") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9", "BHD") else set())')]),
    "B29_dose_template_equality_applies": (CHK, [('        if kind in ("T9", "BHD", "BS"):\n            pass ', '        if kind in ("T9", "BHD"):\n            pass ')]),
    "B30_kind_not_registered": (CHK, [('L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD", "BS")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD")')]),
    "B31_mint_put_renamed": (CHK, [('            put("C-BS-PINS", bs_pins_problems(', '            put("C-BS-PINS-X", bs_pins_problems(')]),
    "B32_argv_pins_not_in_template_path": (CHK, [('        if kind == "BS":\n            bad += bs_argv_pins(a, seed)\n', '')]),
    "B33_template_allows_no_new_flags": (CHK, [('({"--w-along-sup", "--along-sup-windows"} if kind == "BS" else set())', 'set()')]),
    # the B-s additions: both new flags pinned, G-DVB from the built levers, the tree, the along_sup probe
    "N01_w_pin_removed": (CHK, [('    if a.get("--w-along-sup") != [BS_W]:\n        bad.append(f"BS --w-along-sup reads', '    if False:\n        bad.append(f"BS --w-along-sup reads')]),
    "N02_windows_pin_removed": (CHK, [('    if a.get("--along-sup-windows") != [BS_K]:\n        bad.append(f"BS --along-sup-windows reads', '    if False:\n        bad.append(f"BS --along-sup-windows reads')]),
    "N03_w_zero_accepted": (CHK, [('    if not (math.isfinite(_w) and _w > 0.0):', '    if False:'), ('    if a.get("--w-along-sup") != [BS_W]:\n        bad.append(f"BS --w-along-sup reads', '    if a.get("--w-along-sup") not in ([BS_W], ["0.0"]):\n        bad.append(f"BS --w-along-sup reads')]),
    "N04_windows_flipped_accepted": (CHK, [('    if a.get("--along-sup-windows") != [BS_K]:\n        bad.append(f"BS --along-sup-windows reads', '    if a.get("--along-sup-windows") not in ([BS_K], ["all"]):\n        bad.append(f"BS --along-sup-windows reads')]),
    "N05_bhd_argv_accepted_under_bs_name": (CHK, [('    if only_a != sorted(BS_NEW_FLAGS) or only_b:', '    if only_a not in (sorted(BS_NEW_FLAGS), ["--along-head"]) or only_b:'),
                                                  ('    if a.get("--w-along-sup") != [BS_W]:\n        bad.append(f"BS --w-along-sup reads', '    if False:\n        bad.append(f"BS --w-along-sup reads'),
                                                  ('    if a.get("--along-sup-windows") != [BS_K]:\n        bad.append(f"BS --along-sup-windows reads', '    if False:\n        bad.append(f"BS --along-sup-windows reads'),
                                                  ('    bad += bs_dvb_problems(a, sc)\n', ''), ('    bad += bs_along_sup_lever_problems(sc)\n    return bad', '    return bad')]),
    "N06_flag_missing_from_levers_accepted": (CHK, [('    bad += bs_along_sup_lever_problems(sc)\n    return bad', '    return bad'), ('    bad += bs_dvb_problems(a, sc)\n', '')]),
    "N07_dvb_not_called": (CHK, [('    bad += bs_dvb_problems(a, sc)\n', '')]),
    "N08_dvb_argv_equals_built_dropped": (CHK, [('            same = conv(v[0]) == lev[key]', '            same = True')]),
    "N09_lever_w_value_unchecked": (CHK, [('    if not (_l2b_num(w) and math.isfinite(w) and w == float(BS_W)):', '    if False:')]),
    "N10_lever_windows_value_unchecked": (CHK, [('    if asl.get("along_sup_windows") != BS_K:', '    if False:')]),
    "N11_tree_l2b_accepted_as_root": (CHK, [('BS_TREE_BASENAME = "tree_bs"', 'BS_TREE_BASENAME = "tree_l2b"'), ('    for rel, full in BS_TREE_PINS.items():', '    for rel, full in {}.items():')]),
    "N12_asup_not_called": (CHK, [('    bad += bs_asup_problems(asup, arm, sc_sha)\n    return bad', '    return bad')]),
    "N13_asup_record_optional": (CHK, [('    if not isinstance(rec, dict):\n        return [f"no along_sup probe record ({BS_ASUP_FILE}', '    if not isinstance(rec, dict):\n        return []  # [f"no along_sup probe record ({BS_ASUP_FILE}')]),
    "N14_asup_label_bar_loosened": (CHK, [('    if not (_l2b_num(m) and m <= BS_LABEL_TOL):', '    if False:')]),
    "N15_asup_label_n_unchecked": (CHK, [('    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):\n        bad.append(f"asup label_check: n reads', '    if False:\n        bad.append(f"asup label_check: n reads')]),
    "N16_asup_head_grad_unchecked": (CHK, [('    if not (g is not None and g > 0.0):\n        bad.append(f"asup: the head\'s gradient', '    if False:\n        bad.append(f"asup: the head\'s gradient')]),
    "N17_asup_controls_loosened": (CHK, [('        if not (_l2b_num(v) and v == 0.0):\n            bad.append(f"asup: control', '        if not (_l2b_num(v) and v <= 1e-3):\n            bad.append(f"asup: control')]),
    "N18_asup_total_unchecked": (CHK, [('    if t is not None and not (d is not None and abs(d - float(BS_W) * t)', '    if False and not (d is not None and abs(d - float(BS_W) * t)')]),
    "N19_asup_not_bound_to_selfcheck": (CHK, [('    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:', '    if False:')]),
    "N20_asup_mode_unchecked": (CHK, [('    if rec.get("mode") != "real":', '    if False:')]),
    "N21_asup_zero_grad_params_unchecked": (CHK, [('    if z != 0:', '    if False:')]),
    "N22_asup_swapped_rows_unchecked": (CHK, [('    if not (isinstance(ns, int) and not isinstance(ns, bool) and ns > 0):', '    if False:')]),
    "N23_asup_term_unchecked": (CHK, [('    if not (t is not None and math.isfinite(t) and t > 0.0):', '    if False:')]),
    "N24_asup_logged_unchecked": (CHK, [('    if p.get("term_logged") is not True:', '    if False:')]),
    "N25_asup_label_source_unchecked": (CHK, [('    if lc.get("source") != "bank arrays', '    if False and lc.get("source") != "bank arrays')]),
    "N26_asup_w_windows_unchecked": (CHK, [('    if not (_l2b_num(rec.get("w")) and rec.get("w") == float(BS_W)) or rec.get("windows") != BS_K:', '    if False:')]),
    "N27_asup_file_not_read_at_mint": (CHK, [('bs_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, _as)', 'bs_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, {"x": 1})')]),
    # the shared head rules (defined once, in l2b_selfcheck_problems; BS rides them)
    "H01_along_lever_unchecked": (CHK, [('    if not ah or any(x != "on" for x in ah):', '    if False:')]),
    "H02_zero_init_lever_unchecked": (CHK, [('    if not az or any(x is not True for x in az):', '    if False:')]),
    "H03_probe_identity_bar_loosened": (CHK, [('    if not (_l2b_num(v) and v == L2B_ID_MAX):', '    if not (_l2b_num(v) and v <= 1e-2):')]),
    "H04_probe_control_bars_loosened": (CHK, [('    for k in ("control_y_head_grad", "control_prior_grad"):\n        v = pr.get(k)\n        if not (_l2b_num(v) and v == 0.0):', '    for k in ("control_y_head_grad", "control_prior_grad"):\n        v = pr.get(k)\n        if not (_l2b_num(v) and v <= 1e-6):')]),
    "H05_probe_loss_grad_bar_loosened": (CHK, [('    v = pr.get("loss_grad_last_layer")\n    if not (_l2b_num(v) and v > 0.0):', '    v = pr.get("loss_grad_last_layer")\n    if not (_l2b_num(v) and v >= 0.0):')]),
    "H06_probe_bias_bar_loosened": (CHK, [('    if not (_l2b_num(v) and v <= L2B_BIAS_X_TOL):', '    if not (_l2b_num(v) and v <= 1.0):')]),
    "H07_declared_vs_built_unchecked": (CHK, [('    if sc.get("declared_vs_built") != "PASS":\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = ',
                                              '    if False:\n        bad.append(f"declared_vs_built reads {sc.get(\'declared_vs_built\')!r}")\n    lev = sc.get("levers", {})\n    ah = ')]),
    "H08_probe_pass_unchecked": (CHK, [('    if pr.get("pass") is not True:\n        bad.append("along_head_probe does not read pass")', '    if False:\n        bad.append("along_head_probe does not read pass")')]),
    "H10_base_group_constant_changed": (CHK, [('BS_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868,', 'BS_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321738, "T": 1463867,')]),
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
    "A12_along_sup_run_rule_dropped": (ARM, [('        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k)', '        pass')]),
    "A13_logged_term_finite_unchecked": (ARM, [('            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0):', '            if False:')]),
    "A14_summary_lever_equality_dropped": (ARM, [('    if asl != {"w_along_sup": float(w), "along_sup_windows": k}:', '    if False:')]),
    "A15_term_never_saw_a_row_accepted": (ARM, [('    elif n_rows == 0:', '    elif False:')]),
    "A16_term_absent_from_log_accepted": (ARM, [('    if n_terms == 0:', '    if False:')]),
    # the records gate and the chain's go record
    "R01_prereg_not_checked": (RGF, [('        bad += prereg_problems(*prereg)', '        pass')]),
    "R02_go_argv_not_checked": (RGF, [('        bad += go_argv_problems(go, argv_dir)', '        pass')]),
    "K01_tail_green_reads_the_whole_log": (CHN, [('f.seek(_S0.get(log, 0))', 'f.seek(0)')]),
    "K02_train_folder_with_results_is_moved": (CHN, [('    if any(f.endswith(".pt") for f in os.listdir(d)) or (os.path.isfile(lg) and os.path.getsize(lg) > 0):', '    if False:')]),
    "K03_trainers_own_log_not_read_for_memory_errors": (CHN, [('        oom = host_oom(log_path, start) or any(', '        oom = host_oom(log_path, start) or False and any(')]),
    "K04_a_refused_set_aside_is_ignored": (CHN, [('            if stop:', '            if False:')]),
    "R03_11_new_tests_not_checked": (RGF, [('            if (r.get("new_along_sup_tests") or {}).get("n_pass") != 11:', '            if False:')]),
    "R04_manifest_prefix_not_checked": (RGF, [('    if not msha.startswith(EXPECT_PREFIX):', '    if False:')]),
    "R05_go_w_compare_dropped": (RGF, [('        if not same_w:', '        if False:')]),
    "R06_go_windows_compare_dropped": (RGF, [('        if ak != k:', '        if False:')]),
    "R07_prereg_sha_compare_dropped": (RGF, [('    return [] if m.group(0).lower() == got else', '    return [] if True else')]),
    "R08_go_arms_unchecked": (RGF, [('    if g.get("arms") != list(ARMS):', '    if False:')]),
    "R09_written_by_unchecked": (RGF, [('            if r.get("written_by") != "bs_suite.py compare":', '            if False:')]),
    "C01_go_w_unchecked": (CHN, [('    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w > 0.0):', '    if False:')]),
    "C02_go_windows_unchecked": (CHN, [('    if g.get("along_sup_windows") not in ("swap", "all"):', '    if False:')]),
    "C03_prereg_not_checked_in_chain": (CHN, [('        bad = RG.prereg_problems()', '        bad = []')]),
    "C04_go_keys_unchecked": (CHN, [('    if set(g) != GO_KEYS:', '    if False:')]),
    "C05_bhd_gate_step_dropped": (CHN, [('"l2b_gate_on_bs_checker", "bhd_gate_on_bs_checker", "bs_mutants"', '"l2b_gate_on_bs_checker", "bs_mutants"')]),
    "C06_go_not_checked_before_start": (CHN, [('    bad = go_problems()\n    if not bad:\n        import bs_records_gate as RG', '    bad = []\n    if not bad:\n        import bs_records_gate as RG')]),
    # a kit file that writes the go record (the MM alone writes it): the test scans every kit script plus this extra file
    "G01_pi_go_writer_present_in_a_kit_file": (EXTRA, "import json\nGO_PATH = 'F:/x/records/PI_GO_BS4.json'\njson.dump({'record': 'PI_GO_BS4'}, open(GO_PATH, 'w'))\n"),
}


def run(chk_path, arm_path, tag, rg_path=None, ch_path=None, extra=None):
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, BS_CHECKER_PATH=chk_path, BS_ARM_RUN_PATH=arm_path, BS_RECORDS_GATE_PATH=rg_path or RGF, BS_CHAIN_PATH=ch_path or CHN, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    if extra:
        env["BS_EXTRA_KIT_FILE"] = extra
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT13 + "/test_bs_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = out[-1] if out else ""
    err = [ln for ln in r.stderr.splitlines() if ln.strip()][-3:]
    return r.returncode, summary, " | ".join(e.strip()[:160] for e in err)


KIT_LINE = 'KIT13 = os.path.dirname(os.path.abspath(__file__)).replace("\\\\", "/")'


def build(name):
    target, pairs = MUTANTS[name]
    if target == EXTRA:
        return target, pairs
    s0 = open(target, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s0 else "\n"
    m = s0.replace("\r\n", "\n")
    for old, new in pairs:
        c = m.count(old)
        assert c == 1, f"{name}: pattern found {c} times: {old[:90]!r}"
        m = m.replace(old, new)
    if m.count(KIT_LINE) == 1:                                           # a copy in another folder must still point at kit13 (records, shim paths, the go record)
        m = m.replace(KIT_LINE, f'KIT13 = "{KIT13}"')
    return target, (m.replace("\n", nl) if nl == "\r\n" else m)


def one(name):
    target, text = build(name)
    p = f"{TMP}/{name}.py"
    os.makedirs(TMP, exist_ok=True)
    open(p, "w", encoding="utf-8", newline="").write(text)
    chk, arm, rg, ch, ex = CHK, ARM, RGF, CHN, None
    if target == CHK:
        chk = p
    elif target == ARM:
        arm = p
    elif target == RGF:
        rg = p
    elif target == CHN:
        ch = p
    else:
        ex = p
    rc, summ, err = run(chk, arm, name, rg, ch, ex)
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
    lines.append(f"ZZ BS MUTANTS {'ALL RED' if ok else 'NOT ALL CAUGHT'}, control {'green' if gok else 'NOT green'}: {sum(r[1] for r in res)} of {len(res)} RED")
    open(KIT13 + "/MUTANTS_RESULT_BS.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree(TMP, ignore_errors=True)
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {TMP} {sz} B (run_bs_mutants own mutant copies + pytest basetemps)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
