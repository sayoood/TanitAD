"""edit_m1.py -- hand edits on run_bs4_read_mutants.py: the P0 patterns for three files, the new mutants for what PREREG_L2_BS4 adds, file names."""
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/"
s = open(D + "run_bs4_read_mutants.py", encoding="utf-8", newline="").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


rep('R, RL, RUN = "bs4_read.py", "bs4_roll.py", "run_bs4_read.py"', 'R, RL, RUN, EN, HF = "bs4_read.py", "bs4_roll.py", "run_bs4_read.py", "bs4_engine.py", "headfit.py"')
rep('"    return bool(h == want and filed == want and h2 == am1_want and filed2 == am1_want), h, filed"', '"    return bool(h == want and filed == want and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed"')
rep('(RUN, " and h2 == am1_want and filed2 == am1_want), h, filed", "), h, filed")', '(RUN, " and h2 == am1_want and filed2 == am1_want and h3 == base_want", " and h3 == base_want")')
rep('MUTANTS_RESULT_BS.txt', 'MUTANTS_RESULT_BS4.txt', 2)
rep('MUTANTS_RESULT_BS_partial.txt', 'MUTANTS_RESULT_BS4_partial.txt', 1)
NEW = '''    # ---- new in PREREG_L2_BS4
    "M67_driver_p0_base_ignored": (RUN, " and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed", " and h2 == am1_want and filed2 == am1_want), h, filed"),
    "M68_p0_bs4_sha_constant_changed": (R, "56b77cac325b22361", "56b77cac325b22362"),
    "M69_p0_base_uses_the_main_sha_file": (R, "PREREG_BASE_FILE: PREREG_BASE_SHA_FILE,", "PREREG_BASE_FILE: PREREG_SHA_FILE,"),
    "M70_arm_weight_is_the_old_one": (R, 'BS4_W, BS4_K = 4.0, "swap"', 'BS4_W, BS4_K = 1.0, "swap"'),
    "M71_c3_lever_accepts_any_weight": (R, '    want = {"w_along_sup": float(w), "along_sup_windows": k}', '    want = {"w_along_sup": (got or {}).get("w_along_sup", float(w)), "along_sup_windows": k}'),
    "M72_bs_along_excess_not_gated": (R, '"ex_a")) if bs_ok else no_bs\\n    bs["BS4_minus_BS_cross_track"]', '"ex_a"))\\n    bs["BS4_minus_BS_cross_track"]'),
    "M73_bs_families_not_gated": (R, 'families_view(bs["four_families_BS4_minus_T9r"], "BS4_minus_BS")) if bs_ok else no_bs', 'families_view(bs["four_families_BS4_minus_T9r"], "BS4_minus_BS"))'),
    "M74_block_check_accepts_different": (R, 'rec = {"equal": bool(rc == 0 and str(out).strip().startswith("EQUAL"))', 'rec = {"equal": bool(rc == 0)'),
    "M75_block_equal_takes_any_truthy": (R, '.get("equal") is True\\n    except (OSError, ValueError, AttributeError):', '.get("equal")\\n    except (OSError, ValueError, AttributeError):'),
    "M76_families_view_unfiltered": (R, "if str(k).endswith(suffix)} if isinstance(d, dict) else None", "if True} if isinstance(d, dict) else None"),
    "M77_fresh_guard_ignores_its_pair": (R, "    pair = pair or FRESH_PAIR\\n", "    pair = FRESH_PAIR\\n"),
    "M78_headfit_same_rows_not_compared": (R, '"same_rows": bool(a["rows_sha256"] == b["rows_sha256"])', '"same_rows": True'),
    "M79_headfit_slope_regressed_the_wrong_way": (HF, '"g_fit": float(np.sum(h * y) / yy) if yy > 0', '"g_fit": float(np.sum(h * y) / float(np.sum(h * h))) if yy > 0'),
    "M80_headfit_skill_denominator_wrong": (HF, "den = float(np.mean(smooth_l1(0.0 * h - y)))", "den = float(np.mean(np.abs(y)))"),
    "M81_headfit_controls_always_pass": (HF, '"pass": bool(z["skill"] == 0.0 and z["g_fit"] == 0.0 and t["skill"] == 1.0 and t["g_fit"] == 1.0)}', '"pass": True}'),
    "M82_headfit_rows_hash_ignores_labels": (HF, "        h.update(np.ascontiguousarray(np.asarray(y, np.float32)).tobytes())", "        pass"),
    "M83_headfit_compare_ignores_n": (HF, 'same = bool(ra["rows_sha256"] == rb["rows_sha256"] and ra["n"] == rb["n"])', 'same = bool(ra["rows_sha256"] == rb["rows_sha256"])'),
    "M84_headfit_smooth_l1_beta_changed": (HF, "return np.where(a < 1.0, 0.5 * a * a, a - 0.5)", "return np.where(a < 2.0, 0.5 * a * a, a - 0.5)"),
    "M85_driver_reads_the_whole_old_log": (RUN, "            t = log_since(lf, off)", "            t = log_since(lf, 0)"),
    "M86_driver_blind_reads_the_whole_old_log": (RUN, 't = log_since(HERE + f"/blind_{nm}_s{k}.log", off)', 't = log_since(HERE + f"/blind_{nm}_s{k}.log", 0)'),
    "M87_log_since_ignores_the_offset": (RUN, "            f.seek(off)\\n", "            f.seek(0)\\n"),
    "M88_engine_bs_pair_gate_truthy": (EN, '.get("equal") is True\\n    except (OSError, ValueError, AttributeError):', '.get("equal")\\n    except (OSError, ValueError, AttributeError):'),
    "M89_engine_bs_pair_always_on": (EN, 'BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)', 'BS_ON = True'),
    "M90_aged_headfit_claimed_computed": (R, '"aged_windows": {"status": "not computed",', '"aged_windows": {"status": "computed",'),
    "M91_driver_headfit_step_dropped": (RUN, '[PY, "-I", HERE + "/headfit.py", arm]', '[PY, "-I", HERE + "/bs4_roll.py", "--diff"]'),
    "M92_driver_block_check_step_dropped": (RUN, '[PY, "-I", HERE + "/bs4_read.py", "--bs-check-only"]', '[PY, "-I", HERE + "/bs4_roll.py", "--diff"]'),
'''
rep('    "M63_c5_control_read_from_wrong_root":', NEW + '    "M63_c5_control_read_from_wrong_root":')
open(D + "run_bs4_read_mutants.py", "w", encoding="utf-8", newline="").write(s)
print("ok")
