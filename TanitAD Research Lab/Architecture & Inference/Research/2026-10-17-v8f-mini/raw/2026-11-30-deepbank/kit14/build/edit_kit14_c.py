"""edit_kit14_c.py -- hand edits on the chain dry test (test_bsm_chain_dry.py), the asup-probe test and the mutant runner (run_bsm_mutants.py): kit13's mutant set re-targeted to the BSM block and its anchors, the runner's BSM-block scoping
(an anchor that occurs in both the BS and the BSM block mutates the BSM block, the later one), more targets (bsm_argv.py, bsm_tree.py, run_bsm_chain.cmd, bsm_suite.py, bsm_records.py), and at least one new mutant per change 1-8 of
the brief. Every replacement is asserted to apply exactly once (or the stated count). usage: edit_kit14_c.py [KIT_DIR]"""
import re, sys

K = (sys.argv[1] if len(sys.argv) > 1 else "F:/TanitAD-scratch/rollhist/deepbank/kit14").replace("\\", "/") + "/"


def ed(f, pairs):
    p = K + f
    s = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    s = s.replace("\r\n", "\n")
    for a, b, *c in pairs:
        n = c[0] if c else 1
        assert s.count(a) == n, (f, s.count(a), n, a[:110])
        s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)


def edre(f, pat, new, flags=re.S):
    p = K + f
    s = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    s = s.replace("\r\n", "\n")
    assert len(re.findall(pat, s, flags)) == 1, (f, pat[:80])
    m = re.search(pat, s, flags)
    s = s[:m.start()] + new + s[m.end():]
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)


# ------------------------------------------------------------------------------------------------ the chain dry test
ed("test_bsm_chain_dry.py", [
    ("import copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, time\n", "import copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, time\n"),
    ("    m.wait_commit = lambda name, need, max_s=0: None\n", "    m.wait_commit = lambda name, need, max_s=0, polls=2: None\n"),
    ('        calls.append({"name": name, "argv": [str(x) for x in argv], "gpu": gpu})\n', '        calls.append({"name": name, "argv": [str(x) for x in argv], "gpu": gpu, "need": need, "polls": _k.get("polls")})\n'),
    ('    elif os.path.isfile(go_real):\n        res["refuses_without_go_record_subprocess"] = "SKIPPED: the PI-go record exists (the MM has written it)"\n    else:\n',
     '    elif True:\n        res["refuses_without_go_record_subprocess"] = "SKIPPED: kit14 never starts the real chain from a test (the wrapper test in test_bsm_gate.py loads it under -I with step() replaced)"\n    else:\n'),
    ('    res["train_steps_use_bsm_arm_run"] = all(any(a.endswith("bsm_arm_run.py") for a in c["argv"]) for c in calls if c["name"].startswith("train_"))\n',
     '    res["train_steps_use_bsm_arm_run"] = all(any(a.endswith("bsm_arm_run.py") for a in c["argv"]) for c in calls if c["name"].startswith("train_"))\n    res["train_steps_wait_for_15_gib_on_3_polls"] = bool([c for c in calls if c["name"].startswith("train_")]) and all(c["need"] == 15.0 and c["polls"] == 3 for c in calls if c["name"].startswith("train_"))\n'),
    ('along_sup={"w_along_sup": 1.0, "along_sup_windows": "swap"})\n    sc["levers"]["params"]', 'along_sup={"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"})\n    sc["along_sup_code_probe"] = {"p_gt": 0.5, "n_labelled": 18, "n_own_rows": 21, "n_label_rows": 9, "max_abs_term_diff": 2e-8, "tol": 1e-6}\n    sc["levers"]["params"]'),
    ('    json.dump({"argv": BA.render("BSM_s0", w="0.5")}, open(d + "/argv.json", "w"))                 # the argv says 0.5, the built stage says 1.0 (= BSM_W): only G-DVB sees it\n',
     '    _t = BA.render("BSM_s0")\n    _t[_t.index("--w-along-sup") + 1] = "0.5"\n    json.dump({"argv": _t}, open(d + "/argv.json", "w"))                 # the argv says 0.5, the built stage says 1.0 (= BSM_W): only G-DVB sees it\n'),
    ('    bad = copy.deepcopy(sc); bad["levers"].pop("along_sup")\n    put_sc(bad, c5g)\n    res["smoke_ok_flag_missing_from_levers_refused"] = m.smoke_ok("BSM_s0")() is not None\n',
     '    bad = copy.deepcopy(sc); bad["levers"].pop("along_sup")\n    put_sc(bad, c5g)\n    res["smoke_ok_flag_missing_from_levers_refused"] = m.smoke_ok("BSM_s0")() is not None\n'
     '    bad = copy.deepcopy(sc); bad["levers"]["along_sup"].pop("along_sup_code")\n    put_sc(bad, c5g)\n    res["smoke_ok_code_lever_missing_refused"] = m.smoke_ok("BSM_s0")() is not None\n'
     '    bad = copy.deepcopy(sc); bad.pop("along_sup_code_probe")\n    put_sc(bad, c5g)\n    res["smoke_ok_code_probe_missing_refused"] = m.smoke_ok("BSM_s0")() is not None\n'
     '    bad = copy.deepcopy(sc); bad["along_sup_code_probe"]["n_label_rows"] = 0\n    put_sc(bad, c5g)\n    res["smoke_ok_code_probe_without_label_rows_refused"] = m.smoke_ok("BSM_s0")() is not None\n'
     '    bad = copy.deepcopy(sc); bad["along_sup_code_probe"]["n_own_rows"] = 0\n    put_sc(bad, c5g)\n    res["smoke_ok_code_probe_without_own_rows_refused"] = m.smoke_ok("BSM_s0")() is not None\n'),
    ('                "M6 GPU step without the shared lock wrapper":', '                "M18 training gate lowered to 8 GiB on 2 polls": (\'f"{L3}/runs/{arm}/train_chain.log", 15.0, polls=3,\', \'f"{L3}/runs/{arm}/train_chain.log", 8.0, polls=2,\'),\n                "M6 GPU step without the shared lock wrapper":'),
    ('                                        (\'    _g = json.load(open(GO_PATH, encoding="utf-8"))\', \'    _g = {"w_along_sup": 1.0, "along_sup_windows": "swap"}\')],', '                                        (\'    _g = json.load(open(GO_PATH, encoding="utf-8"))\', \'    _g = {"w_along_sup": 1.0, "along_sup_windows": "swap"}\')],'),
])
edre("test_bsm_chain_dry.py", r'^GOOD_GO = \{.*?\}\n', '''GOOD_GO = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "synthetic test record", "prereg": "next_recov/l2/PREREG_L2_BSM.md",
           "prereg_sha256": hashlib.sha256(open("F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/PREREG_L2_BSM.md", "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0, "along_sup_windows": "swap",
           "along_sup_code": "own", "scope": "synthetic test record in a scratch dir, never the MM's"}
''', flags=re.S | re.M)

# ------------------------------------------------------------------------------------------------ the mutant runner
M = "run_bsm_mutants.py"
ed(M, [
    ("(tree_l2b / tree_recov\\'s trainer under the BSM", "(tree_bs / tree_l2b / tree_recov\\'s trainer under the BSM", 3),
    ("'REQUIRED_BS = (\"C-BSM-PINS\",)', 'REQUIRED_BS = ()'", "'REQUIRED_BSM = (\"C-BSM-PINS\",)', 'REQUIRED_BSM = ()'"),
    ('"BHD", "BSM"):\\n        return []\\n    if b is None:\', \'    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD"):', '"BHD", "BS", "BSM"):\\n        return []\\n    if b is None:\', \'    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS"):'),
    ("""({"--along-head"} if kind in ("L2B", "BHD", "BSM") else set())', '({"--along-head"} if kind in ("L2B", "BHD") else set())'""", """({"--along-head"} if kind in ("L2B", "BHD", "BS", "BSM") else set())', '({"--along-head"} if kind in ("L2B", "BHD", "BS") else set())'"""),
    ("""'kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BSM")', 'kind in ("RL", "RK", "T7", "T8", "T9", "BHD")'""", """'kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BS", "BSM")', 'kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BS")'"""),
    ("""'({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BSM") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9", "BHD") else set())'""", """'({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BS", "BSM") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BS") else set())'"""),
    ("""'        if kind in ("T9", "BHD", "BSM"):\\n            pass ', '        if kind in ("T9", "BHD"):\\n            pass '""", """'        if kind in ("T9", "BHD", "BS", "BSM"):\\n            pass ', '        if kind in ("T9", "BHD", "BS"):\\n            pass '"""),
    ("""'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD", "BSM")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD")'""", """'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD", "BS", "BSM")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD", "BS")'"""),
    ("""'({"--w-along-sup", "--along-sup-windows"} if kind == "BSM" else set())', 'set()'""", """'({"--w-along-sup", "--along-sup-windows"} if kind in ("BS", "BSM") else set()) | ({"--along-sup-code"} if kind == "BSM" else set())', '({"--w-along-sup", "--along-sup-windows"} if kind == "BS" else set())'"""),
    (r"""('    bad += bsm_along_sup_lever_problems(sc)\n    return bad', '    return bad')""", r"""('    bad += bsm_along_sup_lever_problems(sc)\n    bad += bsm_code_probe_problems(sc)\n    return bad', '    bad += bsm_code_probe_problems(sc)\n    return bad')""", 2),
    ("""'        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k)', '        pass'""", """'        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k, _c)', '        pass'"""),
    ("""'    if asl != {"w_along_sup": float(w), "along_sup_windows": k}:', '    if False:'""", """'    if asl != {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": "own"}:', '    if False:'"""),
    ("""'            if (r.get("new_along_sup_tests") or {}).get("n_pass") != 11:', '            if False:'""", """'            if (r.get("new_along_sup_code_tests") or {}).get("n_pass") != 12 or (r.get("new_along_sup_code_tests") or {}).get("n") != 12:', '            if False:'"""),
    ('"R03_11_new_tests_not_checked"', '"R03_12_new_tests_not_checked"'),
    ("""'    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w > 0.0):', '    if False:'""", """'    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w == W_GO):', '    if False:'"""),
    ("""'    if g.get("along_sup_windows") not in ("swap", "all"):', '    if False:'""", """'    if g.get("along_sup_windows") != K_GO:', '    if False:'"""),
    ('    "C04_go_keys_unchecked"', '    "C04_go_keys_unchecked"'),
])
# the new mutants (at least one per change 1-8 of the brief), inserted before the G01 entry
NEW = '''    # ---- kit14: one or more mutants per change of the BSM arm (brief items 1-8); every one must go RED with the control green
    "X01_argv_code_requirement_removed": (ARGV, [('    if g(toks, FLAG_CODE) != CODE_VAL:', '    if False:'), ('    if toks[-2:] != APPENDED:', '    if False:'), ('    for f in (*NEW_FLAGS, "--dagger-p",', '    for f in (*BASE_FLAGS, "--dagger-p",')]),
    "X02_argv_bs_pair_not_verified": (ARGV, [('    bad = [f"BS pair: {x}" for x in BS12.verify_one(bs_of(arm), bs, root, w=wv, k=kv)]', '    bad = []')]),
    "X03_argv_other_tokens_may_differ": (ARGV, [('        if x != y and (i == 0 or bs[i - 1] != "--out"):', '        if False:')]),
    "X04_tree_extra_changed_file_accepted": (TREE, [('    res["ok"] = bool(diff == sorted([TRAINER, NEWTEST]) and', '    res["ok"] = bool(True and')]),
    "X05_tree_trainer_before_sha_unchecked": (TREE, [('                     and a.get(TRAINER) == TRAINER_BEFORE\\n', '')]),
    "X06_checker_code_pin_removed": (CHK, [('    if a.get(BSM_CODE_FLAG) != [BSM_CODE]:\\n        bad.append(f"BSM {BSM_CODE_FLAG} reads', '    if False:\\n        bad.append(f"BSM {BSM_CODE_FLAG} reads')]),
    "X07_checker_dvb_guard_removed": (CHK, [('    return [f"G-DVB: the new flag {f} has no read-back entry (BSM_DVB_FLAGS): a lever named in the argv that is never compared with the built run" for f in sorted(set(new_flags) - have)]', '    return []')]),
    "X08_checker_code_flag_dropped_from_the_new_flags_and_the_dvb_table": (CHK, [('BSM_NEW_FLAGS = ("--along-head", "--along-sup-code", "--along-sup-windows", "--w-along-sup")', 'BSM_NEW_FLAGS = ("--along-head", "--along-sup-windows", "--w-along-sup")'), (', ("--along-sup-code", "along_sup_code", str))     # G-DVB', ')     # G-DVB')]),
    "X09_checker_lever_keys_and_code_unchecked": (CHK, [('    if sorted(asl) != BSM_LEVER_KEYS:', '    if False:'), ('    if asl.get("along_sup_code") != BSM_CODE:', '    if False:')]),
    "X10_checker_code_probe_not_in_selfcheck": (CHK, [('    bad += bsm_along_sup_lever_problems(sc)\\n    bad += bsm_code_probe_problems(sc)\\n    return bad', '    bad += bsm_along_sup_lever_problems(sc)\\n    return bad')]),
    "X11_checker_code_probe_absent_accepted": (CHK, [('        return [f"the selfcheck has no {BSM_PROBE_FILE_KEY}: the supervision mask was never probed on the built model (it is written at --along-sup-code own only)"]', '        return []')]),
    "X12_checker_probe_row_counts_unchecked": (CHK, [('    for k in ("n_own_rows", "n_label_rows", "n_labelled"):', '    for k in ("n_labelled",):')]),
    "X13_checker_probe_term_diff_unchecked": (CHK, [('    if not (_l2b_num(d) and math.isfinite(d) and _l2b_num(tol) and math.isfinite(tol) and 0.0 < tol <= 1e-5 and 0.0 <= d <= tol):', '    if False:')]),
    "X14_checker_code_test_file_pin_removed": (CHK, [('                "stack/tests/test_v8f_along_sup_code.py": "0e92a13fc55459c641a23e1df60af418eac606827e08a3251e602d5df0510f5f",\\n', '')]),
    "X15_checker_trainer_pin_loosened_to_tree_bs": (CHK, [('                "stack/tests/test_v8f_along_sup.py": "9be49cfa13de59a6214d0a124df37c891f62d3d7c3132e12e9a9bb63da32aaff",        # unchanged from tree_bs\\n', '')]),
    "X16_checker_pair_dispatch_removed": (CHK, [('    if arm in RH_ARMS and RH_ARMS[arm][0] == "BSM":                                      # BSM: the BSM <-> T9 pair\\n        return bsm_pair_problems(toks, pair_toks, arm, token)\\n', '')]),
    "X17_checker_bs_block_edited": (CHK, [('BS_W = os.environ.get("BS_W", "4.0")', 'BS_W = os.environ.get("BS_W", "5.0")')]),
    "X18_arm_run_code_in_summary_unchecked": (ARM, [('    if asl != {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": "own"}:', '    if asl != {"w_along_sup": float(w), "along_sup_windows": k}:')]),
    "X19_arm_run_argv_code_unchecked": (ARM, [('    if code != "own":', '    if False:')]),
    "X20_arm_run_tf_rule_removed": (ARM, [('    if n_tf_key != n_lines or n_tf_pos < TF_MIN_LINES:', '    if False:')]),
    "X21_arm_run_tf_threshold_zero": (ARM, [('LOG_LINES, TF_MIN_LINES = 60, 50', 'LOG_LINES, TF_MIN_LINES = 60, 0')]),
    "X22_arm_run_line_count_unchecked": (ARM, [('    if n_lines != LOG_LINES:', '    if False:')]),
    "X23_suite_base_is_tree_l2b": (SUITE, [('TREES = {"new": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm", "base": "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"}', 'TREES = {"new": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm", "base": "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"}')]),
    "X24_suite_new_tests_count_unchecked": (SUITE, [('    if len(code_keys) != 12 or rec["new_along_sup_code_tests"]["n_pass"] != 12:', '    if False:')]),
    "X25_suite_floor_removed": (SUITE, [('NEED_GIB = 14.0', 'NEED_GIB = 0.5')]),
    "X26_records_code_flag_not_stripped_for_the_resume_smoke": (RECORDS, [('"--w-along-sup", "--along-sup-windows", "--along-sup-code"):', '"--w-along-sup", "--along-sup-windows"):')]),
    "X27_records_gate_code_compare_dropped": (RGF, [('        if ac != c:', '        if False:')]),
    "X28_records_gate_old_tests_unchecked": (RGF, [('            if (r.get("old_along_sup_tests") or {}).get("n_pass") != 11:', '            if False:')]),
    "X29_records_gate_prereg_sha_in_go_unchecked": (RGF, [('    if os.path.isfile(PREREG_MD) and g.get("prereg_sha256") != hashlib.sha256(open(PREREG_MD, "rb").read()).hexdigest():', '    if False:')]),
    "X30_chain_go_code_unchecked": (CHN, [('    if g.get("along_sup_code") != CODE_GO:', '    if False:')]),
    "X31_chain_go_prereg_sha_unchecked": (CHN, [('    if got is not None and g.get("prereg_sha256") != got:', '    if False:')]),
    "X32_chain_go_w_value_unchecked": (CHN, [('    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w == W_GO):', '    if False:')]),
    "X33_chain_training_gate_lowered": (CHN, [('f"{L3}/runs/{arm}/train_chain.log", 15.0, polls=3,', 'f"{L3}/runs/{arm}/train_chain.log", 8.0, polls=2,')]),
    "X34_chain_polls_not_consecutive": (CHN, [('        n_ok = n_ok + 1 if fc >= need else 0\\n', '        n_ok = n_ok + 1\\n')]),
    "X35_chain_cleanup_guard_reads_bs_": (CHN, [('        assert p.startswith(R + "/bsm_"), p', '        assert p.startswith(R + "/bs_"), p')]),
    "X36_chain_cmd_rc_has_a_trailing_blank": (CMD, [('echo RC %ERRORLEVEL%> ', 'echo RC %ERRORLEVEL% > ')]),
    "X37_chain_cmd_rc_file_is_bs4s": (CMD, [('bsm_chain.rc', 'bs4_chain.rc')]),
'''
ed(M, [('    # a kit file that writes the go record (the MM alone writes it): the test scans every kit script plus this extra file\n', NEW + '    # a kit file that writes the go record (the MM alone writes it): the test scans every kit script plus this extra file\n'),
       ('EXTRA = "EXTRA"                                  # a whole extra kit file (text), scanned by the test through env BSM_EXTRA_KIT_FILE\n',
        'EXTRA = "EXTRA"                                  # a whole extra kit file (text), scanned by the test through env BSM_EXTRA_KIT_FILE\nARGV, TREE, CMD, SUITE, RECORDS = KIT14 + "/bsm_argv.py", KIT14 + "/bsm_tree.py", KIT14 + "/run_bsm_chain.cmd", KIT14 + "/bsm_suite.py", KIT14 + "/bsm_records.py"\nENV_OF = {CHK: "BSM_CHECKER_PATH", ARM: "BSM_ARM_RUN_PATH", RGF: "BSM_RECORDS_GATE_PATH", CHN: "BSM_CHAIN_PATH", ARGV: "BSM_ARGV_PATH", TREE: "BSM_TREE_PATH", CMD: "BSM_CHAIN_CMD_PATH", SUITE: "BSM_SUITE_PATH", RECORDS: "BSM_RECORDS_PATH"}\n')])
edre(M, r'def run\(chk_path.*?\n\n\ndef main\(\):', '''def run(tag, over=None, extra=None):
    """the whole test file with ``over`` = {target path: mutated copy} pointed at through the env vars of ENV_OF (the unmutated kit files otherwise)"""
    bt = f"{TMP}/bt_{tag}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    env.update({v: (over or {}).get(k, k) for k, v in ENV_OF.items()})
    if extra:
        env["BSM_EXTRA_KIT_FILE"] = extra
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT14 + "/test_bsm_gate.py", f"--basetemp={bt}"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = out[-1] if out else ""
    err = [ln for ln in r.stderr.splitlines() if ln.strip()][-3:]
    return r.returncode, summary, " | ".join(e.strip()[:160] for e in err)


KIT_LINE = 'KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\\\\\\\", "/")'


def _replace_scoped(m, old, new, name, target):
    """an anchor occurs once; or, in the checker, twice when the BS block (kept byte-identical to kit13's, so never mutated here) and the BSM block carry the same text: the later one, inside the BSM block, is mutated"""
    c = m.count(old)
    if c == 1:
        return m.replace(old, new)
    if target == CHK and c == 2:
        i = m.rindex(old)
        assert i > m.index("BSM: the checker pins of PREREG_L2_BSM"), f"{name}: the second occurrence is not inside the BSM block"
        return m[:i] + new + m[i + len(old):]
    raise AssertionError(f"{name}: pattern found {c} times: {old[:90]!r}")


def build(name):
    target, pairs = MUTANTS[name]
    if target == EXTRA:
        return target, pairs
    s0 = open(target, encoding="utf-8", newline="").read()
    nl = "\\r\\n" if "\\r\\n" in s0 else "\\n"
    m = s0.replace("\\r\\n", "\\n")
    for old, new in pairs:
        m = _replace_scoped(m, old, new, name, target)
    if m.count(KIT_LINE) == 1:                                           # a copy in another folder must still point at kit14 (records, shim paths, the go record)
        m = m.replace(KIT_LINE, f'KIT14 = "{KIT14}"')
    return target, (m.replace("\\n", nl) if nl == "\\r\\n" else m)


def one(name):
    target, text = build(name)
    p = f"{TMP}/{name}.{'cmd' if target == CMD else 'py'}"
    os.makedirs(TMP, exist_ok=True)
    open(p, "w", encoding="utf-8", newline="").write(text)
    rc, summ, err = run(name, None if target == EXTRA else {target: p}, p if target == EXTRA else None)
    red = rc == 1 and "failed" in summ
    verdict = "RED (as required)" if red else ("NO-SUMMARY (NOT counted as caught)" if not summ else "GREEN (NOT caught)" if rc == 0 else f"rc {rc} without a failure summary (NOT counted as caught)")
    return name, red, f"{name}: rc {rc} -> {verdict}  summary: {summ!r}  stderr tail: {err!r}"


def main():''')
ed(M, [('    rc, summ, err = run(CHK, ARM, "green")\n', '    rc, summ, err = run("green")\n')])

# ------------------------------------------------------------------------------------------------ the tree-identity test on stand-in trees with the module's constants patched, so every clause of the identity can be mutated
p = K + "test_bsm_gate.py"
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
s += '''

def test_bsm_tree_identity_on_stand_in_trees(tmp_path):                                                    # brief 2: tree_bsm == tree_bs except the trainer and the new test
    BT = _load("bsm_tree_t2", TREE_PATH)
    T, N = BT.TRAINER, BT.NEWTEST
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()

    def mk(name, files):
        for rel, txt in files.items():
            fp = tmp_path / name / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(txt)
        return str(tmp_path / name).replace("\\\\", "/")
    common = {"stack/x.py": "x", "taniteval/y.py": "y"}
    BT.full_shas = lambda: {T: sha("trainer v2"), N: sha("new test")}
    BT.TRAINER_BEFORE, BT.TRAINER_AFTER_PREFIX, BT.NEWTEST_PREFIX, BT.UNCHANGED, BT.SRC_MANIFEST_PREFIX = sha("trainer v1"), "", "", {}, ""
    BT.manifest = lambda root: ("1" if os.path.basename(root).startswith("src") else "2") * 64
    out = str(tmp_path / "o.json")
    src, dst = mk("src", {**common, T: "trainer v1"}), mk("dst", {**common, T: "trainer v2", N: "new test"})
    assert BT.main(src, dst, out) == 0 and json.load(open(out))["ok"] is True, "control: the exact two-file difference must read OK"
    cases = {
        "an_extra_changed_file": (src, mk("dst2", {**common, "stack/x.py": "changed", T: "trainer v2", N: "new test"})),
        "an_extra_new_file": (src, mk("dst5", {**common, T: "trainer v2", N: "new test", "stack/z.py": "z"})),
        "the_new_test_missing": (src, mk("dst4", {**common, T: "trainer v2"})),
        "a_wrong_trainer_in_dst": (src, mk("dst6", {**common, T: "trainer v3", N: "new test"})),
        "a_src_trainer_that_is_not_tree_bs_s": (mk("src3", {**common, T: "trainer v1 edited"}), dst),
        "a_file_only_in_src": (mk("src7", {**common, "stack/gone.py": "g", T: "trainer v1"}), dst),
        "the_trainer_unchanged": (mk("src8", {**common, T: "trainer v2"}), dst),
    }
    for k, (a, b) in cases.items():
        assert BT.main(a, b, out) == 1, f"tree identity case {k} read OK"
        assert json.load(open(out))["ok"] is False, k
'''
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)
