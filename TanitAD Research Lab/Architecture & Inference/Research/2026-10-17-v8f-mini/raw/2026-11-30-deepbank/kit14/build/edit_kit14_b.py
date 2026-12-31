"""edit_kit14_b.py -- hand edits on kit14/test_bsm_gate.py (run after edit_kit14_a.py): the gate tests re-targeted from the BS4 argv (T9 + six tokens, W 4.0) to the BSM argv (BS_sK + `--along-sup-code own`, W 1.0), the new
checks of the mask (code pin, G-DVB entry, along_sup_code_probe, 60-line tf rule, 15 GiB / 3-poll training gate, `RC n` exact, G-SUITE base = tree_bs, BS block byte-identical to kit13's) and the refusal tests
(a BS / BS4 argv under a BSM name; the chain bare under -I without a go). Every replacement is asserted to apply exactly once (or the stated count).
usage: edit_kit14_b.py [KIT_DIR]"""
import os, sys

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


T = "test_bsm_gate.py"
ed(T, [
    # ---- imports: bsm_argv / bsm_tree / the chain cmd are loaded by path so the mutant run can point them at a copy
    ('import bsm_argv as LA  # noqa: E402\n', ''),
    ('TREE_BSM = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"\n', 'TREE_BSM = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"\nTREE_BS = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"\nKIT13 = "F:/TanitAD-scratch/rollhist/deepbank/kit13"\n'),
    ('EXTRA_KIT_FILE = os.environ.get("BSM_EXTRA_KIT_FILE", "")         # the mutant run: one more kit file to scan for a go-record writer\n',
     'EXTRA_KIT_FILE = os.environ.get("BSM_EXTRA_KIT_FILE", "")         # the mutant run: one more kit file to scan for a go-record writer\nARGV_PATH = os.environ.get("BSM_ARGV_PATH", KIT14 + "/bsm_argv.py")\nTREE_PATH = os.environ.get("BSM_TREE_PATH", KIT14 + "/bsm_tree.py")\nCMD_PATH = os.environ.get("BSM_CHAIN_CMD_PATH", KIT14 + "/run_bsm_chain.cmd")\nSUITE_PATH = os.environ.get("BSM_SUITE_PATH", KIT14 + "/bsm_suite.py")\nRECORDS_PATH = os.environ.get("BSM_RECORDS_PATH", KIT14 + "/bsm_records.py")\n'),
    ('    spec.loader.exec_module(m)\n    return m\n\n\n@pytest.fixture(scope="module")\ndef ck():', '    spec.loader.exec_module(m)\n    return m\n\n\nLA = _load("la_bsm_argv", ARGV_PATH)\n\n\n@pytest.fixture(scope="module")\ndef ck():'),
    # ---- the selfcheck fixture: the mask's lever and probe
    ('    sc["levers"]["along_sup"] = {"w_along_sup": 1.0, "along_sup_windows": "swap"}\n    sc["along_head_probe"]',
     '    sc["levers"]["along_sup"] = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}\n    sc["along_sup_code_probe"] = {"p_gt": 0.5, "n_labelled": 18, "n_own_rows": 21, "n_label_rows": 9, "max_abs_term_diff": 2e-8, "tol": 1e-6}\n    sc["along_head_probe"]'),
    # ---- the rendered argv: BS_sK + two tokens
    ('''        assert LA.verify_one(arm, t) == [] and t[-6:] == ["--along-head", "on", "--w-along-sup", "1.0", "--along-sup-windows", "swap"]
        d = [(i, x) for i, (x, y) in enumerate(zip(t, argv_of(f"T9_s{arm[-1]}"))) if x != y]
        assert d == [(7, LA.out_path(arm))]''',
     '''        assert LA.verify_one(arm, t) == [] and t[-8:] == ["--along-head", "on", "--w-along-sup", "1.0", "--along-sup-windows", "swap", "--along-sup-code", "own"]
        bs = argv_of(f"BS_s{arm[-1]}")
        d = [(i, x) for i, (x, y) in enumerate(zip(t, bs)) if x != y]
        assert d == [(7, LA.out_path(arm))] and len(t) == len(bs) + 2 and t[len(bs):] == ["--along-sup-code", "own"]'''),
    # ---- C-ARGV mutants
    ('"w_is_bs": setf(t, "--w-along-sup", "1.0"), ', '"w_is_bs4": setf(t, "--w-along-sup", "4.0"), "code_missing": drop(t, "--along-sup-code"), "code_any": setf(t, "--along-sup-code", "any"), "code_case": setf(t, "--along-sup-code", "Own"), "code_twice": t + ["--along-sup-code", "own"], '),
    ('            "pair_has_windows": w["pair"] + ["--along-sup-windows", "swap"]}', '            "pair_has_windows": w["pair"] + ["--along-sup-windows", "swap"], "pair_has_code": w["pair"] + ["--along-sup-code", "own"], "pair_is_bs": argv_of("BS_s0")}'),
    ('    for f in ("--along-head", "--w-along-sup", "--along-sup-windows"):\n        assert ck.l3_pair_problems(drop(w["toks"], f)', '    for f in ("--along-head", "--w-along-sup", "--along-sup-windows", "--along-sup-code"):\n        assert ck.l3_pair_problems(drop(w["toks"], f)'),
    # ---- C-BSM-PINS argv
    ('    for wv in ("0.0", "-1.0", "nan", "0.5", "1.0", "4", "2.0"):                  # 1.0 = B-s\'s own weight under the BSM name\n', '    for wv in ("0.0", "-1.0", "nan", "0.5", "4", "4.0", "2.0"):                  # 4.0 = BS4\'s weight under the BSM name; 1.0 is the arm\'s own\n'),
    ('    assert pins(w, toks=drop(t, "--w-along-sup")) and pins(w, toks=drop(t, "--along-sup-windows")), "a flag at its default (absent) was not refused"\n',
     '    assert pins(w, toks=drop(t, "--w-along-sup")) and pins(w, toks=drop(t, "--along-sup-windows")), "a flag at its default (absent) was not refused"\n    assert pins(w, toks=drop(t, "--along-sup-code")), "B-s\'s argv under the BSM name (the mask at its default) was not refused"\n    for cv in ("any", "Own", "label", "", "own own"):\n        assert pins(w, toks=setf(t, "--along-sup-code", cv)), cv\n'),
    ('    for dup in (t + ["--w-along-sup", "1.0"], t + ["--along-sup-windows", "swap"]):', '    for dup in (t + ["--w-along-sup", "1.0"], t + ["--along-sup-windows", "swap"], t + ["--along-sup-code", "own"]):'),
    ('    assert set(ck.BSM_TREE_PINS) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py"}\n',
     '    assert set(ck.BSM_TREE_PINS) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/tests/test_v8f_along_sup.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py"}\n'),
    ('    assert pins(w, root=TREE_L2B), "tree_l2b as the root (the B-hd / L2B trainer under the BSM name) was not refused"\n', '    assert pins(w, root=TREE_L2B), "tree_l2b as the root (the B-hd / L2B trainer under the BSM name) was not refused"\n    assert pins(w, root=TREE_BS), "tree_bs as the root (B-s\'s trainer, no mask, under the BSM name) was not refused"\n'),
    # ---- the selfcheck: the lever's third key and the trainer's own probe
    ('        "along_sup_extra_key": lambda s: s["levers"]["along_sup"].update(x=1),',
     '        "code_lever_missing": lambda s: s["levers"]["along_sup"].pop("along_sup_code"), "code_lever_any": lambda s: s["levers"]["along_sup"].update(along_sup_code="any"), "code_probe_missing": lambda s: s.pop("along_sup_code_probe"),\n        "code_probe_no_own_rows": lambda s: s["along_sup_code_probe"].update(n_own_rows=0), "code_probe_no_label_rows": lambda s: s["along_sup_code_probe"].update(n_label_rows=0),\n        "code_probe_term_diff_over_tol": lambda s: s["along_sup_code_probe"].update(max_abs_term_diff=1e-5), "code_probe_tol_loose": lambda s: s["along_sup_code_probe"].update(tol=1e-3), "code_probe_n_labelled_zero": lambda s: s["along_sup_code_probe"].update(n_labelled=0),\n        "along_sup_extra_key": lambda s: s["levers"]["along_sup"].update(x=1),'),
    ('    for key, val in (("w_along_sup", 0.5), ("w_along_sup", 0.0), ("along_sup_windows", "all")):', '    for key, val in (("w_along_sup", 0.5), ("w_along_sup", 0.0), ("along_sup_windows", "all"), ("along_sup_code", "any")):'),
    ('    assert pins(w, sc=good_sc(), toks=setf(w["toks"], "--w-along-sup", "0.5")), "an argv value that differs from the built one was not refused"\n',
     '    assert pins(w, sc=good_sc(), toks=setf(w["toks"], "--w-along-sup", "0.5")), "an argv value that differs from the built one was not refused"\n    sc = good_sc()\n    sc["levers"]["along_sup"].pop("along_sup_code")\n    assert any("G-DVB" in x for x in pins(w, sc=sc)), "a built run that reports no along_sup_code was not a G-DVB failure"\n'),
    # ---- the run record: summary lever with the code, 60 log lines with along_sup_tf
    ('"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}},\n            "selfcheck"', '"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}},\n            "selfcheck"'),
    ('_GOOD_LOG = [{"step": 50, "along_sup": 1.4, "along_sup_n": 20}, {"step": 100, "along_sup": 1.1, "along_sup_n": 25}]\n',
     '_GOOD_LOG = [{"step": 50 * (i + 1), "along_sup": 1.4 - 0.001 * i, "along_sup_n": 20, "along_sup_tf": 4 + (i % 3)} for i in range(60)]          # PREREG_L2_BSM C3: 60 lines, along_sup_tf > 0 on >= 50\n'),
    ('("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "all"}})):', '("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "all", "along_sup_code": "own"}}), ("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}),\n                 ("levers", {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "any"}}), ("levers", {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "swap", "along_sup_code": "own"}})):'),
    ('("n_zero_everywhere", [{"step": 50, "along_sup": 1.4, "along_sup_n": 0}]),', '("n_zero_everywhere", [{"step": 50, "along_sup": 1.4, "along_sup_n": 0}]), ("tf_zero_everywhere", [{**r, "along_sup_tf": 0} for r in _GOOD_LOG]), ("tf_key_absent", [{k: v for k, v in r.items() if k != "along_sup_tf"} for r in _GOOD_LOG]),\n                     ("tf_positive_on_49_of_60", [{**r, "along_sup_tf": (0 if i < 11 else 3) if i != 59 else 0} for i, r in enumerate(_GOOD_LOG)]), ("fifty_nine_lines", _GOOD_LOG[:59]), ("sixty_one_lines", _GOOD_LOG + [{**_GOOD_LOG[-1], "step": 3050}]),\n                     ("tf_negative", [{**r, "along_sup_tf": -1} for r in _GOOD_LOG]), ("tf_nan", [{**r, "along_sup_tf": float("nan")} for r in _GOOD_LOG]),'),
    # ---- the records gate
    ('    msha = "b9ea2046" + "0" * 56\n', '    msha = "bf35fe0f" + "0" * 56\n'),
    ('"written_by": "bsm_suite.py compare", "new_along_sup_tests": {"n": 11, "n_pass": 11}},', '"written_by": "bsm_suite.py compare", "new_along_sup_code_tests": {"n": 12, "n_pass": 12}, "old_along_sup_tests": {"n": 11, "n_pass": 11}},'),
    ('    assert RG.problems(d, msha="c81acc5a" + msha[8:], tree_ok=None, go_checks=False), "tree_l2b\'s manifest c81acc5a... (kit10\'s records) was not refused"\n', '    assert RG.problems(d, msha="b9ea2046" + msha[8:], tree_ok=None, go_checks=False), "tree_bs\'s manifest b9ea2046... (the B-s records) was not refused"\n'),
    ('{"written_by": "hand"}, {"new_along_sup_tests": {"n": 11, "n_pass": 10}}):', '{"written_by": "hand"}, {"new_along_sup_code_tests": {"n": 12, "n_pass": 11}}, {"new_along_sup_code_tests": {"n": 11, "n_pass": 11}}, {"old_along_sup_tests": {"n": 11, "n_pass": 10}}):'),
    ('    assert RG.REC == KIT14 + "/records" and RG.TREE == TREE_BSM\n    r = json.load(open(f"{KIT14}/records/TREE_OK_BSM.json"))\n    assert RG.problems(msha=r["manifest_sha256"], tree_ok=None, go_checks=False) == [], "kit14\'s records do not name the tree_bsm manifest"\n',
     '    assert RG.REC == KIT14 + "/records" and RG.TREE == TREE_BSM\n    r = json.load(open(f"{KIT14}/records/TREE_OK_BSM.json"))\n    have = all(os.path.isfile(f"{RG.REC}/{fn}") for fn in RG.FILES.values())\n    bad_rec = RG.problems(msha=r["manifest_sha256"], tree_ok=None, go_checks=False)\n    if have:\n        assert bad_rec == [], "kit14\'s records do not name the tree_bsm manifest"\n    else:\n        assert any("no record" in x for x in bad_rec), "records still to be produced (G-SUITE / G-EVAL / G-CKPT): the gate must refuse"      # PENDING until the checks driver has written them\n'),
    # ---- the tree record
    ('r["manifest_sha256"].startswith("b9ea2046") and r["src_manifest_sha256"].startswith("c81acc5a")', 'r["manifest_sha256"].startswith("bf35fe0f") and r["src_manifest_sha256"].startswith("b9ea2046")'),
    ('    assert r["src"].endswith("/tree_l2b") and r["dst"].endswith("/tree_bsm") and r["only_in_dst"] == ["stack/tests/test_v8f_along_sup.py"] and r["only_in_src"] == []\n    assert r["code_file_sha256"]["stack/scripts/v8f_mini_train.py"].startswith("53c953b9") and r["code_file_sha256"]["stack/tests/test_v8f_along_sup.py"].startswith("9be49cfa")',
     '    assert r["src"].endswith("/tree_bs") and r["dst"].endswith("/tree_bsm") and r["only_in_dst"] == ["stack/tests/test_v8f_along_sup_code.py"] and r["only_in_src"] == []\n    assert r["code_file_sha256"]["stack/scripts/v8f_mini_train.py"].startswith("bc3376ac") and r["code_file_sha256"]["stack/tests/test_v8f_along_sup_code.py"].startswith("0e92a13f") and r["src_trainer_sha256"].startswith("53c953b9")'),
    ('    import bsm_tree as BT\n    for name in ("a", "b"):\n        for rel in ("stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup.py", "stack/x.py", "taniteval/y.py"):',
     '    BT = _load("bsm_tree_t", TREE_PATH)\n    for name in ("a", "b"):\n        for rel in ("stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/x.py", "taniteval/y.py"):'),
    ('    assert set(w) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup.py", "stack/x.py", "taniteval/y.py"}', '    assert set(w) == {"stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup_code.py", "stack/x.py", "taniteval/y.py"}'),
    ('    r = subprocess.run([PY, "-I", f"{KIT14}/bsm_tree.py", TREE_L2B, TREE_BSM, out]', '    r = subprocess.run([PY, "-I", TREE_PATH, TREE_BS, TREE_BSM, out]'),
    # ---- the chain's go record (PI_GO_BSM.json's own schema) and plan
    ('    assert CH.GO_PATH == KIT14 + "/records/PI_GO_BSM.json" and CH.DONE.endswith("/done_bsm") and CH.LOGS.endswith("/bsm_logs")\n',
     '    assert CH.GO_PATH == "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json" and CH.DONE == "C:/Users/Admin/deepbank/done_bsm" and CH.LOGS == "C:/Users/Admin/deepbank/bsm_logs"\n    assert "15.0, polls=3" in src and src.count("polls=polls") == 1 and "def wait_commit(name, need, max_s=24 * 3600, polls=2):" in src, "the training steps start only with free commit >= 15 GiB on 3 polls"\n'),
    ('    assert not os.path.exists(KIT14 + "/records/PI_GO_BSM.json") or json.load(open(KIT14 + "/records/PI_GO_BSM.json")).get("written_by") == "MM", "a go record not written by the MM"\n',
     '    assert not os.path.exists(KIT14 + "/records/PI_GO_BSM.json"), "a go record inside the kit: the MM\'s go record lives in next_recov/bsm/records only"\n'),
    ('    assert "32 replacements" in r.stdout\n', '    assert " replacements; sha256 " in r.stdout\n'),
    ('    src = open(KIT14 + "/patch_checker_bsm.py", encoding="utf-8").read().replace(\'DST = KIT14 + "/dscale10k_check_bsm.py"\', f\'DST = {out!r} + "/x.py"\')\n    p = out + "/p.py"\n    open(p, "w", encoding="utf-8").write(src)\n    r = subprocess.run([PY, "-I", p], capture_output=True, text=True)\n',
     '    r = subprocess.run([PY, "-I", KIT14 + "/patch_checker_bsm.py", out + "/x.py"], capture_output=True, text=True)\n'),
    # ---- N09 / A16 re-targeted: 1.0 is the arm's own weight
    ('    for w in (0.0, 0.5, 1.0, float(ck.BSM_W) + 1.0, float("nan"), True, None, str(ck.BSM_W)):', '    for w in (0.0, 0.5, 4.0, float(ck.BSM_W) + 1.0, float("nan"), True, None, str(ck.BSM_W)):'),
    ('    summ = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}\n    bad = ar.along_sup_problems(summ, str(log), 1.0, "swap")', '    summ = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}}}\n    bad = ar.along_sup_problems(summ, str(log), 1.0, "swap", "own")'),
    ('{"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": k_other}}}', '{"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": k_other, "along_sup_code": "own"}}}'),
    ('    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K}}}) == []\n\n\ndef test_mm13_cleanup', '    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}}) == []\n\n\ndef test_mm13_cleanup'),
    ('        bad = ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": w, "along_sup_windows": ck.BSM_K}}})', '        bad = ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": w, "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}})'),
    ('    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K}}}) == []\n\n\ndef test_mm_asup_zero', '    assert ck.bsm_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BSM_W), "along_sup_windows": ck.BSM_K, "along_sup_code": "own"}}}) == []\n\n\ndef test_mm_asup_zero'),
])

# ---- the go-record segments: PI_GO_BSM.json's own schema (the records gate compares it with the rendered argv; the chain validates it)
ed(T, [
    ('    goodgo = {"record": "PI_GO_BSM", "arms": ["BSM_s0", "BSM_s1"], "steps": 3000, "w_along_sup": 1.0, "along_sup_windows": "swap", "granted_by": "PI", "granted_utc": "2026-12-09T08:00:00Z", "written_by": "MM", "scope": "x"}\n',
     '    goodgo = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "x", "prereg": "next_recov/l2/PREREG_L2_BSM.md",\n              "prereg_sha256": hashlib.sha256(open(RG.PREREG_MD, "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own", "scope": "x"}\n'),
    ('                 "windows_other": {"along_sup_windows": "all"}, "windows_missing": {"along_sup_windows": None}}.items():\n        json.dump({**goodgo, **m}, open(go, "w"))\n        assert RG.go_argv_problems(str(go), str(ad)), f"go record mutant {k} was accepted"\n',
     '                 "windows_other": {"along_sup_windows": "all"}, "windows_missing": {"along_sup_windows": None}, "code_any": {"along_sup_code": "any"}, "code_missing": {"along_sup_code": None}, "prereg_sha_other": {"prereg_sha256": "0" * 64}}.items():\n        json.dump({**goodgo, **m}, open(go, "w"))\n        assert RG.go_argv_problems(str(go), str(ad)), f"go record mutant {k} was accepted"\n'),
    ('    json.dump({**goodgo, "w_along_sup": 0.5}, open(go, "w"))\n    for arm in LA.ARMS:                                                                      # option 2 of the card / another weight is fine when the rendered argv says the same\n        json.dump({"argv": LA.render(arm, w="0.5")}, open(ad / f"argv_{arm}.json", "w"))\n    assert RG.go_argv_problems(str(go), str(ad)) == []\n    json.dump({"argv": LA.render("BSM_s1")}, open(ad / "argv_BSM_s1.json", "w"))\n    assert RG.go_argv_problems(str(go), str(ad)), "one arm\'s argv differing from the go record was not refused"\n',
     '    json.dump(goodgo, open(go, "w"))\n    t1 = LA.render("BSM_s1")\n    json.dump({"argv": setf(t1, "--along-sup-windows", "all")}, open(ad / "argv_BSM_s1.json", "w"))\n    assert RG.go_argv_problems(str(go), str(ad)), "one arm\'s argv differing from the go record was not refused"\n    json.dump({"argv": drop(t1, "--along-sup-code")}, open(ad / "argv_BSM_s1.json", "w"))\n    assert RG.go_argv_problems(str(go), str(ad)), "an arm\'s argv without --along-sup-code was not refused"\n    json.dump({"argv": setf(t1, "--along-sup-code", "any")}, open(ad / "argv_BSM_s1.json", "w"))\n    assert RG.go_argv_problems(str(go), str(ad)), "an arm\'s argv with --along-sup-code any was not refused"\n'),
])
s = open(K + T, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
i = s.index("def test_go_record_validation(tmp_path):")
j = s.index("def test_chain_plan_and_go_check_first():")
new_go = '''def test_go_record_validation(tmp_path):
    CH = _load("run_bsm_chain_t", CHAIN_PATH)
    prereg = CH.PREREG_MD
    good = {"go": "Yes, build and run", "date_utc": "2026-12-19", "card": "next_recov/PI_CARD_CODE_AFTER.md", "option": 1, "asked": "Should I build and run the supervision-mask training arm?",
            "prereg": "next_recov/l2/PREREG_L2_BSM.md", "prereg_sha256": hashlib.sha256(open(prereg, "rb").read()).hexdigest(), "arms": ["BSM_s0", "BSM_s1"], "w_along_sup": 1.0,
            "along_sup_windows": "swap", "along_sup_code": "own", "scope": "build the mechanism and launch kit, then train the two arms on the dev box GPU and run the CPU read; nothing else"}
    p = str(tmp_path / "go.json")
    json.dump(good, open(p, "w"))
    assert CH.go_problems(p) == []
    assert CH.go_problems(str(tmp_path / "absent.json"))
    open(p, "w").write("not json")
    assert CH.go_problems(p)
    muts = {"arms_one": {"arms": ["BSM_s0"]}, "arms_other": {"arms": ["BSM_s0", "T9_s1"]}, "arms_reversed": {"arms": ["BSM_s1", "BSM_s0"]}, "arms_bs4": {"arms": ["BS4_s0", "BS4_s1"]}, "bad_date": {"date_utc": "yesterday"},
            "future": {"date_utc": "2099-01-01"}, "empty_scope": {"scope": " "}, "extra_key": {"x": 1}, "w_zero": {"w_along_sup": 0.0}, "w_negative": {"w_along_sup": -1.0}, "w_nan": {"w_along_sup": float("nan")},
            "w_four": {"w_along_sup": 4.0}, "w_string": {"w_along_sup": "1.0"}, "w_bool": {"w_along_sup": True}, "windows_all": {"along_sup_windows": "all"}, "windows_none": {"along_sup_windows": "none"}, "windows_missing": {"along_sup_windows": None},
            "code_any": {"along_sup_code": "any"}, "code_none": {"along_sup_code": None}, "code_case": {"along_sup_code": "Own"}, "prereg_path": {"prereg": "next_recov/l2/PREREG_L2_BS4.md"},
            "prereg_sha_other": {"prereg_sha256": "0" * 64}, "prereg_sha_missing": {"prereg_sha256": None}, "go_empty": {"go": ""}, "option_none": {"option": None}, "card_empty": {"card": ""}}
    for k, m in muts.items():
        json.dump({**good, **m}, open(p, "w"))
        assert CH.go_problems(p), f"go-record mutant {k} was accepted"
    for key in ("scope", "w_along_sup", "along_sup_windows", "along_sup_code", "prereg_sha256", "arms", "go", "date_utc"):
        json.dump({k: v for k, v in good.items() if k != key}, open(p, "w"))
        assert CH.go_problems(p), f"a go record without {key} was accepted"
    json.dump(good, open(p, "w"))
    other = tmp_path / "other_prereg.md"
    other.write_text("an edited prereg\\n", encoding="utf-8")
    assert CH.go_problems(p, prereg=str(other)), "a go record whose prereg_sha256 is not the prereg's was accepted"


'''
s = s[:i] + new_go + s[j:]
# ---- the new tests (items 1-10 of the brief)
s += '''

# ------------------------------------------------------------------------------------------------ kit14: one test per change of the BSM arm (brief items 1-10)
def _block(text, head):
    i = text.index(head)
    j = text.index("\\nT6_TICKS = [1, 2, 3]\\n", i)
    return text[i:j + 1]


def test_bs_bhd_l2b_t9_blocks_are_byte_identical_to_kit13s():                                              # brief 3: the other kinds' blocks stay byte-identical
    a = open(KIT13 + "/dscale10k_check_bs.py", encoding="utf-8", newline="").read()
    b = open(CHECKER_PATH, encoding="utf-8", newline="").read()
    bs_head = "# ------------------------------------------------------------------------------------------------ BS: the checker pins of PREREG_L2_BS4"
    assert _block(a, bs_head) in b, "the BS / BS4 block of kit13's checker is not in kit14's, byte for byte"
    heads = ["RECOV_V1 (T7): the checker pins", "SPEEDDB (T8): the checker pins", "DOSE (T9): the checker pins", "L2B: the checker pins of PREREG_L2_B", "BHD: the checker pins of PREREG_L2_BHD"]
    for h in heads:
        i = a.index(h)
        i = a.rindex("# ------", 0, i)
        j = a.index("# ------", i + 10)
        assert a[i:j] in b, f"the block {h!r} of kit13's checker is not in kit14's, byte for byte"
    assert b.count("BSM: the checker pins of PREREG_L2_BSM") == 1


def test_bsm_g_dvb_flag_without_an_entry_is_refused(ck, world):                                          # brief 3 (the checker itself refuses a flag without its G-DVB entry)
    assert ck.bsm_dvb_table_problems() == []
    for drop_flag in ("--along-sup-code", "--w-along-sup", "--along-sup-windows"):
        table = tuple(t for t in ck.BSM_DVB_FLAGS if t[0] != drop_flag)
        r = ck.bsm_dvb_table_problems(table=table)
        assert r and any(drop_flag in x for x in r), (drop_flag, r)
    assert ck.bsm_dvb_table_problems(new_flags=ck.BSM_NEW_FLAGS + ("--another-new-flag",)), "a new flag with no G-DVB entry was not refused"
    saved = ck.BSM_DVB_FLAGS
    try:
        ck.BSM_DVB_FLAGS = tuple(t for t in saved if t[0] != "--along-sup-code")                          # the argv names the flag, the G-DVB entry is removed: the checker must FAIL
        bad = ck.bsm_dvb_problems(ck.parse_argv(world["toks"]), world["sc"])
        assert any("--along-sup-code" in x and "no read-back entry" in x for x in bad), bad
        assert pins(world), "pins must read the removed entry as a failure"
    except AssertionError:
        raise
    finally:
        ck.BSM_DVB_FLAGS = saved
    assert ck.bsm_dvb_problems(ck.parse_argv(world["toks"]), world["sc"]) == []


def test_bsm_code_probe_is_required_with_both_kinds_of_row(ck):                                        # brief 4
    sc = good_sc()
    assert ck.bsm_code_probe_problems(sc) == [] and ck.bsm_selfcheck_problems(sc) == []
    for edit in ({"n_own_rows": 0}, {"n_label_rows": 0}, {"n_own_rows": None}, {"n_label_rows": True}, {"n_labelled": 0}, {"tol": 1e-3}, {"max_abs_term_diff": 1e-5}, {"p_gt": 1.0}, {"p_gt": None}):
        s = good_sc()
        s["along_sup_code_probe"].update(edit)
        bad = ck.bsm_code_probe_problems(s)
        assert bad and any("along_sup_code_probe" in x for x in bad), (edit, bad)
        assert ck.bsm_selfcheck_problems(s), edit
    s = good_sc()
    s.pop("along_sup_code_probe")
    assert any("has no along_sup_code_probe" in x for x in ck.bsm_code_probe_problems(s)) and ck.bsm_selfcheck_problems(s)
    s = good_sc()
    s["along_sup_code_probe"]["n_own_rows"] = 0
    assert any("n_own_rows reads 0" in x for x in ck.bsm_code_probe_problems(s)), "the n_own_rows bar is its own check"
    s = good_sc()
    s["along_sup_code_probe"]["n_label_rows"] = 0
    assert any("n_label_rows reads 0" in x for x in ck.bsm_code_probe_problems(s)), "the n_label_rows bar is its own check"


def test_a_bs_or_bs4_argv_under_a_bsm_name_is_refused(ck, l3chk):                                          # brief 10
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(0, L3)
    pair = argv_of("T9_s0")
    bs = argv_of("BS_s0")
    bs_under = setf(bs, "--out", LA.out_path("BSM_s0"))                                                    # B-s's own argv, only the name moved: the mask at its default
    bs4 = json.load(open(KIT13 + "/records/arms/argv_BS4_s0.json"))["argv"]
    bs4_under = setf(bs4, "--out", LA.out_path("BSM_s0"))
    for nm, toks in (("BS", bs_under), ("BS4", bs4_under)):
        assert LA.verify_one("BSM_s0", toks), nm
        assert ck.rh_argv_problems(base, tmpl, toks, "BSM_s0", "causal_g1x"), nm
        assert ck.bsm_pair_problems(toks, pair, "BSM_s0", "causal_g1x"), nm
        assert ck.bsm_argv_pins(ck.parse_argv(toks), 0), nm
        assert pins({"ck": ck, "toks": toks, "pair": pair, "sc": good_sc(), "c5": good_c5(), "asup": good_asup()}), nm
    assert LA.verify_one("BSM_s0", LA.render("BSM_s0")) == []
    for arm in ("BS_s0", "BS4_s0"):
        assert LA.verify_one(arm, LA.render("BSM_s0")), f"{arm} is not a BSM arm"


def test_bsm_arm_run_tf_rule_and_code_lever_are_their_own_checks(AR, tmp_path):                           # brief 5
    log = tmp_path / "train_log.jsonl"
    good = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}}}
    _write_log(str(log), _GOOD_LOG)
    assert AR.along_sup_problems(good, str(log), 1.0, "swap", "own") == []
    bad = AR.along_sup_problems({"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}, str(log), 1.0, "swap", "own")
    assert any("summary levers.along_sup reads" in x for x in bad), bad
    bad = AR.along_sup_problems(good, str(log), 1.0, "swap", "any")
    assert any("--along-sup-code reads" in x for x in bad), bad
    for n_pos, ok in ((60, True), (50, True), (49, False), (0, False)):
        rows = [{**r, "along_sup_tf": (3 if i < n_pos else 0)} for i, r in enumerate(_GOOD_LOG)]
        _write_log(str(log), rows)
        bad = AR.along_sup_problems(good, str(log), 1.0, "swap", "own")
        assert (bad == []) == ok, (n_pos, bad)
        assert ok or any("along_sup_tf" in x for x in bad), (n_pos, bad)
    _write_log(str(log), _GOOD_LOG[:59])
    assert any("step lines" in x for x in AR.along_sup_problems(good, str(log), 1.0, "swap", "own"))


def test_bsm_suite_compares_with_tree_bs_own_result_and_keeps_its_floors():                            # brief 6
    S = _load("bsm_suite_t", SUITE_PATH)
    assert S.BASE_JUNIT == "F:/TanitAD-scratch/rollhist/deepbank/bs_suite/new" and S.TREES == {"new": TREE_BSM, "base": TREE_BS}
    assert S.OUT == "F:/TanitAD-scratch/rollhist/deepbank/bsm_suite" and S.TMP == "C:/Users/Admin/deepbank/bsm_suite_tmp" and S.NEED_GIB >= 14.0 and S.NEED_F_GB >= 3.0
    base = {"tests.a::t1": "pass", "tests.a::t2": "pass", "tests.b::t3": "fail"}
    assert S.compare_maps(base, dict(base, **{"tests.new::n1": "pass"}))["regressions"] == []
    assert S.compare_maps(base, dict(base, **{"tests.a::t2": "fail"}))["regressions"] == ["tests.a::t2"]
    assert S.compare_maps(base, {k: v for k, v in base.items() if k != "tests.a::t1"})["missing_in_new"] == ["tests.a::t1"]
    assert S.compare_maps(base, dict(base, **{"tests.new::n1": "error"}))["new_test_failures"] == ["tests.new::n1"]
    src = open(SUITE_PATH, encoding="utf-8").read()
    assert 'startswith("tests.test_v8f_along_sup_code::")' in src and "!= 12" in src and 'startswith("b9ea2046")' in src and '"bsm_suite.py compare"' in src


def test_bsm_records_use_the_code_flag_and_strip_it_for_the_resume_smoke():                            # brief 7
    src = open(RECORDS_PATH, encoding="utf-8").read()
    assert src.count('argv[-2:] == ["--along-sup-code", "own"]') == 1 and src.count('base[-2:] == ["--along-sup-code", "own"]') == 1
    assert '"--w-along-sup", "--along-sup-windows", "--along-sup-code"):' in src, "the resume smoke (lever off, no DAgger flags) must not keep the mask flag: own with W 0 is refused by the trainer"
    assert 'TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"' in src
    for arm in LA.ARMS:
        t = json.load(open(f"{KIT14}/records/arms/argv_{arm}.json"))["argv"]
        assert t[-2:] == ["--along-sup-code", "own"] and LA.verify_one(arm, t) == []


def test_chain_cmd_rc_is_exactly_rc_n_and_the_paths_are_bsm_s():                                         # brief 8
    t = open(CMD_PATH, encoding="utf-8", errors="replace").read()
    assert "echo RC %ERRORLEVEL%> C:\\\\Users\\\\Admin\\\\deepbank\\\\bsm_chain.rc" in t, "the rc file must read exactly `RC <n>` (a space before > adds a trailing blank)"
    assert "bsm_chain.out" in t and "run_bsm_chain.py" in t and "kit14" in t and "bs4" not in t and "bs_chain" not in t
    CH = _load("run_bsm_chain_cmd", CHAIN_PATH)
    assert CH.ARMS == ("BSM_s0", "BSM_s1") and CH.DONE.endswith("/done_bsm") and CH.LOGS.endswith("/bsm_logs") and all(p.startswith("C:/Users/Admin/deepbank/bsm_") for p in CH.OWN_TEMP)
    src = open(CHAIN_PATH, encoding="utf-8").read()
    assert 'assert p.startswith(R + "/bsm_"), p' in src and "/bs_\\"" not in src
    for need in ("own-attempt log bytes", ):
        pass
    assert "oom_logs=(f\\"{L3}/runs/{arm}/train.log\\",), before_retry=lambda arm=arm: set_aside_dead_train(arm)" in src and "f.seek(_S0.get(log, 0))" in src


def test_chain_training_steps_wait_for_15_gib_on_three_polls(monkeypatch):                               # brief 8
    CH = _load("run_bsm_chain_polls", CHAIN_PATH)
    seq = iter([20.0, 20.0, 10.0, 20.0, 20.0, 20.0])
    monkeypatch.setattr(CH, "free_commit_gib", lambda: next(seq))
    monkeypatch.setattr(CH.time, "sleep", lambda s: None)
    CH.wait_commit("t", 15.0, polls=3)
    assert next(seq, None) is None, "three consecutive readings >= 15 are needed; a dip to 10 restarts the count"
    seq2 = iter([8.0, 9.0, 20.0, 20.0])
    monkeypatch.setattr(CH, "free_commit_gib", lambda: next(seq2))
    CH.wait_commit("t", 8.0, polls=2)


def test_the_chain_bare_under_dash_I_without_a_go_refuses_and_runs_no_step_in_the_real_chain_wrapper(tmp_path):    # brief 10 (never the real chain)
    test_run_bsm_chain_under_dash_I_refuses_without_a_go_and_runs_no_step(tmp_path)
'''
open(K + T, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)

# ---- two corrections found by the first direct run of the light tests (tmp/minirun.py)
ed(T, [
    ('f in ("run_bsm_chain.py", "patch_checker_bsm.py", "bsm_records_gate.py"), f"{f} mentions the go record"', 'f in ("run_bsm_chain.py", "patch_checker_bsm.py", "bsm_records_gate.py", "prelaunch_bsm.py"), f"{f} mentions the go record"      # prelaunch_bsm.py only READS it'),
    ('for x in ("/bsm_test_bt", "/done_bsm", "/lever3")), pre', 'for x in ("/bs_test_bt", "/done_bsm", "/lever3")), pre'),
])
