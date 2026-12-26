"""edit_kit14_a.py -- hand edits on the generated kit14 (run after mk_kit14.py): the chain (go record schema of PI_GO_BSM, 3-poll 15 GiB training gate, `RC 0` exact), the arm runner (C3 + the along_sup_tf and along_sup_code rules),
the records gate, the G-SUITE runner (base = tree_bs's own result, new = tree_bsm), the commit string, the evidence and records ports. Every replacement is asserted to apply exactly once (or the stated count).
usage: edit_kit14_a.py [KIT_DIR]   (default F:/TanitAD-scratch/rollhist/deepbank/kit14)"""
import os, re, sys

K = (sys.argv[1] if len(sys.argv) > 1 else "F:/TanitAD-scratch/rollhist/deepbank/kit14").replace("\\", "/") + "/"


def ed(f, pairs):
    p = K + f
    s = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    s = s.replace("\r\n", "\n")
    for a, b, *c in pairs:
        n = c[0] if c else 1
        assert s.count(a) == n, (f, s.count(a), n, a[:100])
        s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)


def edre(f, pat, new, flags=re.S):
    p = K + f
    s = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    s = s.replace("\r\n", "\n")
    m = re.search(pat, s, flags)
    assert m and len(re.findall(pat, s, flags)) == 1, (f, pat[:80])
    s = s[:m.start()] + new + s[m.end():]
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl) if nl == "\r\n" else s)


# ------------------------------------------------------------------------------------------------ the chain
edre("run_bsm_chain.py", r'^""".*?"""\nimport ctypes', '''"""run_bsm_chain.py -- the BSM chain on the dev box (PREREG_L2_BSM: BSM_s0 then BSM_s1, 3,000 steps each; BS_sK's argv of record with exactly --out changed and `--along-sup-code own` appended). Port of kit13/run_bs_chain.py.
REFUSES TO START (rc 3, nothing created, nothing run, no lock taken) unless next_recov/bsm/records/PI_GO_BSM.json exists and is valid (the PI's go: arms, W 1.0, windows swap, code own, the prereg path and its sha256) and
next_recov/l2/PREREG_L2_BSM.md exists with its sha256 equal to PREREG_L2_BSM.sha256. The go record is written ONLY by the Master Mind after the PI's go; no kit tool writes it.
Steps (each writes C:/Users/Admin/deepbank/done_bsm/<step>.done; a relaunch skips finished steps; the chain stops at the first failure; the .cmd writes exactly `RC <n>` to C:/Users/Admin/deepbank/bsm_chain.rc, the log is bsm_chain.out):
  1  tree_identity       bsm_tree.py: tree_bsm == tree_bs blob by blob except the patched trainer and the new test_v8f_along_sup_code.py (records/TREE_OK_BSM.json)
  2  argv_render, argv_verify   runs/BSM_sK/argv.json = BS_sK's argv of record with exactly --out and `--along-sup-code own` appended (bsm_argv.py render --w W --k K), verified token by token (any other differing token = refuse)
  3  test_bsm_gate, t7/t8/t9/l2b/bhd_gate_on_bsm_checker, bsm_mutants   whole-file tests (the BS / BHD / L2B / T9 blocks of the checker byte-identical to kit13's), the older gate tests run against the BSM checker, the BSM mutants (all must go RED, control green)
  4  records_gate       G-SUITE / G-EVAL / G-CKPT records (kit14/records/*_bsm.json, read in place) + the prereg sha + the go record = the rendered argv: waits for the records (<= 12 h), REFUSES if any is missing, not pass, or names another tree manifest than the disk
  5  smoke_BSM_sK       GPU under the shared lock (fastlock_run.py, poll 0.05 s): the trainer's own selfcheck on the BSM argv with tree_bsm (bsm_sc.py): PASS needs rc 0, the along_head_probe numbers, the C5 per-tick label reach, the along_sup_probe and the
                        trainer's along_sup_code_probe (n_own_rows >= 1, n_label_rows >= 1), G-DVB of the three flags read back from levers.along_sup
  6  dry_BSM_sK, mint_BSM_sK   DRY mint (CPU, --no-merge-record into a /dry_ gate dir; every required check but C-MERGE / C-MD5 must pass), then the real mint
  7  train_BSM_s0, train_BSM_s1   bsm_arm_run.py through fastlock_run.py: starts only with free commit >= 15 GiB on 3 polls 60 s apart; each followed by the run-record check (C3 + along_sup_tf > 0 in >= 50 of the 60 log lines + levers.along_sup == {1.0, swap, own}); ARM_DONE at C:/Users/Admin/lever3/runs/BSM_sK/ARM_DONE
  8  cleanup             deletes this chain's own pytest basetemps / mutant copies by literal path under C:/Users/Admin/deepbank/bsm_*, logged in deepbank/DELETIONS.log
Every heavy step first waits for free commit (two readings 60 s apart; training: three) and a host MemoryError retries after 600 s (at most 6 times). A CUDA out-of-memory is not retried."""
import ctypes''', flags=re.S | re.M)
ed("run_bsm_chain.py", [
    ('GO_PATH = KIT14 + "/records/PI_GO_BSM.json"        # written ONLY by the MM after the PI\'s GPU go', 'NEXT_L2 = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2"\nGO_PATH = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json"        # written ONLY by the MM after the PI\'s go'),
    ('GO_KEYS = {"record", "arms", "steps", "w_along_sup", "along_sup_windows", "granted_by", "granted_utc", "written_by", "scope"}',
     'GO_KEYS = {"go", "date_utc", "card", "option", "asked", "prereg", "prereg_sha256", "arms", "w_along_sup", "along_sup_windows", "along_sup_code", "scope"}      # next_recov/bsm/records/PI_GO_BSM.json, as the MM wrote it\nPREREG_REL, PREREG_MD = "next_recov/l2/PREREG_L2_BSM.md", NEXT_L2 + "/PREREG_L2_BSM.md"\nSTEPS, W_GO, K_GO, CODE_GO = 3000, 1.0, "swap", "own"      # the frozen design: W 1.0, windows swap, code own'),
    ('def wait_commit(name, need, max_s=24 * 3600):\n    t0, prev = time.time(), False\n    while True:\n        fc = free_commit_gib()\n        if fc >= need and prev:\n            say(f"{name}: free commit {fc:.1f} GiB (need {need}) after {time.time() - t0:.0f} s of waiting")\n            return\n        prev = fc >= need\n',
     'def wait_commit(name, need, max_s=24 * 3600, polls=2):\n    """returns after ``polls`` consecutive readings (60 s apart) of free commit >= need GiB; training steps use polls=3 and need 15 GiB (the B-s first attempt died on host memory with less)"""\n    t0, n_ok = time.time(), 0\n    while True:\n        fc = free_commit_gib()\n        n_ok = n_ok + 1 if fc >= need else 0\n        if n_ok >= polls:\n            say(f"{name}: free commit {fc:.1f} GiB (need {need}, {polls} polls) after {time.time() - t0:.0f} s of waiting")\n            return\n'),
    ('def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,), oom_logs=(), before_retry=None):', 'def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,), oom_logs=(), before_retry=None, polls=2):'),
    ('        wait_commit(name, need)\n', '        wait_commit(name, need, polls=polls)\n'),
    ('f"{L3}/runs/{arm}/train_chain.log", 8.0, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},', 'f"{L3}/runs/{arm}/train_chain.log", 15.0, polls=3, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},'),
    ('    _g = json.load(open(GO_PATH, encoding="utf-8"))\n    os.environ["BSM_W"], os.environ["BSM_K"] = str(float(_g["w_along_sup"])), _g["along_sup_windows"]      # W and K of the go: every step (render, checker, tests, smoke, mint, run) reads them',
     '    _g = json.load(open(GO_PATH, encoding="utf-8"))\n    os.environ["BSM_W"], os.environ["BSM_K"] = str(float(_g["w_along_sup"])), _g["along_sup_windows"]      # W and K of the go: every step (render, checker, tests, smoke, mint, run) reads them (the code is the checker\'s constant `own`)'),
])
edre("run_bsm_chain.py", r'def go_problems\(path=None\):.*?\n\n\nclass _MS', '''def go_problems(path=None, prereg=None):
    """[] iff the PI-go record is valid: exactly the keys of next_recov/bsm/records/PI_GO_BSM.json (go, date_utc, card, option, asked, prereg, prereg_sha256, arms, w_along_sup, along_sup_windows, along_sup_code, scope), both arms in order,
    w_along_sup == 1.0, along_sup_windows 'swap', along_sup_code 'own', prereg the frozen path, prereg_sha256 == the sha256 of the prereg file on disk, date_utc a UTC date not in the future, go / scope non-empty strings.
    Anything else refuses the chain. ``prereg`` (tests only) = the prereg file whose sha256 is compared."""
    path = path or GO_PATH
    prereg = prereg or PREREG_MD
    if not os.path.isfile(path):
        return [f"no PI-go record {path}: the MM writes it after the PI's go (never a kit tool)"]
    try:
        g = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"PI-go record unreadable: {e}"]
    if not isinstance(g, dict):
        return ["PI-go record is not an object"]
    bad = []
    if set(g) != GO_KEYS:
        bad.append(f"PI-go record keys {sorted(g)} != {sorted(GO_KEYS)}")
    if g.get("arms") != list(ARMS):
        bad.append(f"arms read {g.get('arms')!r}, expected {list(ARMS)}")
    w = g.get("w_along_sup")
    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w == W_GO):
        bad.append(f"w_along_sup reads {w!r}, expected {W_GO}")
    if g.get("along_sup_windows") != K_GO:
        bad.append(f"along_sup_windows reads {g.get('along_sup_windows')!r}, expected {K_GO!r}")
    if g.get("along_sup_code") != CODE_GO:
        bad.append(f"along_sup_code reads {g.get('along_sup_code')!r}, expected {CODE_GO!r}")
    if g.get("prereg") != PREREG_REL:
        bad.append(f"prereg reads {g.get('prereg')!r}, expected {PREREG_REL!r}")
    import hashlib
    try:
        got = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
    except OSError as e:
        got = None
        bad.append(f"the prereg file {prereg} is unreadable: {e}")
    if got is not None and g.get("prereg_sha256") != got:
        bad.append(f"prereg_sha256 reads {str(g.get('prereg_sha256'))[:12]!r}, the prereg file on disk is {got[:12]}")
    try:
        t = datetime.datetime.strptime(str(g.get("date_utc")), "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        if t > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1):
            bad.append(f"date_utc {g.get('date_utc')} is in the future")
    except ValueError:
        bad.append(f"date_utc {g.get('date_utc')!r} is not YYYY-MM-DD")
    for k in ("go", "scope", "card", "asked"):
        if not (isinstance(g.get(k), str) and g[k].strip()):
            bad.append(f"{k} is empty")
    if g.get("option") in (None, "") or isinstance(g.get("option"), bool):
        bad.append(f"option reads {g.get('option')!r}")
    return bad


class _MS''')

# ------------------------------------------------------------------------------------------------ the arm runner (C3 + the mask rules)
edre("bsm_arm_run.py", r'def along_sup_problems\(summary, log_path, w, k\):.*?\n\n\ndef run_record_problems', '''LOG_LINES, TF_MIN_LINES = 60, 50      # PREREG_L2_BSM C3: 3,000 steps at the default log interval 50 = 60 log lines; along_sup_tf > 0 in at least 50 of them


def along_sup_problems(summary, log_path, w, k, code="own"):
    """the term's run-record rule (PREREG_L2_BSM C3), pure: the BUILT stage's lever in summary.json equals {w_along_sup: w, along_sup_windows: k, along_sup_code: "own"}; the training log carries `along_sup` (finite, >= 0) on its lines and
    `along_sup_n` > 0 on at least one; no line with a non-finite term; exactly 60 log lines, and `along_sup_tf` (the teacher-forced rows that carried the term) is a number > 0 in at least 50 of them (a mask that never saw a teacher-forced row
    is a switch, not a mask). [] = pass. ``w`` is a float, ``k`` / ``code`` str (from the arm's argv)."""
    import math
    bad = []
    if code != "own":
        bad.append(f"the argv's --along-sup-code reads {code!r}, expected 'own'")
    asl = ((summary or {}).get("levers") or {}).get("along_sup")
    if asl != {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": "own"}:
        bad.append(f"summary levers.along_sup reads {asl!r}, expected {{'w_along_sup': {float(w)}, 'along_sup_windows': {k!r}, 'along_sup_code': 'own'}}")
    if not os.path.isfile(log_path):
        return bad + [f"no training log {log_path}"]
    n_terms, n_rows, n_lines, n_tf_key, n_tf_pos = 0, 0, 0, 0, 0
    for ln in open(log_path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "step" in r:
            n_lines += 1
        if "along_sup_tf" in r:
            n_tf_key += 1
            v = r["along_sup_tf"]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                n_tf_pos += 1
        if "along_sup" in r:
            v = r["along_sup"]
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0):
                bad.append(f"train_log: along_sup reads {v!r} at step {r.get('step')!r} (finite and >= 0 required)")
                break
            n_terms += 1
            n_rows += int(r.get("along_sup_n") or 0) > 0
    if n_terms == 0:
        bad.append("train_log carries no `along_sup` value: the term never reached the loss")
    elif n_rows == 0:
        bad.append("train_log: `along_sup_n` is 0 on every line: the term never saw a row")
    if n_lines != LOG_LINES:
        bad.append(f"train_log has {n_lines} step lines, expected {LOG_LINES}")
    if n_tf_key != n_lines or n_tf_pos < TF_MIN_LINES:
        bad.append(f"train_log: `along_sup_tf` is on {n_tf_key} of {n_lines} lines and > 0 on {n_tf_pos} (>= {TF_MIN_LINES} of {LOG_LINES} required): the mask never saw a teacher-forced row")
    return bad


def run_record_problems''')
ed("bsm_arm_run.py", [
    ('        _w, _k = float(_t[_t.index("--w-along-sup") + 1]), _t[_t.index("--along-sup-windows") + 1]\n        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k)',
     '        _w, _k, _c = float(_t[_t.index("--w-along-sup") + 1]), _t[_t.index("--along-sup-windows") + 1], _t[_t.index("--along-sup-code") + 1]\n        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k, _c)'),
    ('(1) runs/TAG/argv.json passes bsm_argv.verify_one (T9_sK\'s argv of record + exactly --out and the appended `--along-head on --w-along-sup W --along-sup-windows K`)', '(1) runs/TAG/argv.json passes bsm_argv.verify_one (BS_sK\'s argv of record + exactly --out and the appended `--along-sup-code own`)'),
    ('and the term\'s own rule (PREREG_L2_BSM): summary levers.along_sup == the argv\'s W / K, train_log.jsonl carries `along_sup` finite on every line that has it, on at least one line with `along_sup_n` > 0.',
     'and the term\'s own rule (PREREG_L2_BSM C3): summary levers.along_sup == {the argv\'s W, K, code own}, train_log.jsonl (60 lines) carries `along_sup` finite on every line that has it, on at least one line with `along_sup_n` > 0, and `along_sup_tf` > 0 on at least 50 lines.'),
])

# ------------------------------------------------------------------------------------------------ the records gate (go record of PI_GO_BSM, tree_bsm, the 12 new tests)
ed("bsm_records_gate.py", [
    ('GO_PATH = KIT14 + "/records/PI_GO_BSM.json"                                                     # the MM alone writes it', 'GO_PATH = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json"            # the MM alone writes it'),
    ('PREREG_MD, PREREG_SHA = NEXT_L2 + "/PREREG_L2_BSM.md", NEXT_L2 + "/PREREG_L2_BSM.sha256"      # the MM writes both at the go', 'PREREG_MD, PREREG_SHA = NEXT_L2 + "/PREREG_L2_BSM.md", NEXT_L2 + "/PREREG_L2_BSM.sha256"      # the MM froze both'),
    ('''            if r.get("written_by") != "bsm_suite.py compare":
                bad.append(f"G-SUITE: written_by {r.get('written_by')!r}")
            if (r.get("new_along_sup_tests") or {}).get("n_pass") != 11:
                bad.append(f"G-SUITE: the 11 new tests do not all pass ({r.get('new_along_sup_tests')})")''',
     '''            if r.get("written_by") != "bsm_suite.py compare":
                bad.append(f"G-SUITE: written_by {r.get('written_by')!r}")
            if (r.get("new_along_sup_code_tests") or {}).get("n_pass") != 12 or (r.get("new_along_sup_code_tests") or {}).get("n") != 12:
                bad.append(f"G-SUITE: the 12 new tests of test_v8f_along_sup_code.py do not all pass ({r.get('new_along_sup_code_tests')})")
            if (r.get("old_along_sup_tests") or {}).get("n_pass") != 11:
                bad.append(f"G-SUITE: the 11 B-s tests of test_v8f_along_sup.py do not all pass ({r.get('old_along_sup_tests')})")'''),
])
edre("bsm_records_gate.py", r'def go_argv_problems\(go=GO_PATH, argv_dir=None\):.*?\n\n\ndef problems', '''def go_argv_problems(go=GO_PATH, argv_dir=None):
    """[] iff the PI-go record exists with arms [BSM_s0, BSM_s1], W / K / code equal to the rendered argv of BOTH arms (runs/BSM_sK/argv.json, else the trial render in records/arms) and its prereg_sha256 equal to the prereg on disk."""
    if not os.path.isfile(go):
        return [f"no PI-go record {go} (the MM writes it after the PI's go)"]
    try:
        g = json.load(open(go, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"PI-go record unreadable: {e}"]
    bad = []
    if g.get("arms") != list(ARMS):
        bad.append(f"PI-go arms read {g.get('arms')!r}, expected {list(ARMS)}")
    w, k, c = g.get("w_along_sup"), g.get("along_sup_windows"), g.get("along_sup_code")
    import hashlib
    if os.path.isfile(PREREG_MD) and g.get("prereg_sha256") != hashlib.sha256(open(PREREG_MD, "rb").read()).hexdigest():
        bad.append(f"PI-go prereg_sha256 {str(g.get('prereg_sha256'))[:12]!r} != the prereg on disk")
    for arm in ARMS:
        p, t = _argv_of(arm, argv_dir)
        if t is None:
            bad.append(f"no rendered argv for {arm}")
            continue
        try:
            aw, ak, ac = t[t.index("--w-along-sup") + 1], t[t.index("--along-sup-windows") + 1], t[t.index("--along-sup-code") + 1]
        except ValueError:
            bad.append(f"{p}: --w-along-sup / --along-sup-windows / --along-sup-code not named")
            continue
        try:
            same_w = isinstance(w, (int, float)) and not isinstance(w, bool) and float(aw) == float(w) and aw == str(float(w))
        except ValueError:
            same_w = False
        if not same_w:
            bad.append(f"{p}: --w-along-sup {aw!r} != the go record's w_along_sup {w!r}")
        if ak != k:
            bad.append(f"{p}: --along-sup-windows {ak!r} != the go record's along_sup_windows {k!r}")
        if ac != c:
            bad.append(f"{p}: --along-sup-code {ac!r} != the go record's along_sup_code {c!r}")
        if t.count("--along-sup-code") != 1:
            bad.append(f"{p}: --along-sup-code appears {t.count('--along-sup-code')} times")
    return bad


def problems''')

# ------------------------------------------------------------------------------------------------ G-SUITE: base = tree_bs's own result, new = tree_bsm
ed("bsm_suite.py", [
    ('BASE_JUNIT = "F:/TanitAD-scratch/rollhist/deepbank/l2b_suite/new"        # tree_l2b\'s junit files of the kit10 run (the BASE of this comparison)', 'BASE_JUNIT = "F:/TanitAD-scratch/rollhist/deepbank/bs_suite/new"        # tree_bs\'s OWN junit files (the B-s run, post-AM1 test_v8f_t2bank.py), read in place, never modified: the BASE of this comparison'),
    ('TREES = {"new": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm", "base": "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"}', 'TREES = {"new": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm", "base": "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"}'),
    ('G-SUITE of tree_bsm (the NEW tree: tree_l2b + the patched trainer + test_v8f_along_sup.py) against tree_l2b\'s OWN suite result (kit10, banked in F:/.../deepbank/l2b_suite/new, read in place, never modified)',
     'G-SUITE of tree_bsm (the NEW tree: tree_bs + the patched trainer + test_v8f_along_sup_code.py) against tree_bs\'s OWN suite result (the B-s run, banked in F:/.../deepbank/bs_suite/new, read in place, never modified)'),
    ('"base_note": "base = tree_l2b\'s OWN suite result of the kit10 run (F:/.../deepbank/l2b_suite/new, read in place, whose manifest c81acc5a... must equal tree_l2b on disk now); new = tree_bsm = tree_l2b + the patched trainer + test_v8f_along_sup.py. Pytest temps on F: (kit14/tmp)",',
     '"base_note": "base = tree_bs\'s OWN suite result (F:/.../deepbank/bs_suite/new, read in place, whose manifest b9ea2046... must equal tree_bs on disk now; its test_v8f_t2bank.py result is the post-AM1 one); new = tree_bsm = tree_bs + the patched trainer + test_v8f_along_sup_code.py. Pytest temps on C: (deepbank/bsm_suite_tmp)",'),
    ('''    asup_keys = sorted(k for k in new if k.startswith("tests.test_v8f_along_sup::"))
    rec["new_along_sup_tests"] = {"n": len(asup_keys), "n_pass": sum(1 for k in asup_keys if new[k] == "pass"), "keys": asup_keys}
    if len(asup_keys) != 11 or rec["new_along_sup_tests"]["n_pass"] != 11:
        probs.append(f"the 11 new tests of test_v8f_along_sup.py: found {len(asup_keys)}, passing {rec['new_along_sup_tests']['n_pass']} (a skip is not a pass)")
    if not rec["base_tree_manifest_sha256"].startswith("c81acc5a"):
        probs.append(f"tree_l2b on disk has manifest {rec['base_tree_manifest_sha256'][:12]}, not c81acc5a...: kit10's junit files are not its result any more")''',
     '''    code_keys = sorted(k for k in new if k.startswith("tests.test_v8f_along_sup_code::"))
    rec["new_along_sup_code_tests"] = {"n": len(code_keys), "n_pass": sum(1 for k in code_keys if new[k] == "pass"), "keys": code_keys}
    if len(code_keys) != 12 or rec["new_along_sup_code_tests"]["n_pass"] != 12:
        probs.append(f"the 12 new tests of test_v8f_along_sup_code.py: found {len(code_keys)}, passing {rec['new_along_sup_code_tests']['n_pass']} (a skip is not a pass)")
    old_keys = sorted(k for k in new if k.startswith("tests.test_v8f_along_sup::"))
    rec["old_along_sup_tests"] = {"n": len(old_keys), "n_pass": sum(1 for k in old_keys if new[k] == "pass"), "keys": old_keys}
    if len(old_keys) != 11 or rec["old_along_sup_tests"]["n_pass"] != 11:
        probs.append(f"the 11 B-s tests of test_v8f_along_sup.py: found {len(old_keys)}, passing {rec['old_along_sup_tests']['n_pass']} (a skip is not a pass)")
    if not rec["base_tree_manifest_sha256"].startswith("b9ea2046"):
        probs.append(f"tree_bs on disk has manifest {rec['base_tree_manifest_sha256'][:12]}, not b9ea2046...: bs_suite's junit files are not its result any more")'''),
])

# ------------------------------------------------------------------------------------------------ the commit string, the evidence, the records port
ed("bsm_chk.py", [('COMMIT = "TREE_BSM@b9ea2046+along_sup_BS"   # not a git commit: tree_bsm = tree_l2b + the patched trainer + test_v8f_along_sup.py + the AM1 test_v8f_t2bank.py pin; its manifest sha256 b9ea2046... (records/TREE_OK_BSM.json) is bound beside it',
                   'COMMIT = "TREE_BSM@bf35fe0f+along_sup_code_own"   # not a git commit: tree_bsm = tree_bs + the patched trainer (pure insertions) + test_v8f_along_sup_code.py; its manifest sha256 (records/TREE_OK_BSM.json) is bound beside it'),
                  ('The pair of BSM_sK is T9_sK (its argv of record: <root>/runs/T9_sK/argv.json; the two differ in --out and the appended --along-head on only).', 'The pair of BSM_sK for the checker is T9_sK (its argv of record: <root>/runs/T9_sK/argv.json; the two differ in --out and the four appended flags); bsm_argv.verify_one separately pins BSM_sK to BS_sK + the code flag.')])

ed("bsm_records_gate.py", [('EXPECT_PREFIX = "b9ea2046"', 'EXPECT_PREFIX = "bf35fe0f"      # tree_bsm\'s manifest (bsm_tree.py writes records/TREE_OK_BSM.json; MEASURED 2026-12-19 with the checker\'s tree_manifest_sha)'),
                           ('and start with b9ea2046)', 'and start with bf35fe0f)'), ('its 11 new tests passing', 'its 12 new tests of test_v8f_along_sup_code.py (and the 11 of test_v8f_along_sup.py) passing')])
ed("bsm_records.py", [
    ('    assert argv[-6:-4] == ["--along-head", "on"] and argv[-4] == "--w-along-sup" and argv[-2] == "--along-sup-windows", argv[-6:]',
     '    assert argv[-8:-6] == ["--along-head", "on"] and argv[-6] == "--w-along-sup" and argv[-4] == "--along-sup-windows" and argv[-2:] == ["--along-sup-code", "own"], argv[-8:]'),
    ('    assert base[-6:-4] == ["--along-head", "on"] and base[-4] == "--w-along-sup" and base[-2] == "--along-sup-windows", base[-6:]',
     '    assert base[-8:-6] == ["--along-head", "on"] and base[-6] == "--w-along-sup" and base[-4] == "--along-sup-windows" and base[-2:] == ["--along-sup-code", "own"], base[-8:]'),
    ('"--steps-mult", "--w-along-sup", "--along-sup-windows"):', '"--steps-mult", "--w-along-sup", "--along-sup-windows", "--along-sup-code"):'),
])
ed("bsm_evidence.py", [('"mode": "bsm-suite-new-tree-vs-tree_l2b-own-result"', '"mode": "bsm-suite-new-tree-vs-tree_bs-own-result"')])

# ------------------------------------------------------------------------------------------------ the dry-mint plumbing: the synthetic selfcheck carries the mask's lever and probe; new mutants for the code flag
ed("dry_mint_plumbing_bsm.py", [
    ('    sc["levers"]["along_sup"] = {"w_along_sup": 1.0, "along_sup_windows": "swap"}\n',
     '    sc["levers"]["along_sup"] = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}\n    sc["along_sup_code_probe"] = {"p_gt": 0.5, "n_labelled": 18, "n_own_rows": 21, "n_label_rows": 9, "max_abs_term_diff": 2e-8, "tol": 1e-6}      # SYNTHETIC numbers in the trainer\'s record shape\n'),
    ('"--commit", "TREE_BSM@b9ea2046+along_sup_BS"', '"--commit", "TREE_BSM@bf35fe0f+along_sup_code_own"'),
    ('    json.dump({"argv": good[:-6] + ["--dagger-label-cache", "C:/x/cache.npz"] + good[-6:]}, open(f"{SCR}/argv_label_cache.json", "w"))\n',
     '    json.dump({"argv": good[:-6] + ["--dagger-label-cache", "C:/x/cache.npz"] + good[-6:]}, open(f"{SCR}/argv_label_cache.json", "w"))\n'
     '    json.dump({"argv": good[:-2]}, open(f"{SCR}/argv_code_missing.json", "w"))                       # B-s\'s argv under the BSM name: the mask silently at its default\n'
     '    json.dump({"argv": setf(good, "--along-sup-code", "any")}, open(f"{SCR}/argv_code_any.json", "w"))\n'),
    ('            "t9_groups_changed": dict(argv=argv, scp=scenario("m14", groups_changed(synth_selfcheck())), expect=("C-BSM-PINS",)),\n',
     '            "t9_groups_changed": dict(argv=argv, scp=scenario("m14", groups_changed(synth_selfcheck())), expect=("C-BSM-PINS",)),\n'
     '            "code_flag_missing_bs_argv_under_bsm_name": dict(argv=f"{SCR}/argv_code_missing.json", scp=scenario("m25", synth_selfcheck()), expect=("C-BSM-PINS",)),\n'
     '            "code_any": dict(argv=f"{SCR}/argv_code_any.json", scp=scenario("m26", synth_selfcheck()), expect=("C-BSM-PINS",)),\n'
     '            "code_lever_missing_from_built_levers": dict(argv=argv, scp=scenario("m27", code_lever_missing(synth_selfcheck())), expect=("C-BSM-PINS",)),\n'
     '            "code_probe_absent": dict(argv=argv, scp=scenario("m28", {k: v for k, v in synth_selfcheck().items() if k != "along_sup_code_probe"}), expect=("C-BSM-PINS",)),\n'
     '            "code_probe_no_label_rows": dict(argv=argv, scp=scenario("m29", probe_edit(synth_selfcheck(), n_label_rows=0)), expect=("C-BSM-PINS",)),\n'
     '            "code_probe_no_own_rows": dict(argv=argv, scp=scenario("m30", probe_edit(synth_selfcheck(), n_own_rows=0)), expect=("C-BSM-PINS",)),\n'),
    ('        def ctl_bad(a):\n', '        def code_lever_missing(sc):\n            sc["levers"]["along_sup"].pop("along_sup_code")\n            return sc\n\n        def probe_edit(sc, **kw):\n            sc["along_sup_code_probe"].update(kw)\n            return sc\n\n        def ctl_bad(a):\n'),
])
