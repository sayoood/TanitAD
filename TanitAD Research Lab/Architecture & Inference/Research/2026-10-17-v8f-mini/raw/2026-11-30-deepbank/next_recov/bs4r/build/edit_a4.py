"""edit_a4.py -- hand edits on run_bs4_read.py (three-file P0, B-s block check, head fit steps, own-attempt log bytes) and bs4_read.py (--bs-check-only)."""
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/"


def edit(fn, reps):
    s = open(D + fn, encoding="utf-8", newline="").read()
    for old, new in reps:
        assert s.count(old) == 1, (fn, s.count(old), old[:90])
        s = s.replace(old, new)
    open(D + fn, "w", encoding="utf-8", newline="").write(s)


edit("run_bs4_read.py", [
    ('  0. P0: the prereg\'s sha256 equals PREREG_L2_BS4.sha256 and the frozen value (else STOP_P0).',
     '  0. P0: the sha256 of PREREG_L2_BS4.md AND of the two base files (PREREG_L2_BS.md da9f8c0d..., PREREG_L2_BS_AM1.md 22fa0c27...) each equals its own .sha256 file and its frozen value (else STOP_P0).'),
    ('     own temp, deleted after, logged), 8. bs4_engine.py (BESIDE),',
     '     own temp, deleted after, logged), 7b. headfit.py on each BS4 arm (and on the B-s arms when their HEADFIT file is absent; beside, never blocks), 7c. the B-s block check (mm_bs/bs_block_manifest.py check -> BS_BLOCK_CHECK.json; the BS4 - BS beside reads only on EQUAL), 8. bs4_engine.py (BESIDE),'),
    ('PREREG_SHA = "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b"',
     'PREREG_SHA = "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da"\nBASE_FILE = NR + "/l2/PREREG_L2_BS.md"\nBASE_SHA_FILE = NR + "/l2/PREREG_L2_BS.sha256"\nBASE_SHA = "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b"'),
    ('ARMS = ["BS4_s0", "BS4_s1"]\n', 'ARMS = ["BS4_s0", "BS4_s1"]\nHEADFIT_ARMS = ["BS_s0", "BS_s1", "BS4_s0", "BS4_s1"]\n'),
    ('''def p0(prereg=None, sha_file=None, want=None, am1=None, am1_sha_file=None, am1_want=None):
    """P0: the prereg file AND its AM1 each have a sha256 equal to their frozen value and to the first token of their own .sha256 file; a mismatch on either is a failure.  -> (ok, prereg sha, prereg .sha256 value)"""
    prereg, sha_file, want = prereg or PREREG_FILE, sha_file or PREREG_SHA_FILE, want or PREREG_SHA
    am1, am1_sha_file, am1_want = am1 or AM1_FILE, am1_sha_file or AM1_SHA_FILE, am1_want or AM1_SHA
    try:
        h = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
        h2 = hashlib.sha256(open(am1, "rb").read()).hexdigest()
        filed2 = open(am1_sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return False, None, None
    return bool(h == want and filed == want and h2 == am1_want and filed2 == am1_want), h, filed
''', '''def p0(prereg=None, sha_file=None, want=None, am1=None, am1_sha_file=None, am1_want=None, base=None, base_sha_file=None, base_want=None):
    """P0: the prereg file, its BASE design file AND the base's AM1 each have a sha256 equal to their frozen value and to the first token of their own .sha256 file; a mismatch on any is a failure.  -> (ok, prereg sha, prereg .sha256 value)"""
    prereg, sha_file, want = prereg or PREREG_FILE, sha_file or PREREG_SHA_FILE, want or PREREG_SHA
    am1, am1_sha_file, am1_want = am1 or AM1_FILE, am1_sha_file or AM1_SHA_FILE, am1_want or AM1_SHA
    base, base_sha_file, base_want = base or BASE_FILE, base_sha_file or BASE_SHA_FILE, base_want or BASE_SHA
    try:
        h = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
        h2 = hashlib.sha256(open(am1, "rb").read()).hexdigest()
        filed2 = open(am1_sha_file, encoding="utf-8").read().split()[0].lower()
        h3 = hashlib.sha256(open(base, "rb").read()).hexdigest()
        filed3 = open(base_sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return False, None, None
    return bool(h == want and filed == want and h2 == am1_want and filed2 == am1_want and h3 == base_want and filed3 == base_want), h, filed
'''),
    ('"sha256_found": h, "sha256_file_value": filed, "frozen": PREREG_SHA, "am1_frozen": AM1_SHA}', '"sha256_found": h, "sha256_file_value": filed, "frozen": PREREG_SHA, "base_frozen": BASE_SHA, "am1_frozen": AM1_SHA}'),
    # own-attempt log bytes
    ('''def f_free_gib(path=HERE):''', '''def log_size(p):
    """bytes in an (appended) log before an attempt starts"""
    try:
        return os.path.getsize(p)
    except OSError:
        return 0


def log_since(p, off, n=2500):
    """the last n characters of the bytes this ATTEMPT appended to log p (from offset `off` on).  The logs are opened for append across attempts: an older attempt's `memory guard` or `STOP_F_DISK_LOW` text must never be read as this attempt's."""
    try:
        with open(p, "rb") as f:
            f.seek(off)
            b = f.read()
    except OSError:
        return ""
    return b.decode("utf-8", errors="replace")[-n:]


def f_free_gib(path=HERE):'''),
    ('''            r = run(step, cmd, lf, a.start_gib, guard=True, env=env, cwd=cwd)
            t = G.tail(lf, 2500)''', '''            off = log_size(lf)
            r = run(step, cmd, lf, a.start_gib, guard=True, env=env, cwd=cwd)
            t = log_since(lf, off)'''),
    ('''            r = run(f"blind_{nm}_s{k}", cmd, HERE + f"/blind_{nm}_s{k}.log", a.start_gib, guard=True, env=env_run, cwd=NR)
            t = G.tail(HERE + f"/blind_{nm}_s{k}.log", 2500)''', '''            off = log_size(HERE + f"/blind_{nm}_s{k}.log")
            r = run(f"blind_{nm}_s{k}", cmd, HERE + f"/blind_{nm}_s{k}.log", a.start_gib, guard=True, env=env_run, cwd=NR)
            t = log_since(HERE + f"/blind_{nm}_s{k}.log", off)'''),
    # head fit + block check steps, before the engine
    ('''    # ---- 8. the four families (beside), 9. the read
    lf = HERE + "/reads.log"''', '''    # ---- 7b. the head fit on training rows (beside, never blocks), 7c. the B-s block check (beside gate)
    for arm in HEADFIT_ARMS:
        hf = f"{HERE}/HEADFIT_{arm}.json"
        try:
            ok_h = json.load(open(hf, encoding="utf-8")).get("pass") is True
        except (OSError, ValueError):
            ok_h = False
        if ok_h:
            rec["steps"].append({"step": f"headfit_{arm}", "skipped": "HEADFIT json complete"})
            dump()
            continue
        r = run(f"headfit_{arm}", [PY, "-I", HERE + "/headfit.py", arm], HERE + f"/headfit_{arm}.log", a.start_gib, guard=True, mem=True, env=env_run, cwd=NR)
        rec["steps"].append({"step": f"headfit_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "pass": r["rc"] == 0 and os.path.isfile(hf), "note": "BESIDE only; a failure never blocks the primary"})
        dump()
    try:
        eq = json.load(open(HERE + "/BS_BLOCK_CHECK.json", encoding="utf-8")).get("equal") is True
    except (OSError, ValueError):
        eq = False
    if eq:
        rec["steps"].append({"step": "bs_block_check", "skipped": "BS_BLOCK_CHECK.json already EQUAL"})
    else:
        r = run("bs_block_check", [PY, "-I", HERE + "/bs4_read.py", "--bs-check-only"], HERE + "/bs_block_check.log", 0, env=env_run)
        try:
            eq = json.load(open(HERE + "/BS_BLOCK_CHECK.json", encoding="utf-8")).get("equal") is True
        except (OSError, ValueError):
            eq = False
        rec["steps"].append({"step": "bs_block_check", "rc": r["rc"], "equal": eq, "note": "BESIDE gate; DIFFERENT leaves the BS4 - BS reads out and never blocks the name"})
    dump()
    # ---- 8. the four families (beside), 9. the read
    lf = HERE + "/reads.log"'''),
])
edit("bs4_read.py", [
    ('''    a = list(sys.argv[1:] if argv is None else argv)
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS''', '''    a = list(sys.argv[1:] if argv is None else argv)
    if "--bs-check-only" in a:                      # the beside gate: record whether the B-s rollout files are the frozen ones (never blocks anything)
        rec = bs_block_check()
        print("BS block check equal", rec.get("equal"), rec.get("stdout_tail"))
        return 0
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS'''),
])
print("ok")
