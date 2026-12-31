"""run_bsm_chain.py -- the BSM chain on the dev box (PREREG_L2_BSM: BSM_s0 then BSM_s1, 3,000 steps each; BS_sK's argv of record with exactly --out changed and `--along-sup-code own` appended). Port of kit13/run_bs_chain.py.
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
import ctypes, datetime, json, math, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # `python -I` drops the script folder
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT10 = "F:/TanitAD-scratch/rollhist/deepbank/kit10"
KIT11 = "F:/TanitAD-scratch/rollhist/deepbank/kit11"          # read only: the shimmed T7 / T8 / T9 gate tests (shim_tests/, shim_tree/ junction) and the BHD gate test
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"
TREE_BSM = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
KIT8 = "F:/TanitAD-scratch/rollhist/deepbank/kit8"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_bsm"
LOGS = R + "/bsm_logs"
NEXT_L2 = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2"
GO_PATH = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json"        # written ONLY by the MM after the PI's go
DELETIONS_LOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
OWN_TEMP = (R + "/bsm_test_bt", R + "/bsm_test_bt_t7", R + "/bsm_test_bt_t8", R + "/bsm_test_bt_t9", R + "/bsm_test_bt_l2b", R + "/bsm_test_bt_bhd", R + "/bsm_mut_tmp")        # literal paths of this chain's own scratch
ARMS = ("BSM_s0", "BSM_s1")
GO_KEYS = {"go", "date_utc", "card", "option", "asked", "prereg", "prereg_sha256", "arms", "w_along_sup", "along_sup_windows", "along_sup_code", "scope"}      # next_recov/bsm/records/PI_GO_BSM.json, as the MM wrote it
PREREG_REL, PREREG_MD = "next_recov/l2/PREREG_L2_BSM.md", NEXT_L2 + "/PREREG_L2_BSM.md"
STEPS, W_GO, K_GO, CODE_GO = 3000, 1.0, "swap", "own"      # the frozen design: W 1.0, windows swap, code own


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def go_problems(path=None, prereg=None):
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


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def wait_commit(name, need, max_s=24 * 3600, polls=2):
    """returns after ``polls`` consecutive readings (60 s apart) of free commit >= need GiB; training steps use polls=3 and need 15 GiB (the B-s first attempt died on host memory with less)"""
    t0, n_ok = time.time(), 0
    while True:
        fc = free_commit_gib()
        n_ok = n_ok + 1 if fc >= need else 0
        if n_ok >= polls:
            say(f"{name}: free commit {fc:.1f} GiB (need {need}, {polls} polls) after {time.time() - t0:.0f} s of waiting")
            return
        if time.time() - t0 > max_s:
            raise RuntimeError(f"{name}: free commit {fc:.1f} GiB < {need} for {max_s} s")
        time.sleep(60)


def host_oom(log_path, start=0):
    """True when this attempt's bytes of the log hold a host MemoryError anywhere in the traceback chain (Python can mask it), and no CUDA out-of-memory."""
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            tail = f.read().decode("utf-8", errors="replace")[-8000:]
    except OSError:
        return False
    lines = [ln.strip() for ln in tail.splitlines()]
    host = any(ln == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln for ln in lines)
    return host and not any("CUDA out of memory" in ln for ln in lines)


class StepFail(Exception):
    pass


OOM_RETRIES, OOM_COOLDOWN_S = 6, 600
_S0 = {}   # log path -> its size when the (last) attempt started: a check reads this attempt's bytes only (B-s attempt 1 read an older FAILED line)
_T0 = {}   # step name -> wall time its (last) attempt started; a check can refuse records older than its own run


def set_aside_dead_train(arm):
    """Before a memory retry of a training step: an attempt that died before its first log line left runs/ARM/train behind, and bsm_arm_run.py refuses to write into it. Moved aside (never deleted),
    and only when it holds no checkpoint and no log line; otherwise a problem string (the chain then stops for the MM)."""
    d = f"{L3}/runs/{arm}/train"
    if not os.path.isdir(d):
        return None
    lg = d + "/train_log.jsonl"
    if any(f.endswith(".pt") for f in os.listdir(d)) or (os.path.isfile(lg) and os.path.getsize(lg) > 0):
        return f"{d} holds a checkpoint or log lines: not moved, no automatic retry"
    os.replace(d, f"{d}_oom_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    return None


def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,), oom_logs=(), before_retry=None, polls=2):
    """ok_rc: the return codes after which `check` decides (default 0 only). The dry mint REFUSES by design (rc 1: no --merge-record, so C-MERGE and C-MD5 cannot pass there), so its step passes
    ok_rc=(0, 1) and lets dry_ok read checks.json (fresh, written by this attempt) to decide."""
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done already, skipped")
        return
    env = dict(os.environ)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(extra_env or {})
    rc = 1
    for attempt in range(OOM_RETRIES + 1):
        wait_commit(name, need, polls=polls)
        say(f"step {name}: {' '.join(argv)}" + (f" (out-of-memory retry {attempt})" if attempt else ""))
        start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        _T0[name], _S0[log_path] = time.time(), start
        oom_at = {p: (os.path.getsize(p) if os.path.isfile(p) else 0) for p in oom_logs}
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        oom = host_oom(log_path, start) or any(host_oom(p, n if os.path.isfile(p) and os.path.getsize(p) >= n else 0) for p, n in oom_at.items())      # the trainer's traceback is in its own log
        if rc != 0 and oom and attempt < OOM_RETRIES:
            stop = before_retry() if before_retry else None
            if stop:
                raise StepFail(f"{name} rc={rc} host MemoryError; {stop}")
            say(f"step {name}: rc {rc}, the log ends in a host MemoryError; retry after {OOM_COOLDOWN_S} s")
            time.sleep(OOM_COOLDOWN_S)
            continue
        break
    if rc != 0 and not check:
        ok_rc = (0,)                       # a non-zero rc is accepted only when a check decides
    bad = check() if (check and rc in ok_rc) else None
    if rc not in ok_rc or bad:
        raise StepFail(f"{name} rc={rc} {bad or ''} (log {log_path})")
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    say(f"step {name}: rc {rc}" + (" (accepted by its check)" if rc else ""))


def tail_green(log):
    def chk():
        with open(log, "rb") as f:
            f.seek(_S0.get(log, 0))
            t = f.read().decode("utf-8", errors="replace")[-600:]
        return None if " passed" in t and " failed" not in t and " error" not in t else f"{log} not green: {t[-200:]!r}"
    return chk


def json_pass(path, field="status", want="PASS"):
    def chk():
        if not os.path.isfile(path):
            return f"no {path}"
        d = json.load(open(path, encoding="utf-8"))
        return None if d.get(field) == want else f"{path}: {field} reads {d.get(field)!r}"
    return chk


def _checker():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_bsm_chain", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    return m


def smoke_ok(arm):
    """GPU smoke PASS, rc 0 on the trainer's own selfcheck, the along_head_probe numbers + levers + T9's label build RECOMPUTED here by the checker from the selfcheck.json the smoke wrote, and the per-tick label-reach
    record (C5) recomputed from its counts and bound to that selfcheck by sha256 (never from a record's own pass)."""
    def chk():
        e = json_pass(f"{L3}/runs/{arm}/gpu_smoke/GPU_SMOKE.json")()
        if e:
            return e
        p = f"{L3}/runs/{arm}/selfcheck/selfcheck.json"
        if not os.path.isfile(p):
            return f"no selfcheck {p}"
        r = f"{L3}/runs/{arm}/gpu_smoke/result.json"
        if not os.path.isfile(r) or json.load(open(r, encoding="utf-8")).get("rc") != 0:
            return f"{r}: the trainer's selfcheck did not exit 0"
        m = _checker()
        sc = json.load(open(p, encoding="utf-8"))
        bad = m.bsm_selfcheck_problems(sc)
        if bad:
            return f"selfcheck of {arm}: {bad[:3]}"
        cp = f"{L3}/runs/{arm}/selfcheck/{m.BSM_C5_FILE}"
        c5 = json.load(open(cp, encoding="utf-8")) if os.path.isfile(cp) else None
        import hashlib
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
        bad = m.bsm_c5_problems(c5, arm, sha)
        if bad:
            return f"C5 record of {arm}: {bad[:3]}"
        ap = f"{L3}/runs/{arm}/selfcheck/{m.BSM_ASUP_FILE}"
        asup = json.load(open(ap, encoding="utf-8")) if os.path.isfile(ap) else None
        bad = m.bsm_asup_problems(asup, arm, sha)
        if bad:
            return f"along_sup probe of {arm}: {bad[:3]}"
        argv = json.load(open(f"{L3}/runs/{arm}/argv.json", encoding="utf-8"))["argv"]
        bad = m.bsm_dvb_problems(m.parse_argv([str(t) for t in argv]), sc)
        return None if not bad else f"G-DVB of {arm}: {bad[:3]}"
    return chk


def plan():
    """the ordered step names (a pure listing, tested in test_bsm_chain_dry.py)"""
    names = ["tree_identity", "argv_render", "argv_verify", "test_bsm_gate", "t7_gate_on_bsm_checker", "t8_gate_on_bsm_checker", "t9_gate_on_bsm_checker", "l2b_gate_on_bsm_checker", "bhd_gate_on_bsm_checker", "bsm_mutants", "records_gate"]
    names += [f"smoke_{a}" for a in ARMS] + [f"dry_{a}" for a in ARMS] + [f"mint_{a}" for a in ARMS] + [f"train_{a}" for a in ARMS] + ["cleanup"]
    return names


def dry_ok(gd, arm, t0=None):
    """the dry mint (no C-MERGE) wrote checks.json: every required check passes except C-MERGE and C-MD5 (C-MD5 accepts the union md5 only when C-MERGE passed; both belong to the real mint). checks.json must be
    written by THIS attempt (mtime >= t0, when t0 is given), and C-MERGE / C-MD5 may fail ONLY in their no-merge-record form."""
    p = f"{gd}/checks.json"
    if not os.path.isfile(p):
        return f"no {p}"
    if t0 is not None and os.path.getmtime(p) < t0 - 1.0:
        return f"{p} is older than this attempt (stale record)"
    ck = json.load(open(p, encoding="utf-8"))
    cm, c5 = ck.get("C-MERGE") or {}, ck.get("C-MD5") or {}
    if not cm.get("pass") and cm.get("problems") != ["no --merge-record: C-MERGE not run (pod-side)"]:
        return f"dry mint: C-MERGE failed for another reason: {cm.get('problems')}"
    if not c5.get("pass") and not (c5.get("union_md5") is None and len(c5.get("problems") or []) == 1 and "is not in the accepted set" in c5["problems"][0]
                                   and sorted(c5.get("accepted_roles") or []) == ["corpus", "tenk"]):
        return f"dry mint: C-MD5 failed for another reason: {c5.get('problems')}"
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_bsm_chain", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    miss = [c for c in m.required_checks(arm, "B") if c not in ("C-MERGE", "C-MD5") and not (ck.get(c) or {}).get("pass")]
    return None if not miss else f"dry mint: checks not PASS: {miss}"


def cleanup():
    """delete this chain's own scratch by LITERAL path (OWN_TEMP), log each (path, size)"""
    for p in OWN_TEMP:
        assert p.startswith(R + "/bsm_"), p
        if os.path.isdir(p):
            sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
            shutil.rmtree(p, ignore_errors=True)
            with open(DELETIONS_LOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_bsm_chain own pytest basetemps / mutant copies)\n")
            say(f"cleanup: deleted {p} ({sz} B)")


def main():
    bad = go_problems()
    if not bad:
        import bsm_records_gate as RG
        bad = RG.prereg_problems()                                                    # the prereg the MM froze at the go: PREREG_L2_BSM.md == PREREG_L2_BSM.sha256
    if bad:
        print("ZZ BSM CHAIN REFUSED ZZ", "; ".join(bad), flush=True)
        return 3
    _g = json.load(open(GO_PATH, encoding="utf-8"))
    os.environ["BSM_W"], os.environ["BSM_K"] = str(float(_g["w_along_sup"])), _g["along_sup_windows"]      # W and K of the go: every step (render, checker, tests, smoke, mint, run) reads them (the code is the checker's constant `own`)
    os.makedirs(DONE, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    say("BSM CHAIN start (PI-go record valid)")
    try:
        step("tree_identity", [KIT14 + "/bsm_tree.py"], f"{LOGS}/tree_identity.log", 1.0)
        step("argv_render", [KIT14 + "/bsm_argv.py", "render", "--w", os.environ["BSM_W"], "--k", os.environ["BSM_K"]], f"{LOGS}/argv_render.log", 0.5)
        step("argv_verify", [KIT14 + "/bsm_argv.py", "verify", "--w", os.environ["BSM_W"], "--k", os.environ["BSM_K"]], f"{LOGS}/argv_verify.log", 0.5)
        step("test_bsm_gate", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT14 + "/test_bsm_gate.py", "--basetemp=" + R + "/bsm_test_bt"], f"{LOGS}/test_bsm_gate.log", 3.0,
             check=tail_green(f"{LOGS}/test_bsm_gate.log"))
        step("t7_gate_on_bsm_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t7_gate.py", "--basetemp=" + R + "/bsm_test_bt_t7"], f"{LOGS}/t7_gate_on_bsm_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t7_gate_on_bsm_checker.log"), extra_env={"T7_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"})
        step("t8_gate_on_bsm_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t8_gate.py", "--basetemp=" + R + "/bsm_test_bt_t8"], f"{LOGS}/t8_gate_on_bsm_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t8_gate_on_bsm_checker.log"), extra_env={"T8_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"})
        step("t9_gate_on_bsm_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t9_gate.py", "--basetemp=" + R + "/bsm_test_bt_t9"], f"{LOGS}/t9_gate_on_bsm_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t9_gate_on_bsm_checker.log"), extra_env={"T9_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"})
        step("l2b_gate_on_bsm_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT10 + "/test_l2b_gate.py", "--basetemp=" + R + "/bsm_test_bt_l2b"], f"{LOGS}/l2b_gate_on_bsm_checker.log", 3.0,
             check=tail_green(f"{LOGS}/l2b_gate_on_bsm_checker.log"), extra_env={"L2B_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"})
        step("bhd_gate_on_bsm_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/test_bhd_gate.py", "--basetemp=" + R + "/bsm_test_bt_bhd"], f"{LOGS}/bhd_gate_on_bsm_checker.log", 3.0,
             check=tail_green(f"{LOGS}/bhd_gate_on_bsm_checker.log"), extra_env={"BHD_CHECKER_PATH": KIT14 + "/dscale10k_check_bsm.py"})
        step("bsm_mutants", [KIT14 + "/run_bsm_mutants.py"], f"{LOGS}/bsm_mutants.log", 3.0,
             check=lambda: None if "ALL RED" in open(f"{KIT14}/MUTANTS_RESULT_BSM.txt", encoding="utf-8").read() else "BSM mutants not all RED")
        step("records_gate", [KIT14 + "/bsm_records_gate.py", "--wait-s", "43200"], f"{LOGS}/records_gate.log", 1.0)        # G-SUITE / G-EVAL / G-CKPT: wait, then refuse on a missing / not-pass / other-manifest record
        bad = go_problems()                                                           # re-read before the first GPU step
        if bad:
            raise StepFail(f"PI-go record no longer valid before the GPU steps: {bad}")
        for arm in ARMS:
            step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT14 + "/bsm_gpu_smoke.py", f"{L3}/runs/{arm}/argv.json", "--sc-dir", f"{L3}/runs/{arm}/selfcheck", "--arm", arm,
                                  "--out", f"{L3}/runs/{arm}/gpu_smoke", "--job", f"bsm-smoke-{arm}", "--wait", "43200"], f"{LOGS}/smoke_{arm}.log", 8.0, gpu=True,
                 extra_env={"FASTLOCK_POLL_S": "0.05", "RH_TREE": TREE_BSM, "PYTHONPATH": ";".join([TREE_BSM + "/stack", TREE_BSM + "/stack/scripts", TREE_BSM, L3KIT])}, check=smoke_ok(arm))
        for arm in ARMS:
            gd = f"{L3}/runs/{arm}/gate/dry_check"
            step(f"dry_{arm}", [KIT14 + "/bsm_chk.py", "mint", arm, "--no-merge-record", "--dry-gate-dir", gd], f"{LOGS}/dry_{arm}.log", 6.0,
                 check=lambda gd=gd, arm=arm: dry_ok(gd, arm, _T0.get(f"dry_{arm}")), ok_rc=(0, 1))
        for arm in ARMS:
            tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
            step(f"mint_{arm}", [KIT14 + "/bsm_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log", 10.0, check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
        for arm in ARMS:
            if go_problems():
                raise StepFail("PI-go record no longer valid before training")
            step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT14 + "/bsm_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log", 15.0, polls=3, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"}, oom_logs=(f"{L3}/runs/{arm}/train.log",), before_retry=lambda arm=arm: set_aside_dead_train(arm),
                 check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
        cleanup()
        open(f"{DONE}/cleanup.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    except Exception as e:  # noqa: BLE001
        say(f"ZZ BSM CHAIN FAIL ZZ {e}")
        return 1
    say("ZZ BSM CHAIN DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
