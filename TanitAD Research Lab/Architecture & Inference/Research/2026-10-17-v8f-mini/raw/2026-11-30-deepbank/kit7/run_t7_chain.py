"""run_t7_chain.py -- the recov_v1 (T7) chain on the dev box (PI go 2026-12-03 ~19:40Z: label caches, gate pins, G-SUITE on tree_recov, mint, T7_s0 + T7_s1 for 3,000 steps). Port of run_t6_prelaunch.py + run_t6_train_chain.py.
Phases (each step writes C:/Users/Admin/deepbank/done_t7/<step>.done; a relaunch skips finished steps; the chain stops at the first failure and writes t7_chain.rc):
  0  (two CPU threads, beside the label caches)  A: tree identity -> G-EVAL -> G-CKPT (ckptproc, resume smoke) -> assemble;   B: G-SUITE (both trees, file by file) -> compare
  1  wait for done_t7/cache_s0.done and cache_s1.done (kit7/t7_cache.py), then argv verify (t7_argv.py)
  2  prelaunch, GPU under the shared lock through fastlock_run.py (poll 0.05 s): per arm the T7 selfcheck smoke (tree_recov, runs/T7_sK/selfcheck) and the card's build check (tree_recov under T6's argv
     with label human == T6's selfcheck, field by field)
  3  DRY mint per arm (CPU, --no-merge-record into a /dry_ gate dir; every required check but C-MERGE must pass), then the real mint T7_s0, T7_s1 (memory gate 10 GiB, OOM retry with the traceback-chain detector)
  4  train T7_s0, then T7_s1 (t7_arm_run.py through fastlock_run.py, memory gate 8 GiB), each followed by the run-record check; ARM_DONE at C:/Users/Admin/lever3/runs/T7_sK/ARM_DONE
Every heavy step first waits for free commit (two readings 60 s apart) and a host MemoryError retries after 600 s (at most 6 times). A CUDA out-of-memory is not retried."""
import ctypes, json, os, subprocess, sys, threading, time

sys.dont_write_bytecode = True
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_t7"
LOGS = R + "/t7_logs"
os.makedirs(DONE, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def wait_commit(name, need, max_s=24 * 3600):
    t0, prev = time.time(), False
    while True:
        fc = free_commit_gib()
        if fc >= need and prev:
            say(f"{name}: free commit {fc:.1f} GiB (need {need}) after {time.time() - t0:.0f} s of waiting")
            return
        prev = fc >= need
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


_T0 = {}   # step name -> wall time its (last) attempt started; a check can refuse records older than its own run


def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,)):
    """ok_rc: the return codes after which `check` decides (default 0 only). The dry mint REFUSES by design (rc 1: no --merge-record, so C-MERGE and C-MD5
    cannot pass there), so its step passes ok_rc=(0, 1) and lets dry_ok read checks.json (fresh, written by this attempt) to decide."""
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
        wait_commit(name, need)
        say(f"step {name}: {' '.join(argv)}" + (f" (out-of-memory retry {attempt})" if attempt else ""))
        start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        _T0[name] = time.time()
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if rc != 0 and host_oom(log_path, start) and attempt < OOM_RETRIES:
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


def rec_ok(name):
    def chk():
        p = f"{KIT7}/records/{name}.json"
        if not os.path.isfile(p):
            return f"no record {p}"
        d = json.load(open(p, encoding="utf-8"))
        return None if d.get("pass") is True else f"record {name} does not read pass: {d.get('problems')}"
    return chk


def phase0_a():
    step("tree_identity", [KIT7 + "/t7_tree.py"], f"{LOGS}/tree_identity.log", 1.0)
    for it, need in (("eval", 3.0), ("ckptproc", 3.0), ("resume", 8.0)):
        step(f"rec_{it}", [KIT7 + "/t7_records.py", it], f"{LOGS}/rec_{it}.log", need, check=rec_ok(it))
    step("rec_assemble", [KIT7 + "/t7_records.py", "assemble"], f"{LOGS}/rec_assemble.log", 1.0,
         check=lambda: None if os.path.isfile(f"{KIT7}/records/geval_t7.json") and os.path.isfile(f"{KIT7}/records/gckpt_t7.json") else "no assembled records")
    step("test_db_gate_copy", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT7 + "/test_db_gate_copy.py", "--basetemp=" + R + "/t7_test_bt_db"], f"{LOGS}/test_db_gate_copy.log", 3.0,
         check=lambda: None if " passed" in open(f"{LOGS}/test_db_gate_copy.log", encoding="utf-8", errors="replace").read()[-400:] and " failed" not in open(f"{LOGS}/test_db_gate_copy.log", encoding="utf-8", errors="replace").read()[-400:] else "test_db_gate_copy not green")
    step("t7_mutants", [KIT7 + "/run_t7_mutants.py"], f"{LOGS}/t7_mutants.log", 3.0,
         check=lambda: None if "ALL RED" in open(f"{KIT7}/MUTANTS_RESULT.txt", encoding="utf-8").read() else "T7 mutants not all RED")


def phase0_b():
    step("suite_run", [KIT7 + "/t7_suite.py", "run", "--workers", "3"], f"{LOGS}/suite_run.log", 3.0)
    step("suite_compare", [KIT7 + "/t7_suite.py", "compare"], f"{LOGS}/suite_compare.log", 3.0, check=rec_ok("gsuite_t7"))


def wait_caches_running(min_age_s=600, cap_s=4 * 3600):
    """the label caches are the long pole and their data build is the memory peak: the CPU records and the suite start only once BOTH cache children (t7_cache.py --child write sK) have been alive
    for min_age_s (or the cache is done), so the 3 GiB gates of the suite workers cannot starve the 6 GiB gate of a cache job. Gives up waiting after cap_s."""
    import psutil
    t0 = time.time()
    while time.time() - t0 < cap_s:
        ok = 0
        for s in (0, 1):
            if os.path.isfile(f"{DONE}/cache_s{s}.done"):
                ok += 1
                continue
            for p in psutil.process_iter(["cmdline", "create_time"]):
                c = " ".join(p.info["cmdline"] or [])
                if "t7_cache.py" in c and "--child" in c and f" s{s} " in (c + " ") and time.time() - p.info["create_time"] >= min_age_s:
                    ok += 1
                    break
        if ok == 2:
            say("both cache jobs are past their data build (or done): starting the records and the suite")
            return
        time.sleep(60)
    say(f"cache jobs not both running after {cap_s} s: starting the records and the suite anyway")


def main():
    say("T7 CHAIN start")
    errs = []

    def guarded(fn, tag):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            errs.append(f"{tag}: {e}")
            say(f"ZZ T7 CHAIN FAIL ZZ {tag}: {e}")
    wait_caches_running()
    ts = [threading.Thread(target=guarded, args=(phase0_a, "records")), threading.Thread(target=guarded, args=(phase0_b, "suite"))]
    [t.start() for t in ts]
    try:
        say("waiting for both label caches")
        while not (os.path.isfile(f"{DONE}/cache_s0.done") and os.path.isfile(f"{DONE}/cache_s1.done")):
            if errs:
                break
            time.sleep(60)
        if not errs:
            step("argv_verify", [KIT7 + "/t7_argv.py", "verify"], f"{LOGS}/argv_verify.log", 0.5)
            for s in (0, 1):
                arm, t6 = f"T7_s{s}", f"T6_s{s}"
                step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT7 + "/t7_gpu_smoke.py", f"{L3}/runs/{arm}/argv.json", "--sc-dir", f"{L3}/runs/{arm}/selfcheck",
                                      "--out", f"{L3}/runs/{arm}/gpu_smoke", "--job", f"t7-smoke-{arm}", "--wait", "43200"], f"{LOGS}/smoke_{arm}.log", 8.0, gpu=True,
                     extra_env={"FASTLOCK_POLL_S": "0.05"}, check=lambda arm=arm: None if (json.load(open(f"{L3}/runs/{arm}/gpu_smoke/GPU_SMOKE.json")).get("status") == "PASS") else f"smoke {arm} not PASS")
                step(f"buildcheck_run_{t6}", [KIT3 + "/fastlock_run.py", KIT7 + "/t7_gpu_smoke.py", f"{L3}/runs/{t6}/argv.json", "--sc-dir", f"{L3}/runs/{arm}/buildcheck",
                                              "--out", f"{L3}/runs/{arm}/buildcheck_smoke", "--job", f"t7-buildcheck-{t6}", "--wait", "43200"], f"{LOGS}/buildcheck_run_{t6}.log", 8.0, gpu=True,
                     extra_env={"FASTLOCK_POLL_S": "0.05"}, check=lambda arm=arm: None if (json.load(open(f"{L3}/runs/{arm}/buildcheck_smoke/GPU_SMOKE.json")).get("status") == "PASS") else f"build-check smoke {arm} not PASS")
                step(f"buildcheck_cmp_{t6}", [KIT7 + "/t7_buildcheck.py", "compare", str(s)], f"{LOGS}/buildcheck_cmp_{t6}.log", 0.5)
    except Exception as e:  # noqa: BLE001
        errs.append(f"prelaunch: {e}")
        say(f"ZZ T7 CHAIN FAIL ZZ prelaunch: {e}")
    [t.join() for t in ts]
    if errs:
        say(f"ZZ T7 CHAIN FAIL ZZ {errs}")
        return 1
    try:
        for s in (0, 1):
            arm = f"T7_s{s}"
            gd = f"{L3}/runs/{arm}/gate/dry_check"
            step(f"dry_{arm}", [KIT7 + "/t7_chk.py", "mint", arm, "--no-merge-record", "--dry-gate-dir", gd], f"{LOGS}/dry_{arm}.log", 6.0,
                 check=lambda gd=gd, arm=arm: dry_ok(gd, arm, _T0.get(f"dry_{arm}")), ok_rc=(0, 1))
        for s in (0, 1):
            arm = f"T7_s{s}"
            tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
            step(f"mint_{arm}", [KIT7 + "/t7_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log", 10.0, check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
        for s in (0, 1):
            arm = f"T7_s{s}"
            step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT7 + "/t7_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log", 8.0, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},
                 check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
    except Exception as e:  # noqa: BLE001
        say(f"ZZ T7 CHAIN FAIL ZZ {e}")
        return 1
    say("ZZ T7 CHAIN DONE ZZ")
    return 0


def dry_ok(gd, arm, t0=None):
    """the dry mint (no C-MERGE) wrote checks.json: every required check passes except C-MERGE and C-MD5 (C-MD5 accepts the union md5 only when C-MERGE passed; both belong to the real mint).
    Since 2026-12-04 (the step now accepts the dry mint's by-design rc 1): checks.json must be written by THIS attempt (mtime >= t0, when t0 is given), and C-MERGE / C-MD5 may fail
    ONLY in their no-merge-record form: C-MERGE's sole problem is the missing --merge-record, C-MD5's union_md5 is null and its sole problem is the train md5 outside the corpus/tenk set."""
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
    sys.path.insert(0, KIT7)
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_t7_chain", KIT7 + "/dscale10k_check_t7.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    miss = [c for c in m.required_checks(arm, "B") if c not in ("C-MERGE", "C-MD5") and not (ck.get(c) or {}).get("pass")]
    return None if not miss else f"dry mint: checks not PASS: {miss}"


if __name__ == "__main__":
    sys.exit(main())
