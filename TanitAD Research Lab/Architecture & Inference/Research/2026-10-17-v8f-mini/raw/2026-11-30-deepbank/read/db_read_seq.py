"""db_read_seq.py -- the DEEPBANK read sequence, unattended, stopping at the first failure (port of lever 3's read_seq.py; card PREREG_V8F_DEEPBANK_DRAFT sections 5 and 6).
 1. pytest -q test_db_read.py, the WHOLE file: every test must pass and none may skip (the engine tests skip below 12 GB of free commit).
 2. (lever 3's step 2, the RH plumbing, is dropped: the identity control run by db_identity_run.py replaces it as the end-to-end control of the ported read.)
 3. the 4 rollouts (db_roll.py T6_sK AGE), one at a time, aged first, guarded as in lever 3 (own process tree killed below --kill-gib free commit; partial folder deleted; max 3 kills).
    The D3K and D9K dumps are NOT rolled: lever 3's, read in place.
 4. the reads: db_read.py stage (junctions under work/stage: T6 from deepbank/read/out/t1, D3K/D9K/RH from lever 3, read-only), aged (primary T6 - D3K aged, STRATEGIC, age-cost, beside T6 - D9K),
    frozen --run, decide for each age.
 5. db_names.py applies the names of card section 6 mechanically -> read/NAMES.json (the MM checks them against the result files before any report).
Every step first waits until free commit >= --start-gib (12 h at most per step). Record read/READ_SEQ.json; final status in read/READ_SEQ.done."""
import argparse, ctypes, glob, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
OUT_T1 = HERE + "/out/t1"
ARMS = ["T6_s0", "T6_s1"]
FORM = {"fresh": "RR50E1", "aged": "RR50E1P30"}
DELLOG = HERE + "/DELETIONS.log"


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_gib():
    m = MS(); m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def now():
    return time.strftime("%FT%TZ", time.gmtime())


ap = argparse.ArgumentParser()
ap.add_argument("--start-gib", type=float, default=12.5)
ap.add_argument("--kill-gib", type=float, default=1.0)
ap.add_argument("--wait-s", type=int, default=12 * 3600)
ap.add_argument("--pytest-gib", type=float, default=14.0)      # the test file's engine fixture checks 12 GB itself, a few seconds in
ap.add_argument("--pytest-tries", type=int, default=24)
ap.add_argument("--pytest-retry-s", type=int, default=600)
a = ap.parse_args()
REC, DONE = HERE + "/READ_SEQ.json", HERE + "/READ_SEQ.done"
assert not os.path.exists(DONE), f"{DONE} exists: a previous sequence finished; move it aside first"
rec = {"start_utc": now(), "steps": []}


def dump():
    json.dump(rec, open(REC, "w"), indent=1)


def log(s):
    print(f"{now()} {s}", flush=True)


def finish(status):
    rec["status"], rec["end_utc"] = status, now()
    dump()
    open(DONE, "w").write(f"{now()} {status}\n")
    log(f"ZZ READ-SEQ {status} ZZ")
    sys.exit(0 if status == "READS_DONE" else 1)


def wait_mem(step):
    t0 = time.time()
    while free_gib() < a.start_gib:
        if time.time() - t0 > a.wait_s:
            finish(f"STOP_WAITED_OUT {step}")
        time.sleep(60)
    return round(free_gib(), 2), round(time.time() - t0)


def run(step, cmd, logf, guard=False):
    """run cmd (stdout+stderr -> logf); with guard, kill it if free commit < kill-gib. returns (rc, killed, wall_s, min_free)"""
    fg, waited = wait_mem(step)
    log(f"{step}: start (free {fg} GiB, waited {waited} s): {' '.join(cmd)}")
    t0, lo, killed = time.time(), 1e9, None
    with open(logf, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            v = free_gib(); lo = min(lo, v)
            if guard and v < a.kill_gib:
                killed = f"free commit {v:.2f} GiB < {a.kill_gib}"
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                break
            time.sleep(5)
        rc = p.wait()
    return rc, killed, round(time.time() - t0, 1), round(lo, 2), fg, waited


def tail(p, n=1500):
    try:
        return open(p, encoding="utf-8", errors="replace").read()[-n:]
    except OSError:
        return ""


# ---- 1. the whole test file
# MM 2026-11-30 (attempt 2): attempt 1 started at 12.54 GiB free and another session's training job took ~14 GB three seconds later, so the
# three engine tests skipped on their own 12 GB guard. A skip whose reason is ONLY that memory guard is "not yet run", not a failure: wait
# and run the whole file again (the pass bar is unchanged: every test passes, none skips). Any other skip, failure or error still stops.
bt = HERE + "/tmp_pytest_seq"
lf = HERE + "/read_seq_pytest.log"
MEMSKIP = "free commit below 12 GB (the brief guard)"
for attempt in range(1, a.pytest_tries + 1):
    a_start, a.start_gib = a.start_gib, max(a.start_gib, a.pytest_gib)
    n0 = len(tail(lf, 10**7))
    rc, _, w, lo, fg, wt = run("pytest", [PY, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", bt, "-rs", "test_db_read.py"], lf)
    a.start_gib = a_start
    out = tail(lf, 10**7)[n0:]
    last = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    summ = last[-1] if last else ""
    skips = [ln for ln in out.splitlines() if ln.startswith("SKIPPED")]
    ok = bool(rc == 0 and re.search(r"\d+ passed", summ) and not re.search(r"failed|skipped|error", summ))
    memonly = bool(rc == 0 and skips and all(MEMSKIP in s for s in skips) and not re.search(r"failed|error", summ))
    if os.path.isdir(bt):
        shutil.rmtree(bt)                                   # own pytest basetemp
    rec["steps"].append({"step": "pytest", "attempt": attempt, "rc": rc, "summary": summ, "skips": skips, "wall_s": w, "start_free_gib": fg,
                         "min_free_gib": lo, "pass": ok, "memory_guard_skip_only": memonly}); dump()
    if ok:
        break
    if not memonly:
        finish("STOP_PYTEST " + summ)
    log(f"pytest attempt {attempt}: engine tests skipped on the memory guard only; retry in {a.pytest_retry_s} s")
    time.sleep(a.pytest_retry_s)
else:
    finish(f"STOP_PYTEST_MEMSKIP_{a.pytest_tries}X " + summ)

# ---- 3. the 4 rollouts, aged first
kills = 0
for age in ("aged", "fresh"):
    for arm in ARMS:
        key = f"I10{arm.split('_')[0]}_{FORM[age]}_{arm.split('_')[1]}"
        d = f"{OUT_T1}/{key}"
        lf = HERE + f"/read_seq_roll_{arm}_{age}.log"
        while True:
            if os.path.isfile(d + "/T1_DONE"):
                rec["steps"].append({"step": f"roll_{arm}_{age}", "skipped": "T1_DONE"}); dump()
                break
            rc, killed, w, lo, fg, wt = run(f"roll_{arm}_{age}", [PY, "-I", HERE + "/db_roll.py", arm, age], lf, guard=True)
            t = tail(lf, 2500)
            st = {"step": f"roll_{arm}_{age}", "rc": rc, "killed": killed, "wall_s": w, "min_free_gib": lo, "start_free_gib": fg, "waited_s": wt,
                  "dump_line": ([ln for ln in t.splitlines() if " dump_files " in ln] or [None])[-1]}
            if killed:
                kills += 1
                assert d.startswith(OUT_T1 + "/I10") and os.path.isdir(d), d
                n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
                shutil.rmtree(d)                            # own partial rollout of a killed run (re-created by the retry)
                open(DELLOG, "a", encoding="utf-8").write(f"{now()}  {d}  {n} B  (own partial rollout killed by the read_seq memory guard; retried)\n")
                st["deleted_partial"] = d
                rec["steps"].append(st); dump()
                if kills >= 3:
                    finish(f"STOP_KILLED_3X {arm} {age}")
                continue
            if rc != 0 and "memory guard" in t[-600:]:
                st["refused"] = "memory guard"; rec["steps"].append(st); dump()
                time.sleep(300)
                continue
            st["pass"] = rc == 0 and os.path.isfile(d + "/T1_DONE")
            rec["steps"].append(st); dump()
            log(f"roll {arm} {age}: rc {rc} T1_DONE {os.path.isfile(d + '/T1_DONE')} wall {w} s")
            if not st["pass"]:
                finish(f"STOP_ROLL {arm} {age}")
            break

# ---- 4. the reads
# MM 2026-12-02: the identity control's aged read was killed at 0.02 GiB free when other sessions' jobs started 11 s after it. The two
# heavy reads now run guarded; a read stopped by memory (guard kill below --kill-gib, or MemoryError / "Unable to allocate" in its own log
# since this attempt) is "not yet run": wait MEM_COOL_S, pass the gate again, rerun, up to MEM_TRIES. Any other rc is returned as before.
MEM_TRIES, MEM_COOL_S = 6, 600


def host_oom(out):
    if "CUDA out of memory" in out:
        return False
    return any(ln.strip() == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln
               for ln in out.splitlines())


def run_mem(step, cmd, logf):
    for attempt in range(1, MEM_TRIES + 1):
        n0 = len(tail(logf, 10**9))
        r = run(step, cmd, logf, guard=True)
        rc, killed = r[0], r[1]
        oom = rc != 0 and host_oom(tail(logf, 10**9)[n0:][-8000:])
        if not (killed or oom):
            return r
        rec["steps"].append({"step": step, "attempt": attempt, "rc": rc, "killed": killed, "host_oom": oom, "wall_s": r[2], "min_free_gib": r[3],
                             "start_free_gib": r[4], "retry_in_s": MEM_COOL_S}); dump()
        log(f"{step} attempt {attempt}: stopped by memory (killed {killed}, host OOM {oom}); retry in {MEM_COOL_S} s")
        time.sleep(MEM_COOL_S)
    finish(f"STOP_MEMORY_{MEM_TRIES}X {step}")


lf = HERE + "/read_seq_reads.log"
STG = HERE + "/work/stage"
rc, *_ = run("stage", [PY, "-I", HERE + "/db_read.py", "stage", "--stage", STG, "--t6-t1", OUT_T1], lf)
rec["steps"].append({"step": "stage", "rc": rc, "pass": rc == 0}); dump()
if rc:
    finish("STOP_STAGE")
rc, _, w, *_ = run_mem("aged_read", [PY, "-I", HERE + "/db_read.py", "aged", "--stage", STG, "--out", HERE + "/RESULT_AGED.json"], lf)
rec["steps"].append({"step": "aged_read", "rc": rc, "wall_s": w, "out": "read/RESULT_AGED.json", "pass": rc == 0}); dump()
if rc:
    finish("STOP_AGED_READ rc %d (2 = a control failed)" % rc)
FZ = HERE + "/work/frozen"
rc, _, w, *_ = run_mem("frozen_read", [PY, "-I", HERE + "/db_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"], lf)
rec["steps"].append({"step": "frozen_read", "rc": rc, "wall_s": w, "pass": rc == 0}); dump()
if rc:
    finish("STOP_FROZEN_READ")
for age in ("fresh", "aged"):
    q3 = sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True))
    hw = sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))
    if len(q3) != 1 or len(hw) != 1:
        rec["steps"].append({"step": f"decide_{age}", "q3": q3, "hw": hw, "pass": False}); dump()
        finish(f"STOP_DECIDE_INPUTS {age}")
    out = HERE + f"/RESULT_{age.upper()}_DECIDE.json"
    rc, *_ = run(f"decide_{age}", [PY, "-I", HERE + "/db_read.py", "decide", "--q3", q3[0], "--hw", hw[0], "--out", out], lf)
    rec["steps"].append({"step": f"decide_{age}", "rc": rc, "q3": q3[0], "hw": hw[0], "out": out, "pass": rc == 0}); dump()
    if rc:
        finish(f"STOP_DECIDE {age}")
# ---- 5. the names of card section 6, applied mechanically (Amendment 5); the MM checks them against the result files before reporting
rc, *_ = run("names", [PY, "-I", HERE + "/db_names.py", "--aged", HERE + "/RESULT_AGED.json", "--fresh", HERE + "/RESULT_FRESH_DECIDE.json",
                       "--aged-frozen", HERE + "/RESULT_AGED_DECIDE.json", "--out", HERE + "/NAMES.json"], lf)
nm = json.load(open(HERE + "/NAMES.json")) if rc == 0 and os.path.isfile(HERE + "/NAMES.json") else {}
rec["steps"].append({"step": "names", "rc": rc, "name": nm.get("name"), "why": nm.get("why"), "pass": rc == 0}); dump()
if rc:
    finish("STOP_NAMES")
finish("READS_DONE")
