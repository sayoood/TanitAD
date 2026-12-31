"""run_t6_train_chain.py -- DEEPBANK after the prelaunch (run_t6_prelaunch.py): waits for C:/Users/Admin/deepbank/prelaunch.rc, requires
prelaunch/PRELAUNCH.json pass == True, then mints T6_s0 and T6_s1 (kit2/db_chk.py mint, which runs prep; the token is never hand-written) and trains
T6_s0 then T6_s1 (kit2/db_arm_run.py: control b4, the token, the checker's `run`, under the shared GPU lock it takes itself). Each step writes
C:/Users/Admin/deepbank/done_t6/<step>.done; a relaunch skips finished steps. Stops at the first failure. Ends with t6_chain.rc.
Memory (2026-12-02, after mint_T6_s1 died in C-MERGE's rebuild with `_ArrayMemoryError: Unable to allocate 22.0 MiB` while the shared box was at its
commit limit): each step first waits for two readings 60 s apart at or above its free-commit need (mint 10.0 GiB, train 8.0 GiB); a step whose log holds
a host MemoryError in its final traceback chain is retried after 600 s, at most 6 times (the AM3 rule of the bank driver). A CUDA out-of-memory is NOT retried."""
import ctypes, json, os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"  # fastlock_run.py: the lock helper polls every 2 s (run 2, 2026-12-02)
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_t6"
os.makedirs(DONE, exist_ok=True)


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
            say(f"ZZ T6 CHAIN FAIL ZZ {name}: free commit {fc:.1f} GiB < {need} for {max_s} s")
            sys.exit(3)
        time.sleep(60)


def host_oom(log_path, start=0):
    """True when this attempt's output (the log's bytes from `start`, the size before the attempt; at most the last 8,000 characters) holds a host MemoryError anywhere in its
    traceback chain (Python can mask it: mint_T6_s1's MemoryError inside zipfile was followed by `ValueError: I/O operation on closed file`),
    and no CUDA out-of-memory."""
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            tail = f.read().decode("utf-8", errors="replace")[-8000:]
    except OSError:
        return False
    lines = [ln.strip() for ln in tail.splitlines()]
    host = any(ln == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln for ln in lines)
    return host and not any("CUDA out of memory" in ln for ln in lines)


NEED = {"mint": 10.0, "train": 8.0}      # mint: C-MERGE rebuilds the 2.04 GB v9 union in memory (two OOM deaths at 6 GiB-class headroom)
OOM_RETRIES, OOM_COOLDOWN_S = 6, 600


def step(name, argv, log_path, check=None):
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done already, skipped")
        return
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for attempt in range(OOM_RETRIES + 1):
        wait_commit(name, NEED[name.split("_")[0]])
        say(f"step {name}: {' '.join(argv)}" + (f" (out-of-memory retry {attempt})" if attempt else ""))
        start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0 and host_oom(log_path, start) and attempt < OOM_RETRIES:
            say(f"step {name}: rc {rc}, the log ends in a host MemoryError; retry after {OOM_COOLDOWN_S} s")
            time.sleep(OOM_COOLDOWN_S)
            continue
        break
    bad = check() if check else None
    if rc != 0 or bad:
        say(f"ZZ T6 CHAIN FAIL ZZ {name} rc={rc} {bad or ''} (log {log_path})")
        sys.exit(1)
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    say(f"step {name}: rc 0")


say("waiting for prelaunch.rc")
while not os.path.isfile(R + "/prelaunch.rc"):
    time.sleep(60)
pre = json.load(open(R + "/prelaunch/PRELAUNCH.json")) if os.path.isfile(R + "/prelaunch/PRELAUNCH.json") else {}
if pre.get("pass") is not True:
    say(f"ZZ T6 CHAIN FAIL ZZ prelaunch not PASS: {pre.get('stopped')}")
    sys.exit(1)
say("prelaunch PASS")
for s in (0, 1):
    arm = f"T6_s{s}"
    tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
    step(f"mint_{arm}", [KIT2 + "/db_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log",
         check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
for s in (0, 1):
    arm = f"T6_s{s}"
    step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT2 + "/db_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log",
         check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
say("ZZ T6 CHAIN DONE ZZ")
