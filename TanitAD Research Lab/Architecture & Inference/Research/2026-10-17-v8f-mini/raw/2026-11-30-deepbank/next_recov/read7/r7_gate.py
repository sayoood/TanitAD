"""r7_gate.py -- the commit gate of the recov_v1 read (dev box, shared, tight commit limit; memory notes devbox-commit-limit-oom, dump-memgate-stalls-on-commit).
Every heavy step here (pytest, rollout, replay, read, identity run) starts only after TWO readings of free commit >= its floor, 60 s apart; while it runs, free commit below
`kill_gib` kills ITS OWN process tree (never anyone else's); a step stopped by memory (guard kill, MemoryError / "Unable to allocate" in its own log since this attempt) is
"not yet run" and is retried after a cool-down, as deepbank/read/db_read_seq.py run_mem does.  No other file or process is touched."""
import ctypes
import subprocess
import time


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_gib():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def now():
    return time.strftime("%FT%TZ", time.gmtime())


def wait_free(floor_gib, max_wait_s, gap_s=60, reader=None, sleeper=None):
    """block until two consecutive readings (gap_s apart) are both >= floor_gib.  Returns (second_reading, waited_s); raises TimeoutError after max_wait_s."""
    reader, sleeper = reader or free_gib, sleeper or time.sleep
    t0, waited = time.time(), 0.0
    while True:
        v1 = reader()
        if v1 >= floor_gib:
            sleeper(gap_s)
            v2 = reader()
            if v2 >= floor_gib:
                return round(v2, 2), round(waited + gap_s)
            sleeper(gap_s)      # 2026-12-05: a low SECOND reading also waits gap_s before the next first reading (as the test of this gate states; it re-read at once)
        else:
            sleeper(gap_s)
        waited = time.time() - t0
        if waited > max_wait_s:
            raise TimeoutError(f"free commit stayed below {floor_gib} GiB for {max_wait_s} s")


def run_guarded(cmd, logf, cwd, floor_gib, kill_gib, max_wait_s, env=None, guard=True, log=print, gap_s=60):
    """-> dict(rc, killed, wall_s, min_free_gib, start_free_gib, waited_s).  The process is started with stdin NUL, stdout+stderr appended to logf."""
    fg, waited = wait_free(floor_gib, max_wait_s, gap_s)
    log(f"{now()} start (free {fg} GiB, waited {waited} s): {' '.join(cmd)}")
    t0, lo, killed = time.time(), 1e9, None
    with open(logf, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            v = free_gib()
            lo = min(lo, v)
            if guard and v < kill_gib:
                killed = f"free commit {v:.2f} GiB < {kill_gib}"
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)   # this step's own process tree
                break
            time.sleep(5)
        rc = p.wait()
    return {"rc": rc, "killed": killed, "wall_s": round(time.time() - t0, 1), "min_free_gib": round(lo, 2), "start_free_gib": fg, "waited_s": waited}


def tail(p, n=1500):
    try:
        return open(p, encoding="utf-8", errors="replace").read()[-n:]
    except OSError:
        return ""


def host_oom(out):
    if "CUDA out of memory" in out:
        return False
    return any(ln.strip() == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln for ln in out.splitlines())


def run_mem(cmd, logf, cwd, floor_gib, kill_gib, max_wait_s, tries=6, cool_s=600, env=None, on_retry=None, log=print, sleeper=None, runner=None):
    """run_guarded with the memory retry: stopped by memory = not yet run; wait cool_s and rerun, up to `tries`.  Returns (result_dict, retries_list) or raises RuntimeError after `tries`."""
    sleeper, runner = sleeper or time.sleep, runner or run_guarded
    retries = []
    for attempt in range(1, tries + 1):
        n0 = len(tail(logf, 10**9))
        r = runner(cmd, logf, cwd, floor_gib, kill_gib, max_wait_s, env=env, log=log)
        # 2026-12-05: host OOM only on rc 1 (the exit code of an uncaught MemoryError). Any other non-zero rc is an ordinary failure of the step and is returned, never
        # retried, even when its log mentions memory (the gate's test: "an ordinary failure is returned, never retried"; it was rc != 0, as db_read_seq.py's run_mem).
        oom = r["rc"] == 1 and host_oom(tail(logf, 10**9)[n0:][-8000:])
        if not (r["killed"] or oom):
            return r, retries
        entry = {"attempt": attempt, "rc": r["rc"], "killed": r["killed"], "host_oom": oom, "wall_s": r["wall_s"], "min_free_gib": r["min_free_gib"], "retry_in_s": cool_s}
        retries.append(entry)
        if on_retry:
            on_retry(entry)
        log(f"{now()} attempt {attempt}: stopped by memory (killed {r['killed']}, host OOM {oom}); retry in {cool_s} s")
        sleeper(cool_s)
    raise RuntimeError(f"STOP_MEMORY_{tries}X")
