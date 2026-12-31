"""run_replays.py -- PREREG_OFFSET_PROBE.md: the two CPU replays (T6_s0 then T6_s1, aged P30, argv of record) under the dev-box memory gate.
A replay is done when its record holds all 1,271 windows (a crash after the pre-roll, in the main phase, keeps the record). A replay
stopped by memory (guard kill below 1.0 GiB free commit) waits 600 s and retries, up to 6 times; any other incomplete run stops."""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
STAGE = "F:/TanitAD-scratch/rollhist/deepbank/read/work/stage"
N_WIN, TRIES, COOL = 1271, 6, 600


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tf", ctypes.c_ulonglong),
                ("af", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_gib():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.af / 2 ** 30


def say(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def n_rec(path):
    try:
        return len(np.load(path)["ci"])
    except (OSError, ValueError, KeyError):
        return 0


os.makedirs(NR + "/replay", exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1")
for s in ("s0", "s1"):
    rec = f"{NR}/replay/REC_T6_{s}.npz"
    for attempt in range(1, TRIES + 1):
        if n_rec(rec) == N_WIN:
            break
        waited = 0
        while free_gib() < 12.5:
            time.sleep(60)
            waited += 60
        say(f"T6_{s} attempt {attempt}: start (free {free_gib():.2f} GiB, waited {waited} s)")
        log = open(f"{NR}/replay/replay_T6_{s}.log", "a", encoding="utf-8")
        p = subprocess.Popen([PY, "-I", NR + "/offset_replay.py", f"{STAGE}/I10T6_RR50E1P30_{s}/argv.txt", f"{NR}/replay/out_T6_{s}", rec],
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        killed, low = False, 99.0
        while p.poll() is None:
            f = free_gib()
            low = min(low, f)
            if f < 1.0:
                p.kill()
                killed = True
                break
            time.sleep(2)
        rc = p.wait()
        log.close()
        n = n_rec(rec)
        say(f"T6_{s} attempt {attempt}: rc {rc} killed {killed} min free {low:.2f} GiB recorded {n}")
        if n == N_WIN:
            break
        if not killed:
            say(f"ZZ REPLAY FAIL ZZ T6_{s} rc {rc} recorded {n}")
            sys.exit(1)
        time.sleep(COOL)
    else:
        say(f"ZZ REPLAY FAIL ZZ T6_{s} stopped by memory {TRIES} times")
        sys.exit(1)
say("ZZ REPLAYS DONE ZZ")
