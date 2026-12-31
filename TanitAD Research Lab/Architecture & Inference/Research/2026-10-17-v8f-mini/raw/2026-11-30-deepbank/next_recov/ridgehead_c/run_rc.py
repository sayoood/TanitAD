"""run_rc.py -- the PREREG_RIDGEHEAD_C sequence (adapted from ridgehead_w/run_rw.py), unattended, memory-gated.  CPU only; one heavy job at a time; skip-done; no GPU, no training, no fit.
  0. P0 (the prereg's sha256).   1. RW's inputs exist (its four rollouts' T1_DONE, its record, its two readout files).   2. RC's readout files (make_rc_readout.py; skip if present).   3. argv rule (rc_roll.py --diff).
  4. the 4 rollouts (aged s0, s1, fresh s0, s1; rc_roll.py RC_sK AGE; skip-done by T1_DONE).   5. rc_engine.py (beside; a failure never blocks).   6. rc_read.py -> RESULT_RC.json.
Memory guard of ridgehead_w/run_rw.py: a job starts only with START_GIB free commit on three polls 30 s apart; the job's own process tree is stopped (taskkill /T on its own PID) above its cap or when free commit falls below KILL_GIB;
a stopped job is retried after a pause (the cap rises once).  Writes out/rc.rc (`RC <n> <status>`), log lines on stdout.   usage: python -I -X utf8 run_rc.py [--start-gib 10.2] [--kill-gib 6.0]"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
OUT = HERE + "/out"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
T = HERE + "/tmp"
LOCK = "C:/Users/Admin/deepbank/sup/rc_run.lock"
PREREG, PREREG_SHA = HERE + "/PREREG_RIDGEHEAD_C.md", "fe1cf224a188f10fc93b6998a36e2732f18f45a8a3f89e1a227eff80dfc022de"
RW_T1, RW_OUT = NR + "/ridgehead_w/out/t1", NR + "/ridgehead_w/out"
FORM = {"aged": "RR50E1P30", "fresh": "RR50E1"}
START_GIB, KILL_GIB = 10.2, 6.0
CAPS, CAP_I = (7.0, 9.0), [0]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", TMP=T, TEMP=T)


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]


def free():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def wait_free(need, poll=30):
    ok = 0
    while ok < 3:
        ok = ok + 1 if free() >= need else 0
        if ok < 3:
            time.sleep(poll)


def tree_gib(pid):
    n = 0
    try:
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try:
                n += q.memory_info().private
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return n / 2**30


def capped(cmd, lg, start_gib, kill_gib, cwd=NR):
    """one guarded job -> {rc, killed}; only the job's own tree is ever stopped"""
    cap = CAPS[CAP_I[0]]
    wait_free(start_gib)
    t0, peak, why = time.time(), 0.0, None
    with open(lg, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak, v = max(peak, tree_gib(p.pid)), free()
            why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {kill_gib}" if v < kill_gib else None
            if why:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                break
            time.sleep(1.0)
        rc = p.wait()
    if why and why.startswith("own") and CAP_I[0] < len(CAPS) - 1:
        CAP_I[0] += 1
    say(f"  own peak {peak:.2f} GiB, {time.time() - t0:.0f} s, rc {rc}" + (f", stopped: {why}" if why else ""))
    return {"rc": rc, "killed": why}


def step(name, cmd, done, a, tries=40, light=False):
    """run cmd until done() is true; a memory-guard stop is retried after 120 s; a failure that is not the guard's stops the step"""
    for att in range(tries):
        if done():
            say(f"{name}: done (skip)")
            return True
        lg = f"{OUT}/{name}.att{att}.log"
        say(f"{name}: attempt {att}, free {free():.1f} GiB")
        r = capped(cmd, lg, 1.0 if light else a.start_gib, 0.5 if light else a.kill_gib)
        if r["killed"]:
            say(f"{name}: stopped by the memory guard ({r['killed']}), pause 120 s")
            time.sleep(120)
            continue
        t = open(lg, encoding="utf-8", errors="replace").read()
        if r["rc"] == 0 and done():
            say(f"{name}: ok {t.strip().splitlines()[-1][:200] if t.strip() else ''}")
            return True
        if any(x in t for x in ("MemoryError", "Unable to allocate", "DefaultCPUAllocator", "WinError 1455", "paging file")):
            say(f"{name}: memory, pause 600 s")
            time.sleep(600)
            continue
        say(f"{name}: rc {r['rc']} {t[-900:]!r}")
        return False
    return False


def finish(status, rc):
    open(OUT + "/rc.rc", "w").write(f"RC {rc} {status}\n")
    say(f"ZZ RC {status} ZZ")
    return rc


def py(script, *args):
    return [PY, "-I", "-X", "utf8", HERE + "/" + script, *args]


def rw_inputs_ok(rw_t1=None, rw_out=None):
    """RW's four rollouts (T1_DONE), its two replay records and its two readout files exist: RC's primary control and RC's readout are built from them"""
    rw_t1, rw_out = rw_t1 or RW_T1, rw_out or RW_OUT
    ok = all(os.path.isfile(f"{rw_t1}/I10RGW_{FORM[age]}_s{k}/T1_DONE") for age in FORM for k in (0, 1))
    return bool(ok and all(os.path.isfile(f"{rw_out}/readout_s{k}.npz") and os.path.isfile(f"{rw_out}/replay/REC_RW_s{k}.npz") for k in (0, 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=START_GIB)
    ap.add_argument("--kill-gib", type=float, default=KILL_GIB)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(T, exist_ok=True)
    try:
        pid = int(open(LOCK).read().split()[0])
        alive = any("run_rc.py" in c for c in psutil.Process(pid).cmdline())
    except (OSError, ValueError, IndexError, psutil.Error):
        alive = False
    if alive:
        say("another copy runs, exit")
        return 3
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    open(LOCK, "w").write(str(os.getpid()))
    # 0. P0
    if hashlib.sha256(open(PREREG, "rb").read()).hexdigest() != PREREG_SHA:
        return finish("STOP_P0 (the prereg's sha256 does not match)", 1)
    # 1. RW's inputs
    if not rw_inputs_ok():
        return finish("STOP_RW_INPUTS_MISSING (ridgehead_w/out: four T1_DONE, two records, two readouts)", 1)
    # 2. the readout files (w = 0)
    if not step("readouts", py("make_rc_readout.py"), lambda: all(os.path.isfile(f"{OUT}/readout_s{k}.npz") for k in (0, 1)) and os.path.isfile(OUT + "/readout_make.json"), a, tries=1, light=True):
        return finish("STOP_READOUTS", 1)
    # 3. argv rule
    if not step("argv_diff", py("rc_roll.py", "--diff"), lambda: json.load(open(HERE + "/RC_ARGV_DIFF.json")).get("all_pass") is True and os.path.getmtime(HERE + "/RC_ARGV_DIFF.json") > time.time() - 600, a, tries=1, light=True):
        return finish("STOP_ARGV_DIFF", 1)
    # 4. the rollouts
    for age in ("aged", "fresh"):
        for k in (0, 1):
            d = f"{OUT}/t1/I10RGC_{FORM[age]}_s{k}"
            if not step(f"roll_RC_s{k}_{age}", py("rc_roll.py", f"RC_s{k}", age), lambda d=d: os.path.isfile(d + "/T1_DONE"), a, tries=12):
                return finish(f"STOP_ROLL_RC_s{k}_{age}", 1)
    # 5. beside engine, 6. the read
    step("engine_beside", py("rc_engine.py"), lambda: os.path.isfile(HERE + "/RC_BESIDE_FAMILIES.json") and "frozen_decide" in open(HERE + "/RC_BESIDE_FAMILIES.json", encoding="utf-8").read(), a, tries=3)
    step("read", py("rc_read.py"), lambda: False, a, tries=1)
    name = None
    try:
        name = json.load(open(HERE + "/RESULT_RC.json", encoding="utf-8")).get("name")
    except (OSError, ValueError):
        pass
    return finish(f"READS_DONE name={name}" if name else "STOP_READ", 0 if name else 1)


if __name__ == "__main__":
    sys.exit(main())
