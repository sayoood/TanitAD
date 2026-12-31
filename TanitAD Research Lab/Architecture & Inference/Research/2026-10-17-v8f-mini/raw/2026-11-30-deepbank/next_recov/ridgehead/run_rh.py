"""run_rh.py -- the PREREG_RIDGEHEAD sequence, unattended, memory-gated.  CPU only; one heavy job at a time; skip-done; no GPU, no training.
  0. P0 (the prereg's sha256).   1. argv rule (rh_roll.py --diff).   2. wait for the training records out/rec/BS_s{0,1}.ok (run_rh_rec.py's; this driver NEVER starts or stops it).
  3. fit_rh.py 0 and 1 -> out/readout_s{K}.npz, fit_s{K}.json.   4. C1: the identity smoke (rh_roll.py RH_s0 aged --identity --smoke 10 --out-root out/c1) and rh_read.py --c1-only; a failed C1 stops the sequence (every name would read BLOCKED).
  5. the 4 rollouts (aged s0, s1, fresh s0, s1).   6. rh_engine.py (beside; a failure never blocks).   7. rh_read.py -> RESULT_RH.json.
Memory guard of run_rh_rec.py: a job starts only with START_GIB free commit on three polls 30 s apart; the job's own process tree is stopped (taskkill /T on its own PID) above its cap or when free commit falls below KILL_GIB; a stopped job is
retried after a pause (the cap rises once).  Writes out/rh.rc (`RC <n> <status>`), out/run_rh.log lines on stdout.  usage: python -I -X utf8 run_rh.py [--start-gib 10.2] [--kill-gib 6.0] [--no-fit]"""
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
LOCK = "C:/Users/Admin/deepbank/sup/rh_run.lock"
REC_OK = [OUT + f"/rec/BS_s{k}.ok" for k in (0, 1)]
PREREG, PREREG_SHA = HERE + "/PREREG_RIDGEHEAD.md", "21805bcbd451c9c46fb1b84cbd4f2639451bd75adbf11ba2e461ff0888dfda3b"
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
    open(OUT + "/rh.rc", "w").write(f"RC {rc} {status}\n")
    say(f"ZZ RH {status} ZZ")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=10.2)
    ap.add_argument("--kill-gib", type=float, default=6.0)
    ap.add_argument("--wait-rec-s", type=int, default=72 * 3600)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(T, exist_ok=True)
    try:
        pid = int(open(LOCK).read().split()[0])
        alive = any("run_rh.py" in c for c in psutil.Process(pid).cmdline())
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
    # 1. argv rule
    if not step("argv_diff", [PY, "-I", "-X", "utf8", HERE + "/rh_roll.py", "--diff"], lambda: json.load(open(HERE + "/RH_ARGV_DIFF.json")).get("all_pass") is True and os.path.getmtime(HERE + "/RH_ARGV_DIFF.json") > time.time() - 600, a, tries=1, light=True):
        return finish("STOP_ARGV_DIFF", 1)
    # 2. the training records
    t0 = time.time()
    while not all(os.path.isfile(p) for p in REC_OK):
        if time.time() - t0 > a.wait_rec_s:
            return finish("STOP_WAITED_OUT_RECORDS", 1)
        time.sleep(60)
    # 3. the fits
    for k in (0, 1):
        if not step(f"fit_s{k}", [PY, "-I", "-X", "utf8", HERE + f"/fit_rh.py", str(k)], lambda k=k: os.path.isfile(f"{OUT}/readout_s{k}.npz") and os.path.isfile(f"{OUT}/fit_s{k}.json"), a, tries=1, light=True):
            return finish(f"STOP_FIT_s{k}", 1)
    # 4. C1 -- AMEND_A1_RIDGEHEAD.md (frozen 2026-12-18T14:16:23Z): the required form is C1-A1, the identity run over the FULL aged grid of seed 0
    #    (out/c1full, the banked run's batches), all 141 dumps equal BS's banked ones, max abs diff 0.0. C1 as written (the 10-clip smoke, out/c1,
    #    C1_RH.json) FAILED at 2.99e-4 and stays on record; rh_read.py reports it beside.
    c1_done = lambda: os.path.isfile(HERE + "/C1A1_RH.json") and json.load(open(HERE + "/C1A1_RH.json")).get("pass") is True  # noqa: E731
    if not c1_done():
        c1_dir = f"{OUT}/c1full/I10RGH_RR50E1P30_s0"
        if not step("c1a1_identity_full", [PY, "-I", "-X", "utf8", HERE + "/rh_roll.py", "RH_s0", "aged", "--identity", "--out-root", OUT + "/c1full"], lambda: os.path.isfile(c1_dir + "/RH_READOUT.json") and len([f for f in os.listdir(c1_dir) if f.startswith("dump_")]) == 1 and len(os.listdir(c1_dir + "/" + [f for f in os.listdir(c1_dir) if f.startswith("dump_")][0])) == 141, a, tries=6):
            return finish("STOP_C1A1_IDENTITY_RUN", 1)
        r = subprocess.run([PY, "-I", "-X", "utf8", HERE + "/rh_read.py", "--c1-full"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, cwd=NR)
        say("C1A1: " + r.stdout.strip()[-300:])
        if r.returncode != 0:
            return finish("STOP_C1A1_FAILED (every name reads BLOCKED; see C1A1_RH.json and AMEND_A1_RIDGEHEAD.md's fail branch)", 1)
    # 5. the rollouts
    for age in ("aged", "fresh"):
        for k in (0, 1):
            d = f"{OUT}/t1/I10RGH_{'RR50E1P30' if age == 'aged' else 'RR50E1'}_s{k}"
            if not step(f"roll_RH_s{k}_{age}", [PY, "-I", "-X", "utf8", HERE + "/rh_roll.py", f"RH_s{k}", age], lambda d=d: os.path.isfile(d + "/T1_DONE"), a, tries=12):
                return finish(f"STOP_ROLL_RH_s{k}_{age}", 1)
    # 6. beside engine, 7. the read
    step("engine_beside", [PY, "-I", "-X", "utf8", HERE + "/rh_engine.py"], lambda: os.path.isfile(HERE + "/RH_BESIDE_FAMILIES.json") and "frozen_decide" in open(HERE + "/RH_BESIDE_FAMILIES.json", encoding="utf-8").read(), a, tries=3)
    ok = step("read", [PY, "-I", "-X", "utf8", HERE + "/rh_read.py"], lambda: False, a, tries=1)
    name = None
    try:
        name = json.load(open(HERE + "/RESULT_RH.json", encoding="utf-8")).get("name")
    except (OSError, ValueError):
        pass
    return finish(f"READS_DONE name={name}" if name else "STOP_READ", 0 if name else 1)


if __name__ == "__main__":
    sys.exit(main())
