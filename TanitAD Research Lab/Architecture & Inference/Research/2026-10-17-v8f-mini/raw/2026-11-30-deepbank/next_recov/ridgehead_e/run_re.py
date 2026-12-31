"""run_re.py -- the PREREG_RIDGEHEAD_E sequence (adapted from ridgehead_w/run_rw.py), unattended, memory-gated.  CPU only; one heavy job at a time; skip-done; no GPU, no training.
  0. P0.  1. argv rule (re_roll.py --diff).  2. RW's rollouts exist (the primary's control).  3. every-call recording of BS_sK's own head on the 141 training clips: aged_train and fresh_train, seeds 0 and 1 (re_roll.py RE_sK FORM --identity;
  skip-done by T1_DONE).  4. fit_re.py 0 and 1.  5. C1: identity over the FULL aged grid of seed 0 through re_roll.py (out/c1full) + re_read.py --c1-only; a failed C1 stops the sequence.  6. the 4 rollouts (aged s0, s1, fresh s0, s1;
  re_roll.py RE_sK FORM).  7. re_engine.py (beside; a failure never blocks).  8. re_read.py -> RESULT_RE.json.
Memory guard of run_rw.py: a job starts only with START_GIB free commit on three polls 30 s apart; its own process tree is stopped (taskkill /T on its own PID) above its cap or when free commit falls below KILL_GIB; a stopped job is retried
after a pause (the cap rises once).  Writes out/re.rc (`RC <n> <status>`).  usage: python -I -X utf8 run_re.py [--start-gib 10.2] [--kill-gib 6.0]"""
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
LOCK = "C:/Users/Admin/deepbank/sup/re_run.lock"
RW_T1 = NR + "/ridgehead_w/out/t1"
FORM = {"aged": "RR50E1P30", "fresh": "RR50E1"}
PREREG, PREREG_SHA = HERE + "/PREREG_RIDGEHEAD_E.md", "c8ac8c0f132e48625647dc0add6e9fc28a9603230b6888eb87125d9c1a7b411d"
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
    open(OUT + "/re.rc", "w").write(f"RC {rc} {status}\n")
    say(f"ZZ RE {status} ZZ")
    return rc


def py(script, *args):
    return [PY, "-I", "-X", "utf8", HERE + "/" + script, *args]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=10.2)
    ap.add_argument("--kill-gib", type=float, default=6.0)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(T, exist_ok=True)
    try:
        pid = int(open(LOCK).read().split()[0])
        alive = any("run_re.py" in c for c in psutil.Process(pid).cmdline())
    except (OSError, ValueError, IndexError, psutil.Error):
        alive = False
    if alive:
        say("another copy runs, exit")
        return 3
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    open(LOCK, "w").write(str(os.getpid()))
    if hashlib.sha256(open(PREREG, "rb").read()).hexdigest() != PREREG_SHA:                                   # 0. P0
        return finish("STOP_P0 (the prereg's sha256 does not match)", 1)
    if not step("argv_diff", py("re_roll.py", "--diff"), lambda: json.load(open(HERE + "/RE_ARGV_DIFF.json")).get("all_pass") is True and os.path.getmtime(HERE + "/RE_ARGV_DIFF.json") > time.time() - 600, a, tries=1, light=True):
        return finish("STOP_ARGV_DIFF", 1)                                                                    # 1.
    if not all(os.path.isfile(f"{RW_T1}/I10RGW_{FORM[g]}_s{k}/T1_DONE") for g in FORM for k in (0, 1)):         # 2.
        return finish("STOP_RW_ROLLOUTS_MISSING (ridgehead_w/out/t1: four T1_DONE)", 1)
    for form, tag in (("aged_train", "RR50E1P30TR"), ("fresh_train", "RR50E1TR")):                             # 3.
        for k in (0, 1):
            d = f"{OUT}/t1/I10RGE_{tag}_s{k}"
            if not step(f"rec_{form}_s{k}", py("re_roll.py", f"RE_s{k}", form, "--identity"), lambda d=d: os.path.isfile(d + "/T1_DONE"), a, tries=12):
                return finish(f"STOP_REC_{form}_s{k}", 1)
    for k in (0, 1):                                                                                          # 4.
        if not step(f"fit_s{k}", py("fit_re.py", str(k)), lambda k=k: os.path.isfile(f"{OUT}/readout_s{k}.npz") and os.path.isfile(f"{OUT}/fit_s{k}.json"), a, tries=1, light=True):
            return finish(f"STOP_FIT_s{k}", 1)
    c1_done = lambda: os.path.isfile(HERE + "/C1_RE.json") and json.load(open(HERE + "/C1_RE.json")).get("pass") is True  # noqa: E731    5.
    if not c1_done():
        c1_dir = f"{OUT}/c1full/I10RGE_RR50E1P30_s0"
        have = lambda: os.path.isdir(c1_dir) and os.path.isfile(c1_dir + "/re_calls.npz") and any(f.startswith("dump_") and len(os.listdir(c1_dir + "/" + f)) == 141 for f in os.listdir(c1_dir))  # noqa: E731
        if not step("c1_identity_full", py("re_roll.py", "RE_s0", "aged", "--identity", "--out-root", OUT + "/c1full", "--rec-dir", OUT + "/c1full/rec"), have, a, tries=6):
            return finish("STOP_C1_IDENTITY_RUN", 1)
        r = subprocess.run(py("re_read.py", "--c1-only"), capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, cwd=NR)
        say("C1: " + r.stdout.strip()[-300:])
        if r.returncode != 0:
            return finish("STOP_C1_FAILED (every name reads BLOCKED; see C1_RE.json)", 1)
    for age in ("aged", "fresh"):                                                                             # 6.
        for k in (0, 1):
            d = f"{OUT}/t1/I10RGE_{FORM[age]}_s{k}"
            if not step(f"roll_RE_s{k}_{age}", py("re_roll.py", f"RE_s{k}", age), lambda d=d: os.path.isfile(d + "/T1_DONE"), a, tries=12):
                return finish(f"STOP_ROLL_RE_s{k}_{age}", 1)
    step("engine_beside", py("re_engine.py"), lambda: os.path.isfile(HERE + "/RE_BESIDE_FAMILIES.json") and "frozen_decide" in open(HERE + "/RE_BESIDE_FAMILIES.json", encoding="utf-8").read(), a, tries=3)   # 7.
    step("read", py("re_read.py"), lambda: False, a, tries=1)                                                 # 8.
    name = None
    try:
        name = json.load(open(HERE + "/RESULT_RE.json", encoding="utf-8")).get("name")
    except (OSError, ValueError):
        pass
    return finish(f"READS_DONE name={name}" if name else "STOP_READ", 0 if name else 1)


if __name__ == "__main__":
    sys.exit(main())
