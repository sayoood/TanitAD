"""after_refe.py -- start my two held jobs only when REFe's L2 chain is not waiting for memory (agreed 2026-12-14: REFe's GPU run goes first).
Read-only on REFe's files (C:/Users/Admin/l2fu_lr/CHAIN.log, chain.running); starts nothing of REFe's and touches nothing of REFe's.
Step 1: run_codecarry.cmd (own guard: 5 GiB cap + 6 GiB free). Step 2, after codecarry.rc: run_sup.cmd (own guard: 14.5 GiB free).
A step starts when REFe is not waiting at a memgate for 3 checks in a row (10 min apart) AND free commit >= the step's own start bar.
Log: C:/Users/Admin/deepbank/sup/after_refe.log. Stop: create C:/Users/Admin/deepbank/sup/after_refe.stop."""
import ctypes, os, subprocess, sys, time
S = "C:/Users/Admin/deepbank/sup"; L = "C:/Users/Admin/l2fu_lr"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]


def free():
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf / 2**30


def say(s):
    with open(S + "/after_refe.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + s + "\n")


def refe_waiting():
    """True while REFe's chain runs and its last log line is a memgate wait"""
    if not os.path.exists(L + "/chain.running"):
        return False
    try:
        with open(L + "/CHAIN.log", "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 600)); last = f.read().decode("utf-8", "replace").strip().splitlines()[-1]
    except (OSError, IndexError):
        return True                                                   # unreadable: assume it waits
    return "memgate" in last and "ok 3/3" not in last


def gate(name, bar):
    ok, n = 0, 0
    while ok < 3:
        if os.path.exists(S + "/after_refe.stop"):
            say("stop file found, exit"); sys.exit(3)
        w, v = refe_waiting(), free()
        ok = ok + 1 if (not w and v >= bar) else 0
        if n % 6 == 0 or ok:
            say(f"{name}: REFe waiting {w}, free {v:.1f} GiB (bar {bar}), ok {ok}/3")
        n += 1
        if ok < 3:
            time.sleep(600)


def launch(cmd):
    r = subprocess.run([PY, "-I", S + "/launch_wmi.py", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    say(f"launched {cmd}: {r.stdout.strip()} rc {r.returncode}")
    return r.returncode == 0


say("start")
if not os.path.exists(S + "/codecarry.rc"):
    gate("codecarry", 10.2)
    if not launch(S + "/run_codecarry.cmd"):
        sys.exit(1)
    while not os.path.exists(S + "/codecarry.rc"):
        time.sleep(120)
    say("codecarry.rc: " + open(S + "/codecarry.rc").read().strip())
if not os.path.exists(S + "/sup.rc"):
    gate("sup", 14.5)
    launch(S + "/run_sup.cmd")
say("done")
