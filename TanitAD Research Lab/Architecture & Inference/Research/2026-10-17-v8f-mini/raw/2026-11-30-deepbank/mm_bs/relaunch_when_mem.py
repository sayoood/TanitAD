"""relaunch_when_mem.py (MM, 2026-12-10) -- relaunch the B-s chain (and the read) after a host-memory crash, once the shared dev box has room.

BS_s0's first training attempt died at 21:40Z on a host MemoryError during data loading (numpy could not allocate 1.25 MiB): other
sessions' jobs held ~40 GB of the 52.9 GB commit limit. This waits (polling every 300 s, cap 8 h) until free commit >= NEED_GB on two
readings 300 s apart, then: moves the chain rc and the read rc aside (renamed, never deleted), relaunches run_bs_chain.cmd (finished
steps are skipped; train_BS_s0 starts fresh: no checkpoint was written) and, 120 s later, run_bs_read.cmd. Prints what it did."""
import ctypes, os, subprocess, sys, time

NEED_GB = float(sys.argv[1]) if len(sys.argv) > 1 else 18.0
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
LAUNCH = "F:/TanitAD-scratch/rollhist/deepbank/kit12/launch_wmi.py"
CHAIN_CMD = "F:/TanitAD-scratch/rollhist/deepbank/kit12/run_bs_chain.cmd"
READ_CMD = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/run_bs_read.cmd"
CHAIN_RC = "C:/Users/Admin/deepbank/bs_chain.rc"
READ_RC = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/run_bs_read.rc"


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gb():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 1e9


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def aside(p, tag):
    if os.path.isfile(p):
        q = p[:-3] + f".{tag}.rc"
        os.replace(p, q)
        say(f"moved aside {p} -> {q}")


def main():
    t_end, prev = time.time() + 8 * 3600, False
    while time.time() < t_end:
        f = free_commit_gb()
        ok = f >= NEED_GB
        say(f"free commit {f:.1f} GB (need {NEED_GB}) {'ok' if ok else 'wait'}{' (2nd reading)' if ok and prev else ''}")
        if ok and prev:
            tag = time.strftime("attempt3_%H%MZ", time.gmtime())
            aside(CHAIN_RC, tag)
            aside(READ_RC, tag)
            p = subprocess.run([PY, "-I", LAUNCH, CHAIN_CMD], capture_output=True, text=True, encoding="utf-8", errors="replace")
            say("chain relaunch: " + p.stdout.strip()[:160])
            time.sleep(120)
            aside(READ_RC, tag + "b")
            q = subprocess.run([PY, "-I", LAUNCH, READ_CMD], capture_output=True, text=True, encoding="utf-8", errors="replace")
            say("read relaunch: " + q.stdout.strip()[:160])
            return 0 if "ReturnValue=0" in p.stdout and "ReturnValue=0" in q.stdout else 1
        prev = ok
        time.sleep(300)
    say("NO RELAUNCH: 8 h cap")
    return 2


if __name__ == "__main__":
    sys.exit(main())
