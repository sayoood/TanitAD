"""cgate.py: run a command only when the dev box has enough free COMMIT (MM 2026-12-01).

Usage:  python cgate.py <floor_mb> <max_wait_s> -- <command> [args...]

Waits until free commit (GlobalMemoryStatusEx.ullAvailPageFile, the same number as
Win32_OperatingSystem.FreeVirtualMemory) is >= floor_mb on 3 consecutive reads 10 s apart,
then runs the command and returns its exit code. If the floor is not met within max_wait_s
it runs NOTHING and exits 75 (EX_TEMPFAIL). Each wait reading is printed to stderr.

Why: a gate written only in an agent brief is not enforced (MEASURED 2026-11-19); two
training arms on this box died of commit exhaustion beside other jobs (2026-11-17, 2026-11-30).
Memory: devbox-commit-limit-oom.
"""
import ctypes
import subprocess
import sys
import time


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_commit_mb():
    m = _MS()
    m.dwLength = ctypes.sizeof(_MS)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx failed")
    return m.ullAvailPageFile // (1024 * 1024)


# MM 2026-12-02 ~19:05Z: an MM brake. While BRAKE exists, every gate whose floor >= the number on its first line
# waits exactly as if the floor were not met (rc 75 after max_wait; the drivers loop and wait again). Gates below
# that floor are unaffected. Absent file = the old behaviour, byte for byte. A malformed file brakes floors >= 5000.
# Written and removed by mm/seq/fcst_first.sh: it keeps the 5.5 GB family-chain harness runs from starting inside a
# forecast training arm's commit ramp (memory devbox-commit-limit-oom).
BRAKE = "E:/Projects/TanitAD-artifacts/mm/commitlog/CGATE_BRAKE"


def brake_floor():
    try:
        with open(BRAKE, encoding="utf-8") as fh:
            first = fh.readline().split()
    except FileNotFoundError:
        return None
    except OSError:
        return 5000
    try:
        return int(first[0])
    except (IndexError, ValueError):
        return 5000


def main(argv):
    if len(argv) < 4 or argv[2] != "--":
        print(__doc__, file=sys.stderr)
        return 64
    floor, max_wait = int(argv[0]), int(argv[1])
    cmd = argv[3:]
    t_end = time.time() + max_wait
    ok = 0
    while True:
        f = free_commit_mb()
        b = brake_floor()
        braked = b is not None and floor >= b
        ok = ok + 1 if (f >= floor and not braked) else 0
        print("cgate: free commit %d MB, floor %d MB, ok %d/3%s" % (f, floor, ok, " BRAKE (gates with floor >= %d MB wait: %s)" % (b, BRAKE) if braked else ""),
              file=sys.stderr, flush=True)
        if ok >= 3:
            break
        if time.time() >= t_end:
            print("cgate: REFUSED, floor not met within %d s; nothing was run" % max_wait, file=sys.stderr, flush=True)
            return 75
        time.sleep(10)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
