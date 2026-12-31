"""commit_probe.py <out.json> -- <cmd...>: run cmd, sample every 1 s the free commit (GlobalMemoryStatusEx.ullAvailPageFile) and the
summed PRIVATE bytes (commit charge) of the cmd's process tree.  Writes out.json {rc, wall_s, free_commit_mb_before/min, tree_private_peak_mb}.
Reads only; never kills anything.  Exit code = the command's."""
import ctypes, json, subprocess, sys, time
import psutil


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_mb():
    m = _MS(); m.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile // (1 << 20)


def main(argv):
    out, cmd = argv[0], argv[2:]
    assert argv[1] == "--" and cmd
    before, t0 = free_mb(), time.time()
    p = subprocess.Popen(cmd)
    root = psutil.Process(p.pid)
    mn, peak = before, 0
    while p.poll() is None:
        mn = min(mn, free_mb())
        try:
            tot = 0
            for q in [root] + root.children(recursive=True):
                try:
                    tot += q.memory_info().private
                except psutil.Error:
                    pass
            peak = max(peak, tot // (1 << 20))
        except psutil.Error:
            pass
        time.sleep(1.0)
    json.dump({"cmd": [c if len(c) < 200 else c[:200] for c in cmd], "rc": p.returncode, "wall_s": round(time.time() - t0, 1), "free_commit_mb_before": before,
               "free_commit_mb_min_during": mn, "drop_mb": before - mn, "tree_private_peak_mb": peak}, open(out, "w"))
    return p.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
