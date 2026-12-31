"""ADD171 diag171 on box 2 (moved from the dev box, whose memory gate stayed closed 05:34Z to 18:40Z). The read is unchanged:
train171.py and diag171.py are imported unedited; only the data and output paths are re-pointed at D:/tanitad/add171.
Gate: two consecutive reads of available physical memory >= 9,955 MiB, 60 s apart (the arm gate, never lowered).
  python -I diag171_box2.py ARM [ARM ...]
"""
import ctypes, json, sys, time
sys.dont_write_bytecode = True
ROOT = "D:/tanitad/add171"
sys.path[:0] = [f"{ROOT}/code", f"{ROOT}/pyt"]
NEED = 9955


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_mib():
    m = _MS(); m.dwLength = ctypes.sizeof(_MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys / 2 ** 20)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gate(step):
    n = 0
    while True:
        f = free_mib(); n = n + 1 if f >= NEED else 0
        print(f"{stamp()} gate read {f} MiB (need {NEED}, open reads {n}): {step}", flush=True)
        if n >= 2:
            return
        time.sleep(60)


if __name__ == "__main__":
    import train171 as T  # noqa: E402  (unedited)
    T.SRC = f"{ROOT}/work/add170"; T.OUT = f"{ROOT}/out"
    T.LAB = {"POOL-MID": f"{ROOT}/work/pool400/WUA_LABELS.npz", "EVAL-FAR": f"{ROOT}/work/labels/WUA_LABELS.npz"}
    import diag171 as G  # noqa: E402  (unedited; its train171 import resolves to the module above)
    assert G.T is T
    for arm in sys.argv[1:]:
        gate(arm); print(f"{stamp()} {arm} start", flush=True)
        G.main(arm); print(f"{stamp()} {arm} done", flush=True)
    print(f"ZZDIAG-DONE {stamp()}", flush=True)
