"""ADD173 stage 1 MID-DEP-8x20 on box 2 (card section 10): crop170 --pull (unedited) with DEPDIR = box 2's own cache_full/train/clips, so nothing is
copied: kM md5 of the 146 clip files against the train manifest, DEP_P8 / DEP_P4 memmaps at the POOL-MID rows; then train173 --arm MID-DEP-8x20 --curve.
Only paths are re-pointed; every tool is imported unedited. Gate: two consecutive reads of available memory >= 9,955 MiB, 60 s apart.
  python -I mid173_box2.py
"""
import ctypes, json, sys, time
sys.dont_write_bytecode = True
ROOT = "D:/tanitad/add173"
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
    W = f"{ROOT}/work"
    import crop170 as C0  # noqa: E402  (unedited)
    C0.OUT = W; C0.DEPDIR = "D:/tanitad/cache_full/train/clips"; C0.MAN = f"{W}/manifest.jsonl"
    C0.C9.intr_of = lambda: {}  # box 2 holds no calibration csv; crop170.main calls intr_of() before the mode switch and --pull never reads it
    gate("pull"); print(f"{stamp()} pull start", flush=True)
    sys.argv = ["crop170.py", "--pull"]; rc = C0.main()
    print(f"{stamp()} pull rc {rc}", flush=True)
    if rc:
        print(f"ZZMID173-STOP pull {stamp()}", flush=True); sys.exit(rc)
    import train171 as T  # noqa: E402  (unedited)
    T.SRC = W; T.LAB = dict(T.LAB); T.LAB["POOL-MID"] = f"{W}/WUA_LABELS.npz"; T.B164 = f"{ROOT}/refs/add164"
    T.LIN_REF = dict(T.LIN_REF); T.LIN_REF["MID-DEP-8x20"] = (f"{ROOT}/refs/RESULT_ADD170.json", "POOL-MID|DEP-8x20")
    import train173 as M  # noqa: E402
    assert M.T is T
    M.OUT173 = f"{ROOT}/out"; M.REF171 = f"{ROOT}/refs/add171"
    gate("arm_MID-DEP-8x20"); print(f"{stamp()} arm_MID-DEP-8x20 start", flush=True)
    M.main(["--arm", "MID-DEP-8x20", "--curve"])
    print(f"ZZMID173-DONE {stamp()}", flush=True)
