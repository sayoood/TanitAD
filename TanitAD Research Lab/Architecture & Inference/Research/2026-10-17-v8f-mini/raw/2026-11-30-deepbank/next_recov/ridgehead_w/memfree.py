"""memfree.py -- prints the free commit memory in GiB (GlobalMemoryStatusEx ullAvailPageFile, the `free()` of run_rh.py). Read only."""
import ctypes


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]


def free():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


if __name__ == "__main__":
    print(f"{free():.2f}")
