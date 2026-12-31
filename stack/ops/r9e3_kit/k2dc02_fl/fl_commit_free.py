"""fl_commit_free.py -- print the dev box's COMMIT headroom in MB (GlobalMemoryStatusEx().ullAvailPageFile) and nothing else; run with `python -I`.

The dev box's CPU jobs die (numpy ArrayMemoryError, 0xC0000005) when the system COMMIT limit is reached even with physical RAM free, and the GPU / RAM are shared with another session's queue.
fl_pinned_split.sh gates the dev-box complement on >= 5,632 MB of this number (the `memgate` rule). Non-Windows hosts print -1 (the caller treats it as unreadable, never as plenty).
"""
import ctypes
import sys


def commit_free_mb() -> int:
    if sys.platform != "win32":
        return -1

    class _MS(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong), ("total_virt", ctypes.c_ulonglong),
                    ("avail_virt", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]

    m = _MS()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return -1
    return int(m.avail_page // (1024 * 1024))


if __name__ == "__main__":
    print(commit_free_mb())
