"""gate.py <min_headroom_gb> <timeout_s>: exit 0 once commit headroom >= min for 3 consecutive polls (10 s apart); exit 1 on timeout."""
import ctypes, sys, time
class PI(ctypes.Structure):
    _fields_=[("cb",ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ["CommitTotal","CommitLimit","CommitPeak","PhysicalTotal","PhysicalAvailable","SystemCache","KernelTotal","KernelPaged","KernelNonpaged","PageSize"]]+[("HandleCount",ctypes.c_ulong),("ProcessCount",ctypes.c_ulong),("ThreadCount",ctypes.c_ulong)]
def headroom():
    p=PI(); p.cb=ctypes.sizeof(p); ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.cb)
    return (p.CommitLimit-p.CommitTotal)*p.PageSize/2**30
need=float(sys.argv[1]); t_end=time.time()+float(sys.argv[2]); ok=0; best=0
while time.time()<t_end:
    h=headroom(); best=max(best,h); ok=ok+1 if h>=need else 0
    if ok>=3: print(f"gate met: headroom {h:.2f} >= {need}"); sys.exit(0)
    time.sleep(10)
print(f"gate NOT met: best headroom {best:.2f} < {need}"); sys.exit(1)
