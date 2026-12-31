import ctypes, sys
class PI(ctypes.Structure):
    _fields_=[("cb",ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ["CommitTotal","CommitLimit","CommitPeak","PhysicalTotal","PhysicalAvailable","SystemCache","KernelTotal","KernelPaged","KernelNonpaged","PageSize"]]+[("HandleCount",ctypes.c_ulong),("ProcessCount",ctypes.c_ulong),("ThreadCount",ctypes.c_ulong)]
p=PI(); p.cb=ctypes.sizeof(p)
ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.cb)
ps=p.PageSize
tot,lim=p.CommitTotal*ps/2**30,p.CommitLimit*ps/2**30
print(f"{lim-tot:.2f}" if len(sys.argv)>1 else f"commit_total_gb={tot:.2f} limit_gb={lim:.2f} headroom_gb={lim-tot:.2f} phys_avail_gb={p.PhysicalAvailable*ps/2**30:.2f}")
