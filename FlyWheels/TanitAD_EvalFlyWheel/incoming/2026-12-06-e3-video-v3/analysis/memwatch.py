"""memwatch.py <peak_json> <min_headroom_gb> -- <cmd...>: run cmd, record its process-tree peak commit/working set, kill it if system commit headroom < min_headroom_gb."""
import ctypes, json, subprocess, sys, time, psutil
class PI(ctypes.Structure):
    _fields_=[("cb",ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ["CommitTotal","CommitLimit","CommitPeak","PhysicalTotal","PhysicalAvailable","SystemCache","KernelTotal","KernelPaged","KernelNonpaged","PageSize"]]+[("HandleCount",ctypes.c_ulong),("ProcessCount",ctypes.c_ulong),("ThreadCount",ctypes.c_ulong)]
def headroom():
    p=PI(); p.cb=ctypes.sizeof(p); ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.cb)
    return (p.CommitLimit-p.CommitTotal)*p.PageSize/2**30
out=sys.argv[1]; floor=float(sys.argv[2]); cmd=sys.argv[sys.argv.index("--")+1:]
h0=headroom(); pr=subprocess.Popen(cmd); root=psutil.Process(pr.pid)
peak_commit=peak_ws=0; min_h=h0; killed=False; t0=time.time()
while pr.poll() is None:
    try:
        procs=[root]+root.children(recursive=True); c=w=0
        for q in procs:
            try:
                mi=q.memory_info(); c+=getattr(mi,"pagefile",mi.vms); w+=mi.rss   # pagefile = PagefileUsage (private commit) on Windows
            except psutil.Error: pass
        peak_commit=max(peak_commit,c); peak_ws=max(peak_ws,w)
    except psutil.Error: pass
    h=headroom(); min_h=min(min_h,h)
    if h<floor:
        killed=True
        for q in [root]+root.children(recursive=True):
            try: q.kill()
            except psutil.Error: pass
        break
    time.sleep(2)
rc=pr.wait()
json.dump({"rc":rc,"wall_s":round(time.time()-t0,1),"peak_commit_gb":round(peak_commit/2**30,2),"peak_working_set_gb":round(peak_ws/2**30,2),"headroom_start_gb":round(h0,2),"headroom_min_gb":round(min_h,2),"killed_by_floor":killed,"floor_gb":floor},open(out,"w"),indent=1)
sys.exit(rc)
