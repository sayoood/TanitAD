"""capped2.py <floor GB> <peak log> <command...>: as capped.py (runs the command, KILLS ONLY ITS OWN TREE if the machine's free commit falls below <floor>), and logs the tree's peak commit per pytest file / stage.  MM 2026-12-15."""
import ctypes, json, subprocess, sys, time
import psutil
class P(ctypes.Structure): _fields_ = [("cb", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in ("ct", "cl", "cp", "pt", "pa", "sc", "kt", "kp", "kn", "ps")] + [(n, ctypes.c_ulong) for n in ("h", "p", "t")]
def free():
    p = P(); p.cb = ctypes.sizeof(p); ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb); return (p.cl - p.ct) * p.ps / 2**30, p.cl * p.ps / 2**30
def stage(tree):
    for q in tree:
        try: a = q.cmdline()
        except psutil.Error: continue
        for x in a:
            if x.endswith(".py") and ("test_" in x or "guard_mutation" in x) and "-m" in a or x.endswith("guard_mutation_audit.py"): return x.replace("\\", "/").split("/")[-1]
        if a and a[0].lower().endswith(("git", "git.exe")): return "git " + next((x for x in a[1:] if not x.startswith("-") and "=" not in x), "")
    return "driver"
floor, log = float(sys.argv[1]), sys.argv[2]; f0, l0 = free(); c = subprocess.Popen(sys.argv[3:]); top = psutil.Process(c.pid); S, killed, cur, nx, t0 = {}, False, "driver", 0.0, time.time()
def dump():
    try: json.dump({"free_before": f0, "limit_before": l0, "killed": killed, "floor": floor, "stages": S}, open(log, "w"), indent=1)
    except OSError: pass
while c.poll() is None:
    try: tree = [top] + top.children(recursive=True)
    except psutil.NoSuchProcess: break
    s = 0.0
    for q in tree:
        try: s += q.memory_info().private / 2**30
        except psutil.Error: pass
    f, l = free()
    if time.time() >= nx: cur = stage(tree); nx = time.time() + 0.5
    r = S.setdefault(cur, {"peak": 0.0, "lowest_free": 99.0, "limit": l, "first_s": round(time.time() - t0, 1)}); r["peak"] = round(max(r["peak"], s), 2); r["lowest_free"] = round(min(r["lowest_free"], f), 2); r["limit"] = round(max(r["limit"], l), 1); r["last_s"] = round(time.time() - t0, 1)
    if f < floor:
        killed = True
        for q in reversed(tree):
            try: q.kill()
            except psutil.Error: pass
        break
    if int(time.time()) % 10 == 0: dump()
    time.sleep(0.05)
rc = c.wait(); dump(); print(f"ZZCAPPED2 rc={rc} killed={killed} stage={cur} own_peak={max(r['peak'] for r in S.values()):.2f} GB free_before={f0:.2f} lowest_free={min(r['lowest_free'] for r in S.values()):.2f} floor={floor}", flush=True); sys.exit(99 if killed else rc)
