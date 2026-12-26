"""run_codecarry.py -- detached driver of PREREG_CODECARRY: a 3-clip smoke, four replays, two reads. Skip-done; starts only with its own cap + 6 GiB free commit and stops its own tree below 6 GiB (the rule agreed with the REFe session)."""
import ctypes, os, subprocess, sys, time
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7")
import r7_gate as G  # noqa: E402  (run_guarded: stops only its own process tree when free commit falls below KILL_GIB)
KILL_GIB = 6.0
START_GIB = 10.2  # 2026-12-17: measured own replay peak 4.1 GiB (dvkey) + 6 GiB free; was cap + 6 = 11.0
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry"; H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
T = "C:/Users/Admin/deepbank/codecarry_tmp"; os.makedirs(D + "/out", exist_ok=True); os.makedirs(T, exist_ok=True)
class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
def free():
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf / 2**30
def say(s): print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)
def wait(need):
    ok = 0
    while ok < 2:
        ok = ok + 1 if free() >= need else 0
        if ok < 2: time.sleep(45)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")                # no thread cap, as the replays that wrote REC_*.npz (K0 compares with them)
ARGV = {"BS": H + "/bsr/out/t1/I10BS_RR50E1P30_s{k}/argv.txt", "BS4": H + "/bs4r/out/t1/I10BS4_RR50E1P30_s{k}/argv.txt"}
LOCK = "C:/Users/Admin/deepbank/sup/codecarry.lock"; CAPS = (5.0, 7.0); CAP_I = [0]
import psutil  # noqa: E402
def take_lock():                                                                     # 2026-12-14: one copy at a time (the early copy and the supervisor's)
    while True:
        try:
            pid = int(open(LOCK).read().split()[0]); alive = any("run_codecarry.py" in c for c in psutil.Process(pid).cmdline())
        except (OSError, ValueError, IndexError, psutil.Error): alive = False
        if not alive: break
        say(f"another copy runs (pid {pid}), waiting"); time.sleep(300)
    open(LOCK, "w").write(str(os.getpid()))
def tree_gib(pid):
    n = 0
    try:
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try: n += q.memory_info().private
            except psutil.Error: pass
    except psutil.Error: pass
    return n / 2**30
def capped(cmd, lg):                                                                  # start with cap + 6 GiB free; stop the own tree above the cap or below 6 GiB free
    cap = CAPS[CAP_I[0]]; G.wait_free(START_GIB, 172800, 30); t0, peak, why = time.time(), 0.0, None
    with open(lg, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=T, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak, v = max(peak, tree_gib(p.pid)), free()
            why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {KILL_GIB}" if v < KILL_GIB else None
            if why: subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); break
            time.sleep(1.0)
        rc = p.wait()
    if why and why.startswith("own") and CAP_I[0] < len(CAPS) - 1: CAP_I[0] += 1
    say(f"  own peak {peak:.2f} GiB, {time.time() - t0:.0f} s, rc {rc}" + (f", stopped: {why}" if why else ""))
    return {"rc": rc, "killed": why}
def replay(tag, kind, k, extra=()):
    rec = f"{D}/out/{tag}.npz"; ok = f"{D}/out/{tag}.ok"
    if os.path.isfile(ok): return True
    av = ARGV[kind].format(k=k)
    for att in range(400):
        say(f"{tag}: attempt {att}, free {free():.1f} GiB, own cap {CAPS[CAP_I[0]]}"); lg = f"{D}/out/{tag}.att{att}.log"; open(lg, "w").close()
        r = capped([PY, "-I", D + "/codecarry.py", av, f"{T}/{tag}", rec, *extra], lg)
        if r["killed"]: say(f"{tag}: stopped by the memory guard ({r['killed']}), pause 120 s"); time.sleep(120); continue
        t = open(lg, encoding="utf-8", errors="replace").read()
        if r["rc"] == 0: open(ok, "w").write("ok"); say(f"{tag}: ok {t.strip().splitlines()[-1][:200]}"); return True
        if any(x in t for x in ("MemoryError", "Unable to allocate", "DefaultCPUAllocator", "WinError 1455", "paging file")): say(f"{tag}: memory, pause 600 s"); time.sleep(600); continue
        say(f"{tag}: rc {r['rc']} {t[-900:]!r}"); return False
    return False
def smoke_ok():
    """the smoke's rows against the banked dvkey rows: same windows, OWN = banked dv_hat to 1e-3, OWN2 = OWN to 1e-6, and another code moves the output"""
    import numpy as np
    z, k = np.load(f"{D}/out/SMOKE_BS4_s0_code.npz"), np.load(H + "/dvkey/out/BS4_s0_key.npz"); n = z["ci"].size
    e = {"n": int(n), "order": bool((z["ci"] == k["k_ci"][:n]).all() and (z["t0"] == k["k_t0"][:n]).all()), "own": float(np.abs(z["OWN"] - k["k_dv_hat"][:n]).max()), "own2": float(np.abs(z["OWN2"] - z["OWN"]).max()),
         "moved": float(np.nanmax(np.abs(z["GTALL"] - z["OWN"]))), "labelled": int(z["has"].sum())}
    say(f"smoke check {e}"); return n >= 20 and e["order"] and e["own"] <= 1e-3 and e["own2"] <= 1e-6 and e["moved"] > 1e-4 and e["labelled"] > 0
take_lock()
if not (replay("SMOKE_BS4_s0", "BS4", 0, ("--max-windows", "3")) and smoke_ok()): say("ZZ CODECARRY STOP smoke ZZ"); sys.exit(1)
bad = []
for kind in ("BS4", "BS"):
    if all([replay(f"{kind}_s{k}", kind, k) for k in (0, 1)]):
        r = subprocess.run([PY, "-I", D + "/codecarry_read.py", kind, f"{kind}_s0", f"{kind}_s1"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        say(f"read {kind} rc {r.returncode} {(r.stdout if r.returncode == 0 else r.stderr)[-200:]!r}"); bad += [kind] if r.returncode else []
    else: bad.append(kind)
say(f"ZZ CODECARRY DONE bad={bad} ZZ"); sys.exit(1 if bad else 0)
