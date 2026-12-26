"""run_dvkey.py -- detached driver of PREREG_DVKEY: a 3-clip smoke when memory allows, then (after the W 4.0 read has finished) the six replays and the three reads. Skip-done; own logs; OOM retry."""
import ctypes, os, subprocess, sys, time
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7")
import r7_gate as G  # noqa: E402  (run_guarded: stops only its own process tree when free commit falls below KILL_GIB)
KILL_GIB = 6.0
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey"; H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
T = "C:/Users/Admin/deepbank/dvkey_tmp"; os.makedirs(D + "/out", exist_ok=True); os.makedirs(T, exist_ok=True)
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
ARGV = {"BS": H + "/bsr/out/t1/I10BS_RR50E1P30_s{k}/argv.txt", "BHD": H + "/bhd/out/t1/I10BHD_RR50E1P30_s{k}/argv.txt", "BS4": H + "/bs4r/out/t1/I10BS4_RR50E1P30_s{k}/argv.txt"}
LOCK = "C:/Users/Admin/deepbank/sup/dvkey.lock"; CAPS = (3.5, 5.0, 7.0); CAP_I = [0]
import psutil  # noqa: E402
def take_lock():                                                                     # 2026-12-14: one copy at a time (the early copy and the supervisor's)
    while True:
        try:
            pid = int(open(LOCK).read().split()[0]); alive = any("run_dvkey.py" in c for c in psutil.Process(pid).cmdline())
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
    cap = CAPS[CAP_I[0]]; G.wait_free(cap + KILL_GIB, 172800, 30); t0, peak, why = time.time(), 0.0, None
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
def replay(tag, kind, k, need, extra=()):
    rec = f"{D}/out/{tag}.npz"
    if os.path.isfile(f"{D}/out/{tag}.ok"): return True
    av = ARGV[kind].format(k=k)
    if not os.path.isfile(av): say(f"{tag}: no {av}"); return False
    for att in range(400):   # 40 until 2026-12-14;                                                          # 8 until 2026-12-13; the full replays keep their finished batches (offset_replay_resume.py --key), so a stop costs only the batch in hand
        say(f"{tag}: attempt {att}, free {free():.1f} GiB, own cap {CAPS[CAP_I[0]]}"); lg = f"{D}/out/{tag}.att{att}.log"
        open(lg, "w").close(); size = lambda: os.path.getsize(rec) if os.path.isfile(rec) else 0; s0 = size()
        r = capped([PY, "-I", *([D + "/dvkey.py"] if extra else [H + "/offset_replay_resume.py"]), av, f"{T}/{tag}", rec, *(extra or ["--key"])], lg); rc = r["rc"]
        if r["killed"]: say(f"{tag}: stopped by the memory guard ({r['killed']}), pause 120 s (600 until 2026-12-13)"); time.sleep(120); continue
        t = open(lg, encoding="utf-8", errors="replace").read()
        if rc == 0:
            open(f"{D}/out/{tag}.ok", "w").write("ok"); say(f"{tag}: ok {t.strip().splitlines()[-1][:200]}"); return True
        if any(x in t for x in ("MemoryError", "Unable to allocate", "DefaultCPUAllocator", "WinError 1455", "paging file")): say(f"{tag}: memory, pause 600 s"); time.sleep(600); continue
        say(f"{tag}: rc {rc} {t[-500:]!r}")
        if not extra and size() > s0: say(f"{tag}: new batches were kept, going on"); time.sleep(60); continue              # a broken log handle (F: dropped out 2026-12-13 14:53Z); a try that adds nothing is a failure
        return False
    return False
take_lock()
if not replay("SMOKE_BS_s0", "BS", 0, 7, ("--max-windows", "3")): say("ZZ DVKEY STOP smoke ZZ"); sys.exit(1)
say("smoke ok; waiting for bs4r/run_bs4_read.rc")
def read_done():                                                                     # the read finished with a name (RC 0) or BLOCKED (RC 2); a driver STOP (RC 1) is not an end: the MM relaunches it
    try: return open(H + "/bs4r/run_bs4_read.rc").read().split()[:2] in (["RC", "0"], ["RC", "2"])
    except OSError: return False
while "--early" not in sys.argv and not read_done(): time.sleep(120)
bad = []
# 2026-12-14 (agreed with the REFe session): start only with the own peak (replay <= 6 GiB) + 6 GiB free, stop below 6 GiB free; before that 8.5 and 3.5 (10, then 12, until 2026-12-13 10:1xZ): the REFe training beside it holds 8-9.3 GB, leaves about 10.8 GB, and cannot survive an out-of-memory error
for kind in ("BS", "BHD", "BS4"):
    if all([replay(f"{kind}_s{k}", kind, k, 12.0) for k in (0, 1)]):
        r = subprocess.run([PY, "-I", D + "/dvkey_read.py", kind, f"{kind}_s0", f"{kind}_s1"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        say(f"read {kind} rc {r.returncode} {(r.stdout if r.returncode == 0 else r.stderr)[-300:]!r}"); bad += [kind] if r.returncode else []
    else: bad.append(kind)
say(f"ZZ DVKEY DONE bad={bad} ZZ"); sys.exit(1 if bad else 0)
