"""prelaunch_bs4.py (MM) -- detached: kit13's CPU checks, then the chain (PREREG_L2_BS4). Each step waits for free commit (two readings 60 s apart), retries a host
MemoryError (10 min pause, at most 8 times), is skipped when its marker exists, and stops everything on any other failure. The chain is launched only after every step is green."""
import ctypes, os, subprocess, sys, time
D = "F:/TanitAD-scratch/rollhist/deepbank"; K = D + "/kit13"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
W = "C:/Users/Admin/deepbank/bs4_prelaunch"; os.makedirs(W, exist_ok=True)
class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
def free():
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf / 2**30
def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)
def wait(need):
    ok = 0; t0 = time.time()
    while ok < 2:
        ok = ok + 1 if free() >= need else 0
        if ok < 2: time.sleep(60)
    return time.time() - t0
B = "C:/Users/Admin/deepbank"
STEPS = [("rec_eval", 6, ["-I", K + "/bs_records.py", "eval"]), ("rec_ckptproc", 6, ["-I", K + "/bs_records.py", "ckptproc"]), ("rec_resume", 7, ["-I", K + "/bs_records.py", "resume"]),
         ("rec_assemble", 2, ["-I", K + "/bs_records.py", "assemble"]),
         ("asup_probe_tests", 5, ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bs_asup_probe.py", f"--basetemp={B}/bs4_bt_asup"]),
         ("dry_green", 5, ["-I", K + "/dry_mint_plumbing_bs.py", "green"]), ("dry_mutants", 5, ["-I", K + "/dry_mint_plumbing_bs.py", "mutants", "clean"]),
         ("records_gate", 2, ["-I", K + "/bs_records_gate.py"])]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", BS_W="4.0", BS_K="swap")
for name, need, argv in STEPS:
    if os.path.isfile(f"{W}/{name}.done"):
        say(f"{name}: done already"); continue
    for att in range(9):
        w = wait(need); log = f"{W}/{name}.att{att}.log"
        say(f"{name}: start, free {free():.1f} GiB after {w:.0f} s")
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([PY] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=B).returncode
        t = open(log, encoding="utf-8", errors="replace").read()
        if rc == 0: break
        if "MemoryError" in t or "Unable to allocate" in t or "DefaultCPUAllocator" in t or "WinError 1455" in t:
            say(f"{name}: rc {rc}, memory; pause 600 s"); time.sleep(600); continue
        break
    if rc != 0:
        say(f"ZZ BS4-PRE STOP {name} rc {rc}: {t[-400:]!r} ZZ"); sys.exit(1)
    open(f"{W}/{name}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); say(f"{name}: ok")
if not os.path.isfile(D + "/mm_bs/BS4_PREREG_LANDED.txt"):
    say("waiting for mm_bs/BS4_PREREG_LANDED.txt (the pre-registration must be in git before the chain)")
    while not os.path.isfile(D + "/mm_bs/BS4_PREREG_LANDED.txt"): time.sleep(30)
r = subprocess.run([PY, "-I", K + "/launch_wmi.py", K + "/run_bs_chain.cmd"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
say(f"chain launch rc {r.returncode} {r.stdout.strip()[-120:]}")
say("ZZ BS4-PRE " + ("CHAIN_LAUNCHED" if r.returncode == 0 else "STOP launch") + " ZZ"); sys.exit(r.returncode)
