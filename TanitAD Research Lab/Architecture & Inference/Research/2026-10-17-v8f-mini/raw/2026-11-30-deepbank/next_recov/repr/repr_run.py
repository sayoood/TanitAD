"""repr_run.py -- memory-gated launcher of repr_replay.py for one or more arms (as next_recov/run_replays.py: two readings 60 s apart >= the floor, kill guard < 1.0 GiB, retries 600 s apart).
usage: python -I repr_run.py [--max-windows N] LABEL=ARGV_TXT [LABEL=ARGV_TXT ...]     (record: repr/REPR_<LABEL>.npz; N=0: full, 1,271 windows per arm)"""
import os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from memfree import free_gib
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RP = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/repr"
args = sys.argv[1:]
MAXW = 0
if args and args[0] == "--max-windows":
    MAXW = int(args[1]); args = args[2:]
N_WIN, TRIES, COOL = 1271, 6, 600
FLOOR = 10.0 if MAXW else 12.5
def say(m): print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), m, flush=True)
def n_rec(p):
    try: return len(np.load(p)["ci"])
    except Exception: return 0
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
for spec in args:
    label, argv = spec.split("=", 1)
    rec = f"{RP}/REPR_{label}.npz" if not MAXW else f"{RP}/smoke/REPR_{label}_smoke.npz"
    os.makedirs(os.path.dirname(rec), exist_ok=True)
    for attempt in range(1, TRIES + 1):
        if not MAXW and n_rec(rec) == N_WIN: break
        waited = 0
        while True:
            a = free_gib(); time.sleep(60); b = free_gib()
            if min(a, b) >= FLOOR: break
            waited += 60
        say(f"{label} attempt {attempt}: start (free {a:.2f}/{b:.2f} GiB, waited {waited} s)")
        out = f"{RP}/out_{label}" + ("_smoke" if MAXW else "")
        log = open(f"{RP}/replay_{label}{'_smoke' if MAXW else ''}.log", "a", encoding="utf-8")
        cmd = [PY, "-I", f"{RP}/repr_replay.py", argv, out, rec] + (["--max-windows", str(MAXW)] if MAXW else [])
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=0x08000000)
        killed, low = False, 99.0
        while p.poll() is None:
            f = free_gib(); low = min(low, f)
            if f < 1.0: p.kill(); killed = True; break
            time.sleep(2)
        rc = p.wait(); log.close(); n = n_rec(rec)
        say(f"{label} attempt {attempt}: rc {rc} killed {killed} min free {low:.2f} GiB recorded {n}")
        if MAXW and rc == 0: break
        if n == N_WIN: break
        if not killed:
            say(f"ZZ REPLAY FAIL ZZ {label} rc {rc} recorded {n}"); sys.exit(1)
        time.sleep(COOL)
    else:
        say(f"ZZ REPLAY FAIL ZZ {label} stopped by memory {TRIES} times"); sys.exit(1)
say("ZZ REPLAYS DONE ZZ")
