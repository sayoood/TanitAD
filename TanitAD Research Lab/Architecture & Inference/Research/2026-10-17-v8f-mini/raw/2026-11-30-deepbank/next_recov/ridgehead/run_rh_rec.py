"""run_rh_rec.py -- PREREG_RIDGEHEAD step 1 (recording only): replay BS_s0 / BS_s1 on the 141 frozen TRAINING clips (trainclip/argv/BS_s{k}.txt)
through codecarry/codecarry.py, whose _h.npz gives h_own and dv at the first scored call of each aged window. A 3-clip smoke first.
Starts a replay only with START_GIB free commit; stops its own process tree above its cap or below KILL_GIB free (the rule agreed with
the REFe session). CPU only. Writes ridgehead/out/rec/<tag>{.npz,_code.npz,_h.npz,.ok,.attN.log}; the driver log is its stdout."""
import ctypes, os, subprocess, sys, time
import psutil
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
D = NR + "/ridgehead/out/rec"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
T = "C:/Users/Admin/deepbank/rh_tmp"; os.makedirs(D, exist_ok=True); os.makedirs(T, exist_ok=True)
KILL_GIB, START_GIB, CAPS, CAP_I = 6.0, 10.2, (5.0, 7.0), [0]
LOCK = "C:/Users/Admin/deepbank/sup/rh_rec.lock"
ARGV = NR + "/trainclip/argv/BS_s{k}.txt"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]


def free():
    m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf / 2**30


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def wait_free(need):
    ok = 0
    while ok < 3:
        ok = ok + 1 if free() >= need else 0
        if ok < 3:
            time.sleep(30)


def tree_gib(pid):
    n = 0
    try:
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try:
                n += q.memory_info().private
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return n / 2**30


def capped(cmd, lg):
    cap = CAPS[CAP_I[0]]; wait_free(START_GIB); t0, peak, why = time.time(), 0.0, None
    with open(lg, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=T, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak, v = max(peak, tree_gib(p.pid)), free()
            why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {KILL_GIB}" if v < KILL_GIB else None
            if why:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); break
            time.sleep(1.0)
        rc = p.wait()
    if why and why.startswith("own") and CAP_I[0] < len(CAPS) - 1:
        CAP_I[0] += 1
    say(f"  own peak {peak:.2f} GiB, {time.time() - t0:.0f} s, rc {rc}" + (f", stopped: {why}" if why else ""))
    return {"rc": rc, "killed": why}


def replay(tag, k, extra=()):
    rec, ok = f"{D}/{tag}.npz", f"{D}/{tag}.ok"
    if os.path.isfile(ok):
        return True
    for att in range(400):
        say(f"{tag}: attempt {att}, free {free():.1f} GiB, own cap {CAPS[CAP_I[0]]}"); lg = f"{D}/{tag}.att{att}.log"; open(lg, "w").close()
        r = capped([PY, "-I", NR + "/codecarry/codecarry.py", ARGV.format(k=k), f"{T}/{tag}", rec, *extra], lg)
        if r["killed"]:
            say(f"{tag}: stopped by the memory guard ({r['killed']}), pause 120 s"); time.sleep(120); continue
        t = open(lg, encoding="utf-8", errors="replace").read()
        if r["rc"] == 0:
            open(ok, "w").write("ok"); say(f"{tag}: ok {t.strip().splitlines()[-1][:200]}"); return True
        if any(x in t for x in ("MemoryError", "Unable to allocate", "DefaultCPUAllocator", "WinError 1455", "paging file")):
            say(f"{tag}: memory, pause 600 s"); time.sleep(600); continue
        say(f"{tag}: rc {r['rc']} {t[-900:]!r}"); return False
    return False


def smoke_ok():
    import numpy as np
    z, h = np.load(f"{D}/SMOKE_BS_s0_code.npz"), np.load(f"{D}/SMOKE_BS_s0_h.npz")
    e = {"n": int(z["ci"].size), "labelled": int(z["has"].sum()), "own2": float(np.abs(z["OWN2"] - z["OWN"]).max()),
         "h_rows": int(h["h_own"].shape[0]), "h_finite": bool(np.isfinite(h["h_own"]).all()), "sign": float(np.abs(-z["dv"] - (z["logged_v"] - z["own_v"])).max())}
    say(f"smoke check {e}")
    return e["n"] >= 20 and e["labelled"] > 0 and e["own2"] <= 1e-6 and e["h_rows"] == e["n"] and e["h_finite"] and e["sign"] <= 1e-5


def main():
    try:
        pid = int(open(LOCK).read().split()[0]); alive = any("run_rh_rec.py" in c for c in psutil.Process(pid).cmdline())
    except (OSError, ValueError, IndexError, psutil.Error):
        alive = False
    if alive:
        say("another copy runs, exit"); return 3
    open(LOCK, "w").write(str(os.getpid()))
    if not (replay("SMOKE_BS_s0", 0, ("--max-windows", "3")) and smoke_ok()):
        say("ZZ RH-REC STOP smoke ZZ"); return 1
    bad = [f"BS_s{k}" for k in (0, 1) if not replay(f"BS_s{k}", k)]
    say(f"ZZ RH-REC DONE bad={bad} ZZ"); open(NR + "/ridgehead/out/rec.rc", "w").write(f"RC {1 if bad else 0} {bad}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
