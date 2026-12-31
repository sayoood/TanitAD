"""run_trainclip.py -- detached driver of PREREG_TRAINCLIP_DRAFT (CPU only). Modelled on dvkey/run_dvkey.py.
  --smoke   ONE real clip of BS4_s0 (dvkey.py --max-windows 1), only when free commit >= 12 GiB; writes out/SMOKE_RESULT.json (own peak, wall) and ends. Never run it if it would take > 10 minutes (it is about 1 minute).
  (none)    the four aged replays on the 141 training clips (BS4_s0, BS4_s1, BS_s0, BS_s1), then the two reads. Skip-done (out/<arm>.ok); batches kept across a stop (offset_replay_resume.py --key).
Rules: CPU only (CUDA_VISIBLE_DEVICES=-1); one copy at a time (its own lock file); a step starts only with its own cap + 6 GiB free commit; its own process tree is stopped below 6 GiB free or above the cap.
Writes only inside trainclip/ and C:/Users/Admin/deepbank/trainclip_tmp/. The replay's scratch dump (about 21 MB per arm) is deleted after the arm is ok."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
D = H + "/trainclip"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
T = "C:/Users/Admin/deepbank/trainclip_tmp"
LOCK = T + "/trainclip.lock"
OUT = D + "/out"
KILL_GIB = 6.0
SMOKE_MIN_GIB = 12.0
CAPS = (5.0, 6.5, 8.0)                 # own-tree private GiB: start at the first, raise after a stop for size (dvkey peaked at 4.1 on 141 eval clips with a 1 MB join; this join is 14.5k clips: unknown, the smoke measures it)
CAP_I = [0]
ARMS = (("BS4", 0), ("BS4", 1), ("BS", 0), ("BS", 1))
os.makedirs(OUT, exist_ok=True)
os.makedirs(T, exist_ok=True)


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]


def free():
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def wait_free(need, max_wait_s=172800, gap_s=30):
    t0, ok = time.time(), 0
    while ok < 2:
        ok = ok + 1 if free() >= need else 0
        if ok < 2:
            if time.time() - t0 > max_wait_s:
                raise SystemExit(f"STOP: free commit stayed below {need} GiB for {max_wait_s} s")
            time.sleep(gap_s)


env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")


def take_lock():
    import psutil
    while True:
        try:
            pid = int(open(LOCK).read().split()[0])
            alive = any("run_trainclip.py" in c for c in psutil.Process(pid).cmdline())
        except (OSError, ValueError, IndexError, psutil.Error):
            alive = False
        if not alive:
            break
        say(f"another copy runs (pid {pid}), waiting")
        time.sleep(300)
    open(LOCK, "w").write(str(os.getpid()))


def tree_gib(pid):
    import psutil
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


def capped(cmd, lg, min_free=None):
    cap = CAPS[CAP_I[0]]
    wait_free(min_free if min_free else cap + KILL_GIB)
    t0, peak, why = time.time(), 0.0, None
    with open(lg, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=T, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak, v = max(peak, tree_gib(p.pid)), free()
            why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {KILL_GIB}" if v < KILL_GIB else None
            if why:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)      # this process tree only
                break
            time.sleep(1.0)
        rc = p.wait()
    if why and why.startswith("own") and CAP_I[0] < len(CAPS) - 1:
        CAP_I[0] += 1
    wall = time.time() - t0
    say(f"  own peak {peak:.2f} GiB, {wall:.0f} s, rc {rc}" + (f", stopped: {why}" if why else ""))
    return {"rc": rc, "killed": why, "peak_gib": peak, "wall_s": wall}


def argv_ok(av):
    """the argv rule: only --tracks, --eval-cache, --eval-grid, --eval-join (and the path flags offset_replay.py rewrites) differ from the banked argv"""
    sel = json.load(open(D + "/SELECTION.json", encoding="utf-8"))
    arm = os.path.basename(av)[:-4]
    banked = [ln.rstrip("\n") for ln in open(sel["argv"][arm]["banked"], encoding="utf-8") if ln.strip()]
    ours = [ln.rstrip("\n") for ln in open(av, encoding="utf-8") if ln.strip()]
    if len(banked) != len(ours):
        return False
    ok_flags = ("--tracks", "--eval-cache", "--eval-grid", "--eval-join")
    return all(a == b or ours[i - 1] in ok_flags for i, (a, b) in enumerate(zip(ours, banked)))


def inputs_ready():
    sel = json.load(open(D + "/SELECTION.json", encoding="utf-8"))
    miss = [c for c in sel["clips"] if not os.path.isfile(f"{T}/cache/eval/clips/{c}.pt")]
    return not miss, miss


def replay(arm, extra=(), tag=None):
    tag = tag or arm
    rec = f"{OUT}/{tag}.npz"
    if os.path.isfile(f"{OUT}/{tag}.ok"):
        return True
    av = f"{D}/argv/{arm}.txt"
    if not os.path.isfile(av) or not argv_ok(av):
        say(f"{tag}: argv missing or breaks the argv rule: {av}")
        return False
    for att in range(400):
        say(f"{tag}: attempt {att}, free {free():.1f} GiB, own cap {CAPS[CAP_I[0]]}")
        lg = f"{OUT}/{tag}.att{att}.log"
        open(lg, "w").close()
        size = lambda: os.path.getsize(rec) if os.path.isfile(rec) else 0
        s0 = size()
        tool = [D_DVKEY] if extra else [H + "/offset_replay_resume.py"]
        r = capped([PY, "-I", *tool, av, f"{T}/{tag}", rec, *(extra or ["--key"])], lg, min_free=SMOKE_MIN_GIB if extra else None)
        if r["killed"]:
            say(f"{tag}: stopped by the memory guard ({r['killed']}), pause 120 s")
            time.sleep(120)
            continue
        t = open(lg, encoding="utf-8", errors="replace").read()
        if r["rc"] == 0:
            open(f"{OUT}/{tag}.ok", "w").write("ok")
            say(f"{tag}: ok {t.strip().splitlines()[-1][:200]}")
            if extra:
                json.dump({"arm": arm, "extra": list(extra), "peak_gib": r["peak_gib"], "wall_s": r["wall_s"], "free_gib_at_start": FREE0[0]}, open(f"{OUT}/SMOKE_RESULT.json", "w"), indent=1)
            shutil.rmtree(f"{T}/{tag}", ignore_errors=True)           # the replay's own scratch dump (literal path built from T and the arm tag)
            return True
        if any(x in t for x in ("MemoryError", "Unable to allocate", "DefaultCPUAllocator", "WinError 1455", "paging file")):
            say(f"{tag}: memory, pause 600 s")
            time.sleep(600)
            continue
        say(f"{tag}: rc {r['rc']} {t[-500:]!r}")
        if not extra and size() > s0:
            say(f"{tag}: new batches were kept, going on")
            time.sleep(60)
            continue
        return False
    return False


D_DVKEY = H + "/dvkey/dvkey.py"
FREE0 = [0.0]


def selftest():
    """synthetic: the argv rule accepts the four swapped values and refuses any other change; the memory helpers answer"""
    import tempfile
    assert free() > 0 and tree_gib(os.getpid()) > 0
    sel = {"argv": {"X": {"banked": None}}}
    with tempfile.TemporaryDirectory(dir=T) as d:
        b, o, o2 = d + "/b.txt", d + "/X.txt", d + "/X2.txt"
        open(b, "w").write("py\nbuild\n--tracks\nA\n--ckpt\nC1\n--eval-grid\nG\n")
        open(o, "w").write("py\nbuild\n--tracks\nA2\n--ckpt\nC1\n--eval-grid\nG2\n")
        open(o2, "w").write("py\nbuild\n--tracks\nA2\n--ckpt\nC2\n--eval-grid\nG2\n")
        sel["argv"]["X"]["banked"] = b
        json.dump({"argv": sel["argv"]}, open(D_SEL_TEST := d + "/sel.json", "w"))
        global D
        D0, D = D, d
        try:
            os.replace(D_SEL_TEST, d + "/SELECTION.json")
            assert argv_ok(o) is True
            os.replace(o2, d + "/X.txt")
            assert argv_ok(d + "/X.txt") is False
        finally:
            D = D0
    print("run_trainclip selftest PASS")


def main():
    take_lock()
    ok, miss = inputs_ready()
    if not ok:
        say(f"ZZ TRAINCLIP STOP: {len(miss)} clip files missing under {T}/cache/eval/clips; run make_inputs.py (copies 0.6 GB) ZZ")
        return 1
    if "--smoke" in sys.argv:
        FREE0[0] = free()
        if FREE0[0] < SMOKE_MIN_GIB:
            say(f"ZZ TRAINCLIP smoke NOT run: free commit {FREE0[0]:.1f} GiB < {SMOKE_MIN_GIB} ZZ")
            return 3
        return 0 if replay("BS4_s0", ("--max-windows", "1"), tag="SMOKE_BS4_s0") else 1
    bad = []
    for kind, k in ARMS:
        if not replay(f"{kind}_s{k}"):
            bad.append(f"{kind}_s{k}")
    for kind in ("BS", "BS4"):
        if all(f"{kind}_s{k}" not in bad for k in (0, 1)):
            r = subprocess.run([PY, "-I", "-X", "utf8", D + "/trainclip_read.py", kind, f"{kind}_s0", f"{kind}_s1"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            say(f"read {kind} rc {r.returncode} {(r.stdout if r.returncode == 0 else r.stderr)[-300:]!r}")
            bad += [kind] if r.returncode else []
    say(f"ZZ TRAINCLIP DONE bad={bad} ZZ")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        sys.exit(main())
