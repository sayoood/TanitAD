"""smoke_guarded.py ARM ROOT -- run l3_gpu_smoke.py ARM --root ROOT as a child, with a free-commit guard (MM 2026-11-29).
Waits (up to --lock-wait-s, checking every 60 s) until the shared dev-box GPU lock is free, no chain marker exists, and free commit is
>= --start-gib; then starts the smoke (one lock try). If another holder wins the race the smoke records BLOCKED and the guard waits again.
While the child runs, free commit below --kill-gib (set above the bank's own 1.5 GiB shed level, so the smoke yields first) or a run past
--timeout-s kills the child tree (own process); the GPU lock is removed ONLY if it names this smoke's job and the child's pid.
It never touches another holder's lock. Record: ROOT/runs/ARM/gpu_smoke/SMOKE_GUARD.json; memory trace beside it."""
import argparse, ctypes, json, os, shutil, subprocess, sys, time

KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = MS(); m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def now():
    return time.strftime("%FT%TZ", time.gmtime())


ap = argparse.ArgumentParser()
ap.add_argument("arm")
ap.add_argument("root")
ap.add_argument("--start-gib", type=float, default=5.0)
ap.add_argument("--kill-gib", type=float, default=2.0)
ap.add_argument("--timeout-s", type=int, default=2700)
ap.add_argument("--lock-wait-s", type=int, default=12 * 3600)
ap.add_argument("--script", default="l3_gpu_smoke.py", choices=["l3_gpu_smoke.py", "l3_gpu_step_smoke.py"], help="the selfcheck smoke or the trainer-steps smoke (MM 2026-11-29)")
ap.add_argument("--sc-dir", default=None, help="passed to l3_gpu_smoke.py --sc-dir (the real arm: ROOT/runs/ARM/selfcheck)")
a = ap.parse_args()
out = f"{a.root}/runs/{a.arm}/gpu_smoke"
os.makedirs(out, exist_ok=True)
rec = {"arm": a.arm, "root": a.root, "start_utc": now(), "attempts": []}


def dump():
    json.dump(rec, open(f"{out}/SMOKE_GUARD.json", "w"), indent=1)


def run_once():
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONUNBUFFERED"] = "1"
    gs = f"{out}/GPU_SMOKE.json"
    if os.path.isfile(gs):
        os.remove(gs)                                     # own record of the previous (blocked) attempt
    att = {"start_utc": now(), "start_free_commit_gib": round(free_commit_gib(), 2)}
    logf = open(f"{out}/smoke_child.log", "a", encoding="utf-8")
    p = subprocess.Popen([PY, KIT + "/" + a.script, a.arm, "--root", a.root] + (["--sc-dir", a.sc_dir] if a.sc_dir else []), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=KIT)
    att["child_pid"] = p.pid
    lo, t0, why = 1e9, time.time(), None
    with open(f"{out}/smoke_memtrace.txt", "a") as tr:
        while p.poll() is None:
            v = free_commit_gib(); lo = min(lo, v)
            tr.write(f"{now()} {time.time() - t0:.0f} {v:.2f}\n"); tr.flush()
            if v < a.kill_gib:
                why = f"free commit {v:.2f} GiB < {a.kill_gib}"
            elif time.time() - t0 > a.timeout_s:
                why = f"timeout {a.timeout_s} s"
            if why:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                time.sleep(3)
                try:
                    # the venv's python.exe is a launcher: the lock names the INTERPRETER's pid, a child of p.pid, so match the job name and
                    # require the named pid to be dead (MM 2026-11-29: the first kill left this smoke's own lock behind, pid 59932)
                    h = json.load(open(LOCK, encoding="utf-8"))
                    alive = str(h.get("pid")) in subprocess.run(["tasklist", "/FI", f"PID eq {h.get('pid')}", "/NH"], capture_output=True, text=True, errors="replace").stdout
                    if h.get("job") == f"l3-gpu-smoke-{a.arm}" and not alive:
                        os.remove(LOCK); att["lock_removed_after_kill"] = h
                except (OSError, ValueError):
                    pass
                scr = f"F:/TanitAD-scratch/rollhist/lever3/kit/tmp_gpustep_{a.arm}"      # the step smoke's scratch: keep its small logs, then delete it
                if os.path.isdir(scr):
                    keep = f"{out}/killed_scratch_{len(rec['attempts'])}"
                    os.makedirs(keep, exist_ok=True)
                    n = 0
                    for r, _, fs in os.walk(scr):
                        for f in fs:
                            fp = os.path.join(r, f); n += os.path.getsize(fp)
                            if f.endswith((".log", ".jsonl", ".json", ".txt")) and os.path.getsize(fp) < 5_000_000:
                                shutil.copy2(fp, keep)
                    shutil.rmtree(scr)
                    with open("F:/TanitAD-scratch/rollhist/lever3/DELETIONS.log", "a", encoding="utf-8") as fh:
                        fh.write(f"{now()}  {scr}  {n} B  (own scratch of a killed GPU step smoke; small logs kept in {keep})\n")
                break
            time.sleep(2)
    att.update(rc=p.wait(), killed=why, min_free_commit_gib=round(lo, 2), wall_s=round(time.time() - t0, 1), end_utc=now())
    att["gpu_smoke"] = json.load(open(gs)) if os.path.isfile(gs) else None
    rec["attempts"].append(att)
    dump()
    return att


deadline = time.time() + a.lock_wait_s
while True:
    fc = free_commit_gib()
    if not os.path.exists(LOCK) and not os.path.exists(MARK) and fc >= a.start_gib:
        att = run_once()
        st = (att.get("gpu_smoke") or {}).get("status")
        if st != "BLOCKED" and not att["killed"]:
            rec["status"] = st
            break
        if att["killed"] and len([x for x in rec["attempts"] if x["killed"]]) >= 3:
            rec["status"] = "KILLED_3X"
            break
    if time.time() > deadline:
        rec["status"] = "WAITED_OUT"
        break
    rec["waiting"] = {"at": now(), "lock": os.path.exists(LOCK), "marker": os.path.exists(MARK), "free_commit_gib": round(fc, 2)}
    dump()
    time.sleep(60)
rec["end_utc"] = now()
dump()
print("ZZ SMOKE GUARD", rec["status"], json.dumps([{k: x.get(k) for k in ("rc", "killed", "min_free_commit_gib", "wall_s")} for x in rec["attempts"]]))
