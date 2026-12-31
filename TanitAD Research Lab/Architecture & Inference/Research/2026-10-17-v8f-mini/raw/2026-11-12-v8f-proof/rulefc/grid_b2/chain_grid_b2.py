r"""chain_grid_b2.py -- card PREREG_V8F_PROOF_ADD158 with amendments 1 and 2: the whole chain on box 2 (D:), detached, script-driven (no model turns).

  1. Takes the box-2 lock (BOX2_BUSY.txt); if another BOX2_BUSY* file exists it starts nothing (STOP.txt "busy").
  2. build_store.py (start rule >= 42 GB free; floor 6 GB) -> smoke_grid.py (stops if the projection exceeds 8 h) -> G25DC s148, G25DC s149, G25D s148.
  3. A floor watcher polls D: every 60 s and stops only this chain's own child process tree below 6 GB free.
  4. After the last read the store (train/, eval/) is deleted by literal path (only if all three runs gave a result without error), sizes logged in runs/DELETED_STORE.txt.
  5. Removes only its own lock (exact content match). Writes DONE.txt (all done) or STOP.txt (reason).
Markers on stdout: ZZGRID <step> <state> <utc>, ZZGRID-END <state> <utc>.  No HF token exists on box 2: the heads are banked from the dev box.

  D:\tanitad\venv\Scripts\python.exe -I D:\tanitad\grid8x20\tools\chain_grid_b2.py
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

ROOT = "D:/tanitad/grid8x20"
T = ROOT + "/tools"
RUNS = ROOT + "/runs"
BS = chr(92)
PY = BS.join(["D:", "tanitad", "venv", "Scripts", "python.exe"])
TMPD = BS.join(["D:", "tanitad", "tmp"])
FLOOR_GB = 6.0
sys.path.insert(0, T)
import box2_lock  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
           NUMEXPR_NUM_THREADS="4", ATEN_CPU_CAPABILITY="avx2", ONEDNN_MAX_CPU_ISA="AVX2", DNNL_MAX_CPU_ISA="AVX2", MKL_ENABLE_INSTRUCTIONS="AVX2",
           NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL", TEMP=TMPD, TMP=TMPD)
STATE = {"child": None, "floor": False}


def ts():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*a):
    print(*a, flush=True)


def free_gb():
    return shutil.disk_usage("D:\\").free / 1e9


def jget(p, key):
    try:
        return json.load(open(p, encoding="utf-8")).get(key)
    except Exception:                                                                           # noqa: BLE001
        return None


def run(args, log):
    """one child python under the shipped safe-mode pattern (start /b /wait /belownormal /affinity FF), output to <log>; returns its exit code."""
    cmd = ["cmd", "/c", "start", "", "/b", "/wait", "/belownormal", "/affinity", "FF", PY, "-I"] + args
    with open(log, "ab") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=ENV, cwd="D:/tanitad")
        STATE["child"] = p
        rc = p.wait()
        STATE["child"] = None
    return rc


def watcher():
    while True:
        time.sleep(60)
        f = free_gb()
        if f < FLOOR_GB:
            STATE["floor"] = True
            open(RUNS + "/FLOOR_STOP.txt", "w").write("D: free %.2f GB below %.0f GB at %s\n" % (f, FLOOR_GB, ts()))
            p = STATE["child"]
            if p is not None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            return


def main():
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(TMPD, exist_ok=True)
    lk = box2_lock.take("add158-grid8x20-b2")
    if not lk:
        open(ROOT + "/STOP.txt", "w").write("busy: another BOX2_BUSY file exists %s at %s\n" % (box2_lock.others(), ts()))
        say("ZZGRID-END busy", ts())
        return
    ok_all = False
    try:
        say(ts(), "chain_grid_b2 start, free GB", round(free_gb(), 2), "lock", lk)
        threading.Thread(target=watcher, daemon=True).start()

        def end(state):
            open(ROOT + ("/DONE.txt" if state == "all-done" else "/STOP.txt"), "w").write("%s %s\n" % (state, ts()))
            say("ZZGRID-END", state, ts())

        rc = run([T + "/build_store.py", "--root", ROOT], ROOT + "/build_store.out")
        st = jget(ROOT + "/BUILD.json", "status")
        say("ZZGRID build", st, "rc", rc, ts())
        if STATE["floor"]:
            return end("floor")
        if st != "BUILT":
            return end("build-%s" % st)
        ref = T + "/ref"
        run([T + "/smoke_grid.py", "--out", RUNS + "/smoke", "--ref-ckpt", ref + "/K25D_s148.pt", "--ref-sha", "40433c9b"], RUNS + "/smoke.out")
        if STATE["floor"]:
            return end("floor")
        try:
            pr = json.load(open(RUNS + "/smoke/SMOKE.json", encoding="utf-8"))["projection"]
        except Exception:                                                                       # noqa: BLE001
            pr = {"stop": True}
        say("ZZGRID smoke stop=%s total_h=%s %s" % (pr.get("stop", True), pr.get("total_hours"), ts()))
        if pr.get("stop", True) is not False:
            return end("smoke-stop")
        names = {}
        for arm, seed, refn, refsha in (("G25DC", 148, "K25D_s148", "40433c9b"), ("G25DC", 149, "K25D_s149", "f5dcc2f5"), ("G25D", 148, "K25D_s148", "40433c9b")):
            tag, out = "%s_s%d" % (arm, seed), RUNS + "/%s_s%d" % (arm, seed)
            nm = None
            for _ in range(37):
                run([T + "/train_grid_dev.py", "--arm", arm, "--out", out, "--train-seed", str(seed), "--ref-ckpt", "%s/%s.pt" % (ref, refn), "--ref-sha", refsha], RUNS + "/%s.log" % tag)
                if STATE["floor"]:
                    return end("floor")
                nm = jget(out + "/GRID.json", "name")
                if nm != "GRID8X20-STOPPED-MEMORY":
                    break
                say(ts(), tag, "memory guard, retry in 10 min")
                time.sleep(600)
            names[tag] = {"name": nm, "eval141": jget(out + "/GRID.json", "eval141_name"), "error": jget(out + "/GRID.json", "error")}
            say("ZZGRID run %s name=%s eval=%s err=%s %s" % (tag, nm, names[tag]["eval141"], names[tag]["error"], ts()))
        ok_all = all(v["name"] and not v["error"] for v in names.values())
        log = RUNS + "/DELETED_STORE.txt"
        with open(log, "a") as f:
            for d in ("train", "eval"):
                p = ROOT + "/" + d
                if ok_all and os.path.isdir(p):
                    n = sum(os.path.getsize(os.path.join(a, b)) for a, _, fs in os.walk(p) for b in fs)
                    shutil.rmtree(p)
                    f.write("deleted %s (%.2f GB) at %s\n" % (p, n / 1e9, ts()))
                elif os.path.isdir(p):
                    f.write("kept %s: a run gave no result or an error (%s)\n" % (p, ts()))
            for r in ("G25DC", "G25D"):
                h = RUNS + "/smoke/%s/head_200.pt" % r
                if os.path.exists(h):
                    f.write("deleted %s (%d bytes) at %s\n" % (h, os.path.getsize(h), ts()))
                    os.remove(h)
        end("all-done" if ok_all else "runs-incomplete")
    finally:
        say("ZZGRID lock", "RELEASED" if box2_lock.release(lk) else "NOT-RELEASED", ts())


if __name__ == "__main__":
    main()
    sys.exit(0)
