r"""chain_fl_b2.py -- card PREREG_V8F_PROOF_ADD172 (+ AM1): the whole chain on box 2 (D:), detached, script-driven (no model turns). The chain of card ADD158
amendment 2 with this card's arms and read job.

  1. Takes the box-2 lock (D:/tanitad/finelabel/BOX2_BUSY.txt); if another BOX2_BUSY* file exists it starts nothing (STOP.txt "busy").
  2. build_store.py (ADD158's, root D:/tanitad/finelabel; start rule >= 42 GB free, floor 6 GB).
  3. F25DC_s148 (fine), F25DC_s149 (fine), R25DC_s150 (coarse, the replicate); a run stopped by the memory guard is retried every 10 min for up to 6 h.
     After each run: if its pace exceeds 0.80 s/step, no further run starts (STOP.txt "pace"; the store is kept for the PI).
  4. read_heads.py over the five heads (the three runs + card ADD158's G25DC_s148 / _s149) -> runs/READ.json.
  5. After the read the store (train/, eval/) is deleted by literal path, only if every run and the read gave a result without error; sizes in runs/DELETED_STORE.txt.
  6. A floor watcher polls D: every 60 s and stops only this chain's own child process tree below 6 GB free. Removes only its own lock. DONE.txt or STOP.txt.
Markers on stdout: ZZFL <step> <state> <utc>, ZZFL-END <state> <utc>. No HF token exists on box 2: the heads are banked from the dev box.

  D:\tanitad\venv\Scripts\python.exe -I D:\tanitad\finelabel\tools\chain_fl_b2.py
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

ROOT = "D:/tanitad/finelabel"
T = ROOT + "/tools"
RUNS = ROOT + "/runs"
BS = chr(92)
PY = BS.join(["D:", "tanitad", "venv", "Scripts", "python.exe"])
TMPD = BS.join(["D:", "tanitad", "tmp"])
FLOOR_GB = 6.0
PACE_MAX = 0.80
ARMS = (("F25DC_s148", "fine", 148, "K25D_s148", "40433c9b"), ("F25DC_s149", "fine", 149, "K25D_s149", "f5dcc2f5"), ("R25DC_s150", "coarse", 150, "K25D_s148", "40433c9b"))
C_HEADS = {"C25DC_s148": ("G25DC_s148", "6e380922"), "C25DC_s149": ("G25DC_s149", "bed44b62")}
sys.path.insert(0, T)
import box2_lock_fl as box2_lock  # noqa: E402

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


def jload(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:                                                                           # noqa: BLE001
        return {}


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
    lk = box2_lock.take("add172-finelabel-b2")
    if not lk:
        open(ROOT + "/STOP.txt", "w").write("busy: another BOX2_BUSY file exists %s at %s\n" % (box2_lock.others(), ts()))
        say("ZZFL-END busy", ts())
        return
    try:
        say(ts(), "chain_fl_b2 start, free GB", round(free_gb(), 2), "lock", lk)
        threading.Thread(target=watcher, daemon=True).start()

        def end(state):
            open(ROOT + ("/DONE.txt" if state == "all-done" else "/STOP.txt"), "w").write("%s %s\n" % (state, ts()))
            say("ZZFL-END", state, ts())

        rc = run([T + "/build_store.py", "--root", ROOT], ROOT + "/build_store.out")
        st = jload(ROOT + "/BUILD.json").get("status")
        say("ZZFL build", st, "rc", rc, ts())
        if STATE["floor"]:
            return end("floor")
        if st != "BUILT":
            return end("build-%s" % st)
        ref = T + "/ref"
        names = {}
        for tag, label, seed, refn, refsha in ARMS:
            out = RUNS + "/" + tag
            nm = None
            for _ in range(37):
                run([T + "/train_grid_fl.py", "--arm", "G25DC", "--label", label, "--root", ROOT, "--out", out, "--train-seed", str(seed),
                     "--ref-ckpt", "%s/%s.pt" % (ref, refn), "--ref-sha", refsha], RUNS + "/%s.log" % tag)
                if STATE["floor"]:
                    return end("floor")
                g = jload(out + "/GRID.json")
                nm = g.get("name")
                if nm != "GRID8X20-STOPPED-MEMORY":
                    break
                say(ts(), tag, "memory guard, retry in 10 min")
                time.sleep(600)
            sps = (g.get("train") or {}).get("s_per_step")
            names[tag] = {"name": nm, "eval141": g.get("eval141_name"), "error": g.get("error"), "s_per_step": sps}
            say("ZZFL run %s name=%s eval=%s err=%s s_per_step=%s %s" % (tag, nm, names[tag]["eval141"], names[tag]["error"], sps, ts()))
            if sps is not None and sps > PACE_MAX and tag != ARMS[-1][0]:
                return end("pace: %s ran %.3f s/step > %.2f" % (tag, sps, PACE_MAX))
        ok_runs = all(v["name"] and not v["error"] for v in names.values())
        heads = ["%s=%s/%s/head_30000.pt:%s" % (tag, RUNS, tag, ((jload(RUNS + "/%s/GRID.json" % tag).get("train") or {}).get("ckpt_sha256") or {}).get("30000", "")[:8])
                 for tag, *_ in ARMS]
        heads += ["%s=%s/add158/%s/head_30000.pt:%s" % (c, T, src, sha) for c, (src, sha) in C_HEADS.items()]
        rep = ["%s=%s/add158/%s/GRID.json" % (c, T, src) for c, (src, _) in C_HEADS.items()]
        args = [T + "/read_heads.py", "--root", ROOT, "--out", RUNS + "/READ.json"]
        for h in heads:
            args += ["--head", h]
        for r in rep:
            args += ["--repro", r]
        run(args, RUNS + "/read_heads.log")
        if STATE["floor"]:
            return end("floor")
        rd = jload(RUNS + "/READ.json")
        say("ZZFL read controls_all_pass=%s err=%s decision=%s %s" % (rd.get("controls_all_pass"), rd.get("error"), json.dumps(rd.get("decision")), ts()))
        ok_all = ok_runs and bool(rd) and not rd.get("error")
        with open(RUNS + "/DELETED_STORE.txt", "a") as f:
            for d in ("train", "eval"):
                p = ROOT + "/" + d
                if ok_all and os.path.isdir(p):
                    n = sum(os.path.getsize(os.path.join(a, b)) for a, _, fs in os.walk(p) for b in fs)
                    shutil.rmtree(p)
                    f.write("deleted %s (%.2f GB) at %s\n" % (p, n / 1e9, ts()))
                elif os.path.isdir(p):
                    f.write("kept %s: a run or the read gave no result or an error (%s)\n" % (p, ts()))
        end("all-done" if ok_all else "runs-incomplete")
    finally:
        say("ZZFL lock", "RELEASED" if box2_lock.release(lk) else "NOT-RELEASED", ts())


if __name__ == "__main__":
    main()
    sys.exit(0)
