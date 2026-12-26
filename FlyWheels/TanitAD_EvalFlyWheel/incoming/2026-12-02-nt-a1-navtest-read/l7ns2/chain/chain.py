"""chain.py -- the L7-NS-2 train-bank chain driver (one detached process; idempotent, resumable: every stage has a marker and skips when done).
Order: S1a (Thor copies; already running is adopted) -> S1b (pod copies) -> S2 export -> S3 bank + K1/K2 + v2ep delete -> S6a K6 -> [S4 metric cache || S5 GPU stage] -> S6b score + K7 -> cleanup.
Writes STATUS.txt every minute (per-script status files + markers). A stage failure writes markers/CHAIN.STOPPED and ends the chain (no stage is skipped)."""
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

import psutil  # noqa: E402

STOP = threading.Event()


def alive(script):
    pf = f"{MARK}/{os.path.splitext(script)[0]}.pid"
    if not os.path.exists(pf):
        return False
    try:
        pid = int(open(pf).read().strip())
        return psutil.pid_exists(pid) and script in " ".join(psutil.Process(pid).cmdline())
    except Exception:  # noqa: BLE001
        return False


def compose_status():
    while not STOP.is_set():
        lines = [f"{ts()}  chain.py pid {os.getpid()} alive"]
        sd = CHAIN + "/status"
        if os.path.isdir(sd):
            for f in sorted(os.listdir(sd)):
                if f.endswith(".txt"):
                    try:
                        lines.append(f"[{f[:-4]}] " + open(f"{sd}/{f}", encoding="utf-8").read().strip())
                    except OSError:
                        pass
        a, c = mem_gb()
        lines.append(f"C: free {free_gb():.1f} GB, RAM avail {a:.1f} GB, commit free {c:.1f} GB")
        lines.append("markers: " + " ".join(sorted(m for m in os.listdir(MARK) if not m.endswith(".pid"))))
        tmp = STATUS + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(lines) + "\n")
            os.replace(tmp, STATUS)
        except OSError:
            pass
        STOP.wait(60)


def start(script, *args):
    """Popen a stage script (own group, no window); record its pid so a restarted chain adopts it."""
    name = os.path.splitext(script)[0] + ("_" + args[0] if args else "")
    out = open(f"{LOGS}/{name}.out", "ab")
    p = subprocess.Popen([PY, "-u", f"{CHAIN}/{script}"] + list(args), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, creationflags=0x08000200,
                         cwd=CHAIN)
    if not args:
        open(f"{MARK}/{os.path.splitext(script)[0]}.pid", "w").write(str(p.pid))
    return p


def wait_for(proc_or_script, done_marker, label):
    """Block until the stage's done marker exists; fail loudly if its process ends without it."""
    if isinstance(proc_or_script, str):                      # adopt an already-running stage
        while alive(proc_or_script) and not has(done_marker):
            time.sleep(30)
        time.sleep(2)
    else:
        rc = proc_or_script.wait()
        log(f"{label} ended rc={rc}")
    if not has(done_marker):
        marker("CHAIN.STOPPED", f"{label}: process ended without {done_marker}")
        log(f"STOP: {label} did not write {done_marker}")
        return False
    return True


def stage(script, done_marker, *args, label=None):
    label = label or script
    if has(done_marker):
        return True
    if not args and alive(script):
        log(f"adopting running {script}")
        return wait_for(script, done_marker, label)
    need_free(label, 1.0)
    log(f"start {label}")
    return wait_for(start(script, *args), done_marker, label)


def main():
    if os.path.exists(f"{MARK}/CHAIN.STOPPED"):
        os.replace(f"{MARK}/CHAIN.STOPPED", f"{MARK}/CHAIN.STOPPED.prev")
    marker("CHAIN.started", f"pid {os.getpid()}")
    threading.Thread(target=compose_status, daemon=True).start()
    log(f"chain start pid {os.getpid()}")
    for script, done in (("s1_thor.py", "S1a.DONE"), ("s1_pod.py", "S1b.DONE")):
        if not stage(script, done):
            return 1
    for script, done in (("s2_export.py", "S2.DONE"), ("s3_bank.py", "S3.DONE")):
        if not stage(script, done):
            return 1
    if not has("S6a.DONE"):
        p = start("s6_score.py", "k6")
        p.wait()
        if not has("S6a.DONE"):
            marker("CHAIN.STOPPED", "K6 (scorer identity) did not pass; see controls/K6.json")
            return 1
    # parallel tracks: CPU cache and the GPU stage (armed, waits for the shared lock)
    procs = []
    if not has("S4.DONE"):
        procs.append((start("s4_cache.py"), "S4.DONE", "S4"))
    if not has("S5.DONE"):
        procs.append((start("s5_gpu.py"), "S5.DONE", "S5"))
    ok = True
    for p, done, label in procs:
        rc = p.wait()
        log(f"{label} ended rc={rc}")
        if not has(done):
            marker(f"{label}.FAILED.chain", f"rc={rc}")
            ok = False
    if not ok:
        marker("CHAIN.STOPPED", "S4 or S5 failed; see logs/")
        return 1
    p = start("s6_score.py", "bank")
    p.wait()
    if not has("S6b.DONE"):
        marker("CHAIN.STOPPED", "S6b K7 did not pass; see controls/K7.json")
        return 1
    # cleanup: the chunk dumps are merged + re-read verified (MERGE.json) -> remove the redundant chunk copies (own files, literal paths, logged)
    for nm in ("bank", "sample"):
        mj = f"{W}/fans/{nm}/MERGE.json"
        if os.path.exists(mj) and '"merged_reread_equal": true' in open(mj).read():
            for r, ds, fs in os.walk(f"{W}/fans/{nm}_chunks", topdown=False):
                for f in fs:
                    if f.startswith("q_R8_LEGAL") or f.startswith("fan_R8_LEGAL"):
                        delete_logged(os.path.join(r, f).replace("\\", "/"), f"cleanup: merged into fans/{nm} and re-read equal")
    marker("CHAIN.DONE", "all stages done")
    log("CHAIN DONE")
    STOP.set()
    time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
