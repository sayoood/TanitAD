"""db_identity_run.py -- the KEY CONTROL, end to end (CPU, no new rollout): the T6 slot is filled with lever 3's D9K dumps (renamed copy under identity/stage), the ported read runs
(aged engine read, frozen readers, decide for both ages, names) and db_identity_compare.py compares every field with lever 3's RESULT_AGED.json / RESULT_FRESH_DECIDE.json /
RESULT_AGED_DECIDE.json / NAMES.json.  Outputs only under deepbank/read/identity/ (or identity_mutant/ with --mutant swap-pair, where the comparison must go RED).
Lever 3's dumps are read in place; identity/L3_SNAP_BEFORE.json and L3_SNAP_AFTER.json (size + mtime of every file read) must be equal.
Memory: every step waits for free commit >= --start-gib (default 12.0, lever 3's gate) UNLESS --no-wait, in which case a start below it is REFUSED (rc 3) and HANDOFF is the answer; while a step runs, free
commit below --kill-gib kills it (own process tree).  The script never loops waiting: one check per step.
usage: python db_identity_run.py [--mutant swap-pair] [--start-gib 12] [--kill-gib 1.0] [--steps stage,aged,frozen,decide,names,compare]"""
import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
L3 = "F:/TanitAD-scratch/rollhist/lever3/read"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_gib():
    m = MS(); m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


ap = argparse.ArgumentParser()
ap.add_argument("--mutant", choices=("swap-pair",))
ap.add_argument("--start-gib", type=float, default=12.0)
ap.add_argument("--kill-gib", type=float, default=1.0)
ap.add_argument("--steps", default="stage,aged,frozen,decide,names,compare")
a = ap.parse_args()
W = HERE + ("/identity_mutant" if a.mutant else "/identity")
os.makedirs(W, exist_ok=True)
STG, FZ = W + "/stage", W + "/frozen"
REC = {"mutant": a.mutant, "steps": []}


def dump():
    json.dump(REC, open(W + "/IDENTITY_RUN.json", "w"), indent=1)


def run(step, cmd, need_gib):
    fg = free_gib()
    if fg < need_gib:
        REC["steps"].append({"step": step, "refused": f"free commit {fg:.2f} GiB < {need_gib}", "pass": False}); dump()
        print(f"REFUSED {step}: free commit {fg:.2f} GiB < {need_gib} GiB; see HANDOFF.md")
        sys.exit(3)
    t0, lo, killed = time.time(), 1e9, None
    with open(W + f"/{step}.log", "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            v = free_gib(); lo = min(lo, v)
            if v < a.kill_gib:
                killed = f"free commit {v:.2f} GiB < {a.kill_gib}"
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                break
            time.sleep(3)
        rc = p.wait()
    REC["steps"].append({"step": step, "rc": rc, "killed": killed, "start_free_gib": round(fg, 2), "min_free_gib": round(lo, 2), "wall_s": round(time.time() - t0, 1), "pass": rc == 0 and not killed}); dump()
    if rc or killed:
        print(f"STOP {step} rc {rc} killed {killed}")
        sys.exit(1)


steps = a.steps.split(",")
if "stage" in steps:
    run("stage", [PY, "-I", HERE + "/db_read.py", "stage", "--stage", STG, "--identity"], 0)
if "aged" in steps:
    run("aged", [PY, "-I", HERE + "/db_read.py", "aged", "--stage", STG, "--out", W + "/RESULT_AGED.json"] + (["--mutant", a.mutant] if a.mutant else []), a.start_gib)
if "frozen" in steps:
    run("frozen", [PY, "-I", HERE + "/db_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"] + [], a.start_gib)
if "decide" in steps:
    for age in ("fresh", "aged"):
        q3 = sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True)); hw = sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))
        assert len(q3) == 1 and len(hw) == 1, (age, q3, hw)
        run(f"decide_{age}", [PY, "-I", HERE + "/db_read.py", "decide", "--q3", q3[0], "--hw", hw[0], "--out", W + f"/RESULT_{age.upper()}_DECIDE.json"], 0)
if "names" in steps:
    run("names", [PY, "-I", HERE + "/db_names.py", "--aged", W + "/RESULT_AGED.json", "--fresh", W + "/RESULT_FRESH_DECIDE.json", "--aged-frozen", W + "/RESULT_AGED_DECIDE.json", "--out", W + "/NAMES.json"], 0)
if "compare" in steps:
    cmd = [PY, "-I", HERE + "/db_identity_compare.py", "--out", W + "/IDENTITY_COMPARE.json"]
    for k, f in (("aged", "RESULT_AGED.json"), ("fresh", "RESULT_FRESH_DECIDE.json"), ("aged-decide", "RESULT_AGED_DECIDE.json")):
        if os.path.isfile(W + "/" + f):
            cmd += [f"--l3-{k}", f"{L3}/{f}", f"--new-{k}", W + "/" + f]
    run("compare", cmd, 0)
    run("snap_after", [PY, "-I", HERE + "/snap_l3.py", W + "/L3_SNAP_AFTER.json"], 0)
print("IDENTITY RUN DONE", json.dumps([(s["step"], s.get("pass")) for s in REC["steps"]]))
