#!/usr/bin/env python3
"""wait_compare_l2b.py (MM) -- wait for the detached G-SUITE run to end (F:/.../l2b_suite.rc), then run `l2b_suite.py compare` once.
Polls by script every 60 s, cap 12 h. Suite rc not 0 -> no compare, rc 2. Writes kit10/compare_after.rc ("RC n") and logs to kit10/compare_after.log."""
import os, subprocess, sys, time

DB = "F:/TanitAD-scratch/rollhist/deepbank"
RC = DB + "/l2b_suite.rc"
OUT = DB + "/kit10/compare_after.log"
DONE = DB + "/kit10/compare_after.rc"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def log(s):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + s + "\n")


def main():
    t0 = time.time()
    while not os.path.exists(RC):
        if time.time() - t0 > 12 * 3600:
            log("STOP: no l2b_suite.rc after 12 h")
            return 3
        time.sleep(60)
    time.sleep(5)
    rc_txt = open(RC, encoding="utf-8", errors="replace").read().strip()
    log(f"suite rc file: {rc_txt!r}")
    if rc_txt != "RC 0":
        log("STOP: the suite run did not end with RC 0; compare not run")
        return 2
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    with open(OUT, "a", encoding="utf-8") as f:
        p = subprocess.run([PY, "-u", "-I", DB + "/kit10/l2b_suite.py", "compare"], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, cwd="C:/Users/Admin/deepbank")
    log(f"compare rc {p.returncode}")
    return p.returncode


if __name__ == "__main__":
    r = main()
    open(DONE, "w", encoding="utf-8").write(f"RC {r}\n")
    sys.exit(r)
