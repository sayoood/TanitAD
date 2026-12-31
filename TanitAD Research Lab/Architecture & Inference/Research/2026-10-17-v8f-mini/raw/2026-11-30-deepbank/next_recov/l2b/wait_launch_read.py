#!/usr/bin/env python3
"""wait_launch_read.py (MM) -- start the L2B read only after the L2B training chain has ended with RC 0, so the read's CPU rollouts never
compete with the GPU smoke and the trainings for host memory. Polls C:/Users/Admin/deepbank/l2b_chain.rc every 60 s (cap 24 h). Chain rc not
"RC 0" -> the read is NOT started (rc 2). Log next_recov/l2b/wait_launch_read.log, status wait_launch_read.rc."""
import os, subprocess, sys, time

L2B = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b"
CHAIN_RC = "C:/Users/Admin/deepbank/l2b_chain.rc"
LOG = L2B + "/wait_launch_read.log"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def log(s):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + s + "\n")


def main():
    t0 = time.time()
    log("waiting for " + CHAIN_RC)
    while not os.path.exists(CHAIN_RC):
        if time.time() - t0 > 24 * 3600:
            log("STOP: no chain rc after 24 h; the read was not started")
            return 3
        time.sleep(60)
    time.sleep(5)
    rc = open(CHAIN_RC, encoding="utf-8", errors="replace").read().strip()
    log(f"chain rc file: {rc!r}")
    if rc != "RC 0":
        log("STOP: the chain did not end with RC 0; the read was not started")
        return 2
    for k in (0, 1):
        if not os.path.exists(f"C:/Users/Admin/lever3/runs/L2B_s{k}/ARM_DONE"):
            log(f"STOP: chain RC 0 but L2B_s{k}/ARM_DONE is missing; the read was not started")
            return 4
    p = subprocess.run([PY, "-I", "F:/TanitAD-scratch/rollhist/deepbank/kit10/launch_wmi.py", L2B + "/run_l2b_read.cmd"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("launch: " + (p.stdout + p.stderr).strip())
    return 0 if p.returncode == 0 else 5


if __name__ == "__main__":
    r = main()
    open(L2B + "/wait_launch_read.rc", "w", encoding="utf-8").write(f"RC {r}\n")
    sys.exit(r)
