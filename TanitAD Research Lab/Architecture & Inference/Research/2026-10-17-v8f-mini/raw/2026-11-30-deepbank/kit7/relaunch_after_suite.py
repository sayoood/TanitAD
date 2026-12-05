#!/usr/bin/env python3
"""relaunch_after_suite.py -- MM 2026-12-04. Waits until the stopped T7 chain (FAIL at t7_mutants, 12-03 22:49Z) has exited, i.e. until
C:/Users/Admin/deepbank/t7_chain.rc is newer than epoch 1796345349, and then relaunches the chain ONLY if its G-SUITE run finished
(done_t7/suite_run.done). The relaunch skips finished steps, reruns the mutant run (M4 now caught by test_pins_tree_basename_isolated) and waits for
both label caches. Without suite_run.done it relaunches nothing and says so. Log: C:/Users/Admin/deepbank/t7_relaunch.out."""
import os
import subprocess
import sys
import time

T0 = 1796345349
RC = "C:/Users/Admin/deepbank/t7_chain.rc"
SUITE = "C:/Users/Admin/deepbank/done_t7/suite_run.done"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


deadline = time.time() + 24 * 3600
while not (os.path.isfile(RC) and os.path.getmtime(RC) > T0):
    if time.time() > deadline:
        say("ZZ RELAUNCH TIMEOUT ZZ the old chain did not exit within 24 h")
        sys.exit(3)
    time.sleep(60)
say("old chain exited: " + open(RC, encoding="utf-8", errors="replace").read().strip())
if not os.path.isfile(SUITE):
    say("ZZ RELAUNCH HELD ZZ no suite_run.done: G-SUITE did not finish green; nothing relaunched")
    sys.exit(2)
time.sleep(90)
r = subprocess.run([PY, "F:/TanitAD-scratch/rollhist/deepbank/kit3/launch_wmi.py", "F:/TanitAD-scratch/rollhist/deepbank/kit7/run_t7_chain.cmd"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
say("ZZ RELAUNCHED ZZ " + r.stdout.strip() + " " + r.stderr.strip())
sys.exit(0 if r.returncode == 0 else 1)
