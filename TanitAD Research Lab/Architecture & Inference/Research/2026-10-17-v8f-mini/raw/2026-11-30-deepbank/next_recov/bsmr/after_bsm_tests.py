"""MM (2026-12-19): start the read's gated tests (run_bsmr_tests.cmd) only after the mechanism's gated tests ended (next_recov/bsm/run_bsm_tests.rc
exists), so the two pytest drivers never open their 8 GiB memory gates at the same moment. Polls every 120 s, cap 36 h; writes after_bsm_tests.state."""
import os
import subprocess
import time

BSM_RC = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/run_bsm_tests.rc"
CMD = "F:\\TanitAD-scratch\\rollhist\\deepbank\\next_recov\\bsmr\\run_bsmr_tests.cmd"
ST = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/after_bsm_tests.state"


def state(m):
    with open(ST, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + m + "\n")


state("waiting for " + BSM_RC)
t0 = time.time()
while not os.path.exists(BSM_RC):
    if time.time() - t0 > 36 * 3600:
        state("gave up after 36 h")
        raise SystemExit(2)
    time.sleep(120)
state("bsm rc present: " + open(BSM_RC, encoding="utf-8").read().strip() + "; starting run_bsmr_tests.cmd")
rc = subprocess.run(["cmd", "/c", CMD], stdin=subprocess.DEVNULL).returncode
state(f"run_bsmr_tests.cmd ended rc {rc}")
