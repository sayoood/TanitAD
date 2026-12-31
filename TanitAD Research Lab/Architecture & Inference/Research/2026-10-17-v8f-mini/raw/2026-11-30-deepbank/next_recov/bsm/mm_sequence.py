"""MM (2026-12-19): one sequence for the BSM build, so no two memory-gated drivers open at the same moment and training starts as soon as
every check is green (PI go "Yes, build and run", next_recov/bsm/records/PI_GO_BSM.json). Each driver keeps its own memory gate.
  1. wait for next_recov/bsm/run_bsm_tests.rc (the mechanism's tests + mutants); continue only if it reads exactly 0;
  2. run kit14/run_kit14_checks.cmd (its own 8 GiB gate); continue only if kit14/run_kit14_checks.rc reads exactly `RC 0`;
  3. run kit14/run_prelaunch_bsm.cmd: it re-checks everything and launches run_bsm_chain.cmd only when all holds (the chain gates training at
     15 GiB free on 3 polls); continue only if C:/Users/Admin/deepbank/bsm_prelaunch.rc reads exactly `RC 0`;
  4. run next_recov/bsmr/run_bsmr_tests.cmd (the read's tests, port check, mutants; its own 8 GiB gate), CPU only, while the chain runs.
State: next_recov/bsm/mm_sequence.state (append). rc: next_recov/bsm/mm_sequence.rc (0 = all four steps done; else the step that stopped)."""
import os
import subprocess
import sys
import time

D = "F:/TanitAD-scratch/rollhist/deepbank"
ST = D + "/next_recov/bsm/mm_sequence.state"
RC = D + "/next_recov/bsm/mm_sequence.rc"


def state(m):
    with open(ST, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + m + "\n")


def end(rc, m):
    state(f"END rc {rc}: {m}")
    open(RC, "w", encoding="utf-8").write(f"{rc}\n")
    sys.exit(rc)


def read(p):
    return open(p, encoding="utf-8", errors="replace").read().strip() if os.path.exists(p) else None


def run_cmd(path):
    w = path.replace("/", "\\")
    state("run " + w)
    return subprocess.run(["cmd", "/c", w], stdin=subprocess.DEVNULL).returncode


state("start")
t0 = time.time()
while not os.path.exists(D + "/next_recov/bsm/run_bsm_tests.rc"):
    if time.time() - t0 > 48 * 3600:
        end(1, "the mechanism tests never ended (48 h)")
    time.sleep(120)
r1 = read(D + "/next_recov/bsm/run_bsm_tests.rc")
state(f"step 1 mechanism tests rc {r1!r}")
if r1 != "0":
    end(1, "mechanism tests not green: fix first, nothing else runs")
run_cmd(D + "/kit14/run_kit14_checks.cmd")
r2 = read(D + "/kit14/run_kit14_checks.rc")
state(f"step 2 kit14 checks rc {r2!r}")
if r2 != "RC 0":
    end(2, "kit14 checks not green: fix first, no launch")
run_cmd(D + "/kit14/run_prelaunch_bsm.cmd")
r3 = read("C:/Users/Admin/deepbank/bsm_prelaunch.rc")
state(f"step 3 prelaunch rc {r3!r}")
if r3 != "RC 0":
    end(3, "prelaunch refused: no chain launched")
run_cmd(D + "/next_recov/bsmr/run_bsmr_tests.cmd")
r4 = read(D + "/next_recov/bsmr/run_bsmr_tests.rc")
state(f"step 4 read tests rc {r4!r}")
end(0 if r4 == "RC 0" else 4, "sequence done" if r4 == "RC 0" else "read tests not green: the read must not run until fixed")
