"""run_bsm_tests.py: wait until free commit >= 8.0 GiB on 3 polls in a row (poll every 120 s, up to 12 h), then run IN ORDER and stop at the first failure:
  1 tests/test_v8f_along_sup_code.py   2 tests/test_v8f_along_sup.py   3 tests/test_v8f_along_head.py   4 run_bsm_mutants.py
Writes bsm/tests.out (appended), bsm/tests.state (one line per step), bsm/run_bsm_tests.rc (0 = all green; 2 = gate never opened; else the failing step's rc).
usage: python -I -X utf8 run_bsm_tests.py   (CPU only; start it with run_bsm_tests.cmd; NOT launched by the build agent)"""
import os
import subprocess
import sys
import time

BSM = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm"
STACK = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/stack"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
GATE_GIB, POLLS, EVERY_S, MAX_S = 8.0, 3, 120, 12 * 3600
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/taniteval", "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
os.makedirs(BSM + "/tmp", exist_ok=True)


def free_gib():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"], capture_output=True, text=True)
    return float(r.stdout.strip().replace(",", "."))


def log(msg):
    with open(BSM + "/tests.out", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def state(msg):
    with open(BSM + "/tests.state", "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def wait_gate():
    t0, run = time.time(), 0
    while time.time() - t0 < MAX_S:
        g = free_gib()
        run = run + 1 if g >= GATE_GIB else 0
        state(f"gate free_commit {g:.2f} GiB, consecutive {run}/{POLLS}")
        if run >= POLLS:
            return True
        time.sleep(EVERY_S)
    return False


def finish(rc):
    open(BSM + "/run_bsm_tests.rc", "w", encoding="utf-8").write(str(rc) + "\n")
    state(f"END rc {rc}")
    sys.exit(rc)


STEPS = [
    ("test_v8f_along_sup_code", [PY, "-m", "pytest", "tests/test_v8f_along_sup_code.py", "-q", "-p", "no:cacheprovider", "--basetemp", BSM + "/tmp/pt1", "-x"], STACK),
    ("test_v8f_along_sup", [PY, "-m", "pytest", "tests/test_v8f_along_sup.py", "-q", "-p", "no:cacheprovider", "--basetemp", BSM + "/tmp/pt2", "-x"], STACK),
    ("test_v8f_along_head", [PY, "-m", "pytest", "tests/test_v8f_along_head.py", "-q", "-p", "no:cacheprovider", "--basetemp", BSM + "/tmp/pt3", "-x"], STACK),
    ("run_bsm_mutants", [PY, "-I", "-X", "utf8", BSM + "/run_bsm_mutants.py"], BSM),
]
state("start")
for name, cmd, cwd in STEPS:
    if not wait_gate():
        state(f"gate never opened before {name}")
        finish(2)
    state(f"RUN {name}")
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(f"===== {name} rc {r.returncode} =====\n{r.stdout[-6000:]}\n{r.stderr[-1500:]}")
    state(f"DONE {name} rc {r.returncode}")
    if r.returncode != 0:
        finish(r.returncode)
finish(0)
