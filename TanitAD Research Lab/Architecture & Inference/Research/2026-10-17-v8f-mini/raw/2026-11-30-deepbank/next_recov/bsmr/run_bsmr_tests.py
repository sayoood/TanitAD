"""run_bsmr_tests.py -- the gated test driver of the BSM read (next_recov/bsmr).  CPU only.  WRITTEN BECAUSE free commit was ~3 GiB when the read was built (rule: pytest only at >= 8.0 GiB free): NOT LAUNCHED by the builder.
  1. WAIT until free commit >= 8.0 GiB on 3 consecutive polls 120 s apart (cap 12 h, else STOP_WAITED_OUT).
  2. build/check_mutants_apply.py: every one of the mutants applies exactly once (no pytest).
  3. pytest on the WHOLE of test_bsm_read.py (never -k: a new test is only proven by running its whole file), stopping at the first failure (-x).  The real-data tests wait for their own 6.0 GiB (need_mem) and
     write PORT_CHECK_BHD.json, PORT_CHECK_BS.json and PORT_CHECK_BS4.json.
  4. the port check: PORT_CHECK_BS4.json exists and its max_abs_diff <= 1e-9 (the ported code on the BS4 files reproduces bs4r/RESULT_BS4.json's D_S4, CI and per-seed values).
  5. run_bsm_read_mutants.py: the unmutated copy must be GREEN and every one of the mutants RED (rc 0 only then); its own result file is MUTANTS_RESULT_BSM.txt.
  6. only after a fully green run: the pytest basetemps (C:/Users/Admin/deepbank/bsmr_bt) are deleted by literal path and logged (path, size) in deepbank/DELETIONS.log; after a failure they are kept for the diagnosis.
Records: tests.out (append-only), tests.state (one line per state change), run_bsmr_tests.rc (written by run_bsmr_tests.cmd).  Stops at the first failing step.
usage: python -I -u run_bsmr_tests.py [--wait-cap-s 43200] [--poll-s 120] [--need-gib 8.0]"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
DB = os.path.dirname(os.path.dirname(HERE)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
BT = "C:/Users/Admin/deepbank/bsmr_bt"
OUT, STATE = HERE + "/tests.out", HERE + "/tests.state"
DELLOG = DB + "/DELETIONS.log"
NEED_GIB, POLLS_NEEDED = 8.0, 3


def free_gib():
    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("ml", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def state(s):
    with open(STATE, "a", encoding="utf-8") as f:
        f.write(f"{now()} {s}\n")
    print(now(), s, flush=True)


def wait_for_memory(need, cap_s, poll_s, reader=free_gib, sleeper=time.sleep, clock=time.time):
    """True once `need` GiB were free on POLLS_NEEDED consecutive polls `poll_s` apart; False after cap_s"""
    t0, ok = clock(), 0
    while ok < POLLS_NEEDED:
        g = reader()
        ok = ok + 1 if g >= need else 0
        print(f"{now()} free commit {g:.2f} GiB, consecutive polls >= {need}: {ok}/{POLLS_NEEDED}", flush=True)
        if ok >= POLLS_NEEDED:
            return True
        if clock() - t0 > cap_s:
            return False
        sleeper(poll_s)
    return True


def step(name, cmd, env):
    state(f"RUNNING {name}")
    with open(OUT, "a", encoding="utf-8", errors="replace") as lf:
        lf.write(f"\n===== {now()} {name}: {' '.join(cmd)}\n")
        lf.flush()
        rc = subprocess.run(cmd, cwd=HERE, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT).returncode
        lf.write(f"===== {now()} {name} rc {rc}\n")
    state(f"{'OK' if rc == 0 else 'FAILED'} {name} rc {rc}")
    return rc


def port_check_ok(path=None):
    try:
        r = json.load(open(path or HERE + "/PORT_CHECK_BS4.json", encoding="utf-8"))
        return bool(isinstance(r.get("max_abs_diff"), (int, float)) and r["max_abs_diff"] <= 1e-9), r.get("max_abs_diff")
    except (OSError, ValueError):
        return False, None


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    cap = float(a[a.index("--wait-cap-s") + 1]) if "--wait-cap-s" in a else 12 * 3600.0
    poll = float(a[a.index("--poll-s") + 1]) if "--poll-s" in a else 120.0
    need = float(a[a.index("--need-gib") + 1]) if "--need-gib" in a else NEED_GIB
    state(f"WAITING for free commit >= {need} GiB on {POLLS_NEEDED} polls {poll:.0f} s apart (cap {cap / 3600:.1f} h)")
    if not wait_for_memory(need, cap, poll):
        state("STOP_WAITED_OUT (free commit never reached the gate)")
        return 1
    os.makedirs(BT + "/tmp", exist_ok=True)                              # pytest's basetemp parent must exist
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", TMP=BT + "/tmp", TEMP=BT + "/tmp")
    rc = step("check_mutants_apply", [PY, "-I", "-X", "utf8", HERE + "/build/check_mutants_apply.py"], env)
    if rc != 0:
        state("STOP_MUTANTS_DO_NOT_APPLY")
        return 1
    rc = step("pytest_whole_file", [PY, "-I", "-m", "pytest", "-q", "-x", "-rf", "-p", "no:cacheprovider", f"--basetemp={BT}/full", HERE + "/test_bsm_read.py"], env)
    if rc != 0:
        state("STOP_TESTS_FAILED (basetemps kept for the diagnosis)")
        return 1
    ok, mx = port_check_ok()
    state(f"{'OK' if ok else 'FAILED'} port_check_bs4 max_abs_diff {mx}")
    if not ok:
        state("STOP_PORT_CHECK")
        return 1
    rc = step("mutants", [PY, "-I", HERE + "/run_bsm_read_mutants.py"], env)
    if rc != 0:
        state("STOP_MUTANTS_NOT_ALL_RED (see MUTANTS_RESULT_BSM.txt)")
        return 1
    if os.path.isdir(BT):
        assert BT == "C:/Users/Admin/deepbank/bsmr_bt"
        n = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(BT) for f in fs)
        shutil.rmtree(BT, ignore_errors=True)
        with open(DELLOG, "a", encoding="utf-8") as f:
            f.write(f"{now()}  {BT}  {n} B  (own pytest basetemps of run_bsmr_tests.py after a fully green run; re-creatable)\n")
    state("DONE_ALL_GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
