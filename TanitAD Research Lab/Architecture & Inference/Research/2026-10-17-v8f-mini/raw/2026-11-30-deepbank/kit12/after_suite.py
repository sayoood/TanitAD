"""after_suite.py -- the detached tail of the kit12 build (CPU only; no GPU, no lock, no mint, no run folder). Waits (polling a file, never a model turn) until the G-SUITE run of tree_bs has written deepbank/bs_suite.rc,
then runs in order, each step waiting for >= 14 GiB free commit first, logging to kit12/after_suite.log and stopping at the first step whose rc is not accepted:
  1 compare        bs_suite.py compare            -> records/gsuite_bs.json (regressions vs tree_l2b's own result, the 11 new tests, the deliberate-regression arm)
  2 tree           bs_tree.py                     -> records/TREE_OK_BS.json refreshed
  3 test_gate      pytest test_bs_gate.py (whole file)           -> TEST_BS_GATE_RESULT.txt
  4 test_asup      pytest test_bs_asup_probe.py (whole file)     -> TEST_BS_ASUP_PROBE_RESULT.txt
  5 mutants        run_bs_mutants.py --workers 2                 -> MUTANTS_RESULT_BS.txt
  6 dry_green      dry_mint_plumbing_bs.py green                 -> DRY_PLUMBING_BS_GREEN.txt
  7 dry_mutants    dry_mint_plumbing_bs.py mutants clean         -> DRY_PLUMBING_BS_MUTANTS.txt
  8 records_gate   bs_records_gate.py (expected to REFUSE on the missing prereg / go record; the records themselves must read clean) -> RECORDS_GATE_BS.txt
  9 cleanup        own temp by literal path, logged in DELETIONS.log
Writes kit12/after_suite.rc = `DONE <n_ok>/<n>` when every step ran. usage: after_suite.py"""
import ctypes, glob, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
K = "F:/TanitAD-scratch/rollhist/deepbank/kit12"
D = "F:/TanitAD-scratch/rollhist/deepbank"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
LOG = K + "/after_suite.log"
DELLOG = D + "/DELETIONS.log"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def say(s):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}\n")


def wait_commit(need=14.0):
    prev = False
    while True:
        ok = free_commit_gib() >= need
        if ok and prev:
            return
        prev = ok
        time.sleep(30)


def run(name, argv, out=None, cwd=K + "/tmp", ok_rc=(0,)):
    wait_commit()
    say(f"step {name}: {' '.join(argv)}")
    fh = open(out, "w", encoding="utf-8") if out else subprocess.DEVNULL
    r = subprocess.run([PY] + argv, cwd=cwd, env=ENV, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if out:
        fh.write(f"\nRC {r.returncode}\n")
        fh.close()
    say(f"step {name}: rc {r.returncode}")
    return r.returncode in ok_rc


def rm_own(p):
    p = p.replace("\\", "/")
    assert p.startswith(K + "/tmp/"), p
    if os.path.isdir(p):
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
        shutil.rmtree(p, ignore_errors=True)
        with open(DELLOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (kit12 after_suite own temp)\n")
        say(f"cleanup: deleted {p} ({sz} B)")


def main():
    while not os.path.isfile(D + "/bs_suite.rc"):
        time.sleep(60)
    say("bs_suite.rc present: " + open(D + "/bs_suite.rc").read().strip())
    steps = [
        ("compare", [K + "/bs_suite.py", "compare"], K + "/GSUITE_COMPARE_BS.txt"),
        ("tree", [K + "/bs_tree.py"], K + "/TREE_RUN_BS.txt"),
        ("test_gate", ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bs_gate.py", "--basetemp=" + K + "/tmp/bt_gate"], K + "/TEST_BS_GATE_RESULT.txt"),
        ("test_asup", ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bs_asup_probe.py", "--basetemp=" + K + "/tmp/bt_asup"], K + "/TEST_BS_ASUP_PROBE_RESULT.txt"),
        ("mutants", ["-I", K + "/run_bs_mutants.py", "--tmp", K + "/tmp/mut", "--workers", "2"], K + "/mutants_run.log"),
        ("dry_green", ["-I", K + "/dry_mint_plumbing_bs.py", "green"], K + "/DRY_PLUMBING_BS_GREEN.txt"),
        ("dry_mutants", ["-I", K + "/dry_mint_plumbing_bs.py", "mutants", "clean"], K + "/DRY_PLUMBING_BS_MUTANTS.txt"),
        ("records_gate", ["-I", K + "/bs_records_gate.py"], K + "/RECORDS_GATE_BS.txt"),
    ]
    n_ok = 0
    for name, argv, out in steps:
        ok = run(name, argv, out, ok_rc=(0, 1) if name == "records_gate" else (0,))
        n_ok += bool(ok)
        if not ok:
            say(f"STOP at {name}")
            break
    for p in ("bs_suite_tmp", "bs_records_work", "bt_gate", "bt_asup", "mut", "bt_t7", "bt_t8", "bt_t9", "bt_l2b", "bt_bhd", "chain_dry", "dry_plumbing"):
        rm_own(f"{K}/tmp/{p}")
    open(K + "/after_suite.rc", "w").write(f"DONE {n_ok}/{len(steps)}\n")
    say(f"DONE {n_ok}/{len(steps)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
