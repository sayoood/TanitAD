#!/usr/bin/env python3
"""db_bank_chain.py -- DEEPBANK banks (card PREREG_V8F_DEEPBANK, frozen before this runs): bank s0 -> k-bank-repro s0 -> bank s1 -> k-bank-repro s1. CPU only. The MM launches it detached.
Each bank: db_bank_gen.py gen --ticks 1,2,3 with lever 3's shard count (4), threads (4) and batch (32), so every tick-1/2 chunk has lever 3's batch composition (k-bank-repro is then BITWISE);
the generator, its BANK_CHECK and l3_bank_check run inside db_bank_gen.py. k-bank-repro: db_repro.py against lever 3's bank of the same seed (full mode: equal key sets, every tick-1/2 row bitwise equal).
Resumable: each step writes C:/Users/Admin/deepbank/done_db/<step>.done after its checks; a relaunch skips finished steps (a bank's own shards resume too). First failure stops with `ZZ DB CHAIN FAIL ZZ <step>`.
It never trains, mints or deletes anything."""
import os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
K2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
R = "C:/Users/Admin/deepbank"
DONE = R + "/done_db"
os.makedirs(DONE, exist_ok=True)


def say(m):
    print(time.strftime("%FT%TZ", time.gmtime()), m, flush=True)


def step(name, args):
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done, skipped")
        return
    say(f"step {name}: {' '.join(args)}")
    rc = subprocess.run([PY, "-u"] + args).returncode
    if rc != 0:
        say(f"ZZ DB CHAIN FAIL ZZ {name} rc={rc}")
        sys.exit(1)
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")


def free_commit_gib():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                    ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2 ** 30


def wait_commit(name, need=6.6, max_s=24 * 3600):
    """the generator refuses (rc 3) below one shard + 1.5 GiB of free commit; the box is shared, so wait for two readings 60 s apart at or above it"""
    if os.path.isfile(f"{DONE}/{name}.done"):
        return
    t0, prev = time.time(), False
    while True:
        fc = free_commit_gib()
        if fc >= need and prev:
            say(f"{name}: free commit {fc:.1f} GiB after {time.time() - t0:.0f} s of waiting")
            return
        prev = fc >= need
        if time.time() - t0 > max_s:
            say(f"ZZ DB CHAIN FAIL ZZ {name} free commit {fc:.1f} GiB < {need} for {max_s} s")
            sys.exit(3)
        time.sleep(60)


for s in (0, 1):
    wait_commit(f"bank_s{s}")
    step(f"bank_s{s}", [K2 + "/db_bank_gen.py", "gen", "--seed", str(s), "--ticks", "1,2,3", "--cache", "E:/TanitAD-scratch/lever3/cache_union",
                        "--join", "C:/Users/Admin/lever3/merged/join_union.npz", "--tracks", "C:/Users/Admin/lever3/merged/native_tracks_union.pt",
                        "--out", f"{R}/bank/s{s}", "--shards", "4", "--threads", "4", "--max-par", "2", "--resume-every", "100"])
    step(f"repro_s{s}", [K2 + "/db_repro.py", "--new", f"{R}/bank/s{s}", "--old", f"C:/Users/Admin/lever3/bank/s{s}", "--out", f"{R}/bank/s{s}/K_BANK_REPRO.json"])
# the read port's KEY CONTROL (after the banks: the two compete for the shared box's commit): T6 := lever 3's D9K dumps must reproduce lever 3's read field by field;
# then its swap-pair mutant must go RED; then the whole test file with no skip. Each waits for lever 3's read gate (12 GiB) plus a margin.
RD = "F:/TanitAD-scratch/rollhist/deepbank/read"
wait_commit("identity", need=12.5)
step("identity", ["-I", RD + "/db_identity_run.py", "--steps", "aged,frozen,decide,names,compare"])
wait_commit("identity_mutant_run", need=12.5)
if not os.path.isfile(f"{DONE}/identity_mutant_run.done"):
    say("step identity_mutant_run (expected RED; its rc is read by the next step)")
    subprocess.run([PY, "-I", RD + "/db_identity_run.py", "--mutant", "swap-pair", "--steps", "stage,aged,compare"])
    open(f"{DONE}/identity_mutant_run.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
step("identity_mutant_red", [K2 + "/db_chain_checks.py", "mutant-red"])
wait_commit("pytest_read", need=12.5)
step("pytest_read", [K2 + "/db_chain_checks.py", "pytest-noskip"])
say("ZZ DB CHAIN DONE ZZ")
