"""patch_memretry.py -- MM 2026-12-02: a memory kill or host OOM is "not yet run", not a failure. Patches two DEEPBANK drivers in place
(copies of the originals go to run_logs/ first, once):
  kit2/db_bank_chain.py : identity, identity_mutant_run and pytest_read retry up to 6 times, 600 s apart, when stopped by memory.
  read/db_read_seq.py   : aged_read and frozen_read run guarded and retry up to 6 times, 600 s apart, when stopped by memory.
No read computation changes; every pass bar is unchanged. Exact-string replacement, each must match once; line endings preserved."""
import os, shutil, sys

D = "F:/TanitAD-scratch/rollhist/deepbank"
RL = D + "/run_logs"


def patch(path, backup, pairs):
    raw = open(path, "rb").read()
    crlf = b"\r\n" in raw
    txt = raw.decode("utf-8").replace("\r\n", "\n")
    if not os.path.exists(backup):
        shutil.copyfile(path, backup)
    for old, new in pairs:
        n = txt.count(old)
        if n != 1:
            sys.exit(f"{path}: expected 1 match, found {n}: {old[:80]!r}")
        txt = txt.replace(old, new)
    out = txt.replace("\n", "\r\n") if crlf else txt
    open(path, "wb").write(out.encode("utf-8"))
    print("patched", path, "crlf" if crlf else "lf")


CHAIN_OLD = '''wait_commit("identity", need=12.5)
step("identity", ["-I", RD + "/db_identity_run.py", "--steps", "aged,frozen,decide,names,compare"])
wait_commit("identity_mutant_run", need=12.5)
if not os.path.isfile(f"{DONE}/identity_mutant_run.done"):
    say("step identity_mutant_run (expected RED; its rc is read by the next step)")
    subprocess.run([PY, "-I", RD + "/db_identity_run.py", "--mutant", "swap-pair", "--steps", "stage,aged,compare"])
    open(f"{DONE}/identity_mutant_run.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\\n")
step("identity_mutant_red", [K2 + "/db_chain_checks.py", "mutant-red"])
wait_commit("pytest_read", need=12.5)
step("pytest_read", [K2 + "/db_chain_checks.py", "pytest-noskip"])
'''

CHAIN_NEW = '''# MM 2026-12-02: the identity run's aged step started at 13.8 GiB free; other sessions' jobs started 11 s later and free commit fell to
# 0.02 GiB, so the run's own guard killed it. A step stopped by MEMORY (the run's guard kill or start refusal; for pytest, engine tests
# skipped on the memory guard only) is "not yet run": cool down MEM_COOL_S, pass the gate again, rerun, up to MEM_TRIES. Any other failure
# still stops the chain, and every pass bar is unchanged. The previous attempt's IDENTITY_RUN.json is renamed, never read as this one's.
MEM_TRIES, MEM_COOL_S = 6, 600
MEMSKIP = "free commit below 12 GB (the brief guard)"


def stopped_by_memory_run(run_json):
    try:
        st = json.load(open(run_json))["steps"]
    except (OSError, ValueError, KeyError):
        return False
    return bool(st) and bool(st[-1].get("killed") or st[-1].get("refused"))


def stopped_by_memory_pytest(_):
    try:
        out = open(RD + "/pytest_chain.txt", encoding="utf-8", errors="replace").read()
    except OSError:
        return False
    skips = [ln for ln in out.splitlines() if ln.startswith("SKIPPED")]
    summ = ([ln for ln in out.splitlines() if re.search(r"\\d+ (passed|failed)", ln)] or [""])[-1]
    return bool(skips) and all(MEMSKIP in s for s in skips) and not re.search(r"failed|error", summ)


def mem_step(name, args, check, run_json=None, expect_rc1=False):
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done, skipped")
        return
    for attempt in range(1, MEM_TRIES + 1):
        wait_commit(name, need=12.5)
        if run_json and os.path.isfile(run_json):
            os.replace(run_json, run_json[:-5] + time.strftime("_before_%Y%m%dT%H%M%SZ.json", time.gmtime()))
        say(f"step {name} attempt {attempt}: {' '.join(args)}")
        rc = subprocess.run([PY, "-u"] + args).returncode
        if rc != 0 and check(run_json):
            say(f"step {name} attempt {attempt}: stopped by memory (rc {rc}); retry in {MEM_COOL_S} s")
            time.sleep(MEM_COOL_S)
            continue
        if rc != 0 and not (expect_rc1 and rc == 1):
            say(f"ZZ DB CHAIN FAIL ZZ {name} rc={rc}")
            sys.exit(1)
        open(f"{DONE}/{name}.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\\n")
        return
    say(f"ZZ DB CHAIN FAIL ZZ {name} stopped by memory {MEM_TRIES} times")
    sys.exit(1)


mem_step("identity", ["-I", RD + "/db_identity_run.py", "--steps", "aged,frozen,decide,names,compare"], stopped_by_memory_run,
         run_json=RD + "/identity/IDENTITY_RUN.json")
# the mutant is expected RED (rc 1 at its compare); the next step reads which step went red
mem_step("identity_mutant_run", ["-I", RD + "/db_identity_run.py", "--mutant", "swap-pair", "--steps", "stage,aged,compare"], stopped_by_memory_run,
         run_json=RD + "/identity_mutant/IDENTITY_RUN.json", expect_rc1=True)
step("identity_mutant_red", [K2 + "/db_chain_checks.py", "mutant-red"])
mem_step("pytest_read", [K2 + "/db_chain_checks.py", "pytest-noskip"], stopped_by_memory_pytest)
'''

SEQ_OLD_AGED = 'rc, _, w, *_ = run("aged_read", [PY, "-I", HERE + "/db_read.py", "aged", "--stage", STG, "--out", HERE + "/RESULT_AGED.json"], lf)\n'
SEQ_NEW_AGED = 'rc, _, w, *_ = run_mem("aged_read", [PY, "-I", HERE + "/db_read.py", "aged", "--stage", STG, "--out", HERE + "/RESULT_AGED.json"], lf)\n'
SEQ_OLD_FZ = 'rc, _, w, *_ = run("frozen_read", [PY, "-I", HERE + "/db_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"], lf)\n'
SEQ_NEW_FZ = 'rc, _, w, *_ = run_mem("frozen_read", [PY, "-I", HERE + "/db_read.py", "frozen", "--t1-root", STG, "--out-dir", FZ, "--run"], lf)\n'
SEQ_OLD_HDR = '# ---- 4. the reads\n'
SEQ_NEW_HDR = '''# ---- 4. the reads
# MM 2026-12-02: the identity control's aged read was killed at 0.02 GiB free when other sessions' jobs started 11 s after it. The two
# heavy reads now run guarded; a read stopped by memory (guard kill below --kill-gib, or MemoryError / "Unable to allocate" in its own log
# since this attempt) is "not yet run": wait MEM_COOL_S, pass the gate again, rerun, up to MEM_TRIES. Any other rc is returned as before.
MEM_TRIES, MEM_COOL_S = 6, 600


def host_oom(out):
    if "CUDA out of memory" in out:
        return False
    return any(ln.strip() == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln
               for ln in out.splitlines())


def run_mem(step, cmd, logf):
    for attempt in range(1, MEM_TRIES + 1):
        n0 = len(tail(logf, 10**9))
        r = run(step, cmd, logf, guard=True)
        rc, killed = r[0], r[1]
        oom = rc != 0 and host_oom(tail(logf, 10**9)[n0:][-8000:])
        if not (killed or oom):
            return r
        rec["steps"].append({"step": step, "attempt": attempt, "rc": rc, "killed": killed, "host_oom": oom, "wall_s": r[2], "min_free_gib": r[3],
                             "start_free_gib": r[4], "retry_in_s": MEM_COOL_S}); dump()
        log(f"{step} attempt {attempt}: stopped by memory (killed {killed}, host OOM {oom}); retry in {MEM_COOL_S} s")
        time.sleep(MEM_COOL_S)
    finish(f"STOP_MEMORY_{MEM_TRIES}X {step}")


'''

if __name__ == "__main__":
    patch(D + "/kit2/db_bank_chain.py", RL + "/db_bank_chain_pre_memretry.py",
          [("import os, subprocess, sys, time\n", "import json, os, re, subprocess, sys, time\n"), (CHAIN_OLD, CHAIN_NEW)])
    patch(D + "/read/db_read_seq.py", RL + "/db_read_seq_pre_memretry.py",
          [(SEQ_OLD_HDR, SEQ_NEW_HDR), (SEQ_OLD_AGED, SEQ_NEW_AGED), (SEQ_OLD_FZ, SEQ_NEW_FZ)])
