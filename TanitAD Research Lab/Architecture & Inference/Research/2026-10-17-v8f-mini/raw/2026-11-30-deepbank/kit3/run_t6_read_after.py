"""run_t6_read_after.py -- DEEPBANK, the last unattended stage (card sections 4 and 5): waits for
  (1) the T6 train chain to end DONE (C:/Users/Admin/deepbank/t6_chain.rc, and t6_chain.out's last line `ZZ T6 CHAIN DONE ZZ`, and ARM_DONE for T6_s0 and T6_s1), and
  (2) the bank chain to end DONE (db_chain.rc, `ZZ DB CHAIN DONE ZZ`, and done_db/identity.done, identity_mutant_red.done, pytest_read.done: the read port's
      identity control, its swap-pair mutant RED and the whole read test file with no skip),
then runs read/db_read_seq.py (its own memory gates; 4 rollouts, aged first; the reads; the names). The identity control and the read never run at the same time.
Stops at the first failure: writes C:/Users/Admin/deepbank/read_after.out lines and read_after.rc via its .cmd."""
import os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
RD = "F:/TanitAD-scratch/rollhist/deepbank/read"


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def last_line(p):
    try:
        lines = [ln for ln in open(p, encoding="utf-8", errors="replace").read().splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


def wait_for(rc_file, out_file, done_text, what):
    say(f"waiting for {what} ({rc_file})")
    while not os.path.isfile(rc_file):
        time.sleep(60)
    rc, last = open(rc_file).read().strip(), last_line(out_file)
    if done_text not in last:
        say(f"ZZ READ-AFTER FAIL ZZ {what} ended without `{done_text}`: {rc!r} / last line {last!r}")
        sys.exit(1)
    say(f"{what}: DONE ({rc})")


wait_for(R + "/t6_chain.rc", R + "/t6_chain.out", "ZZ T6 CHAIN DONE ZZ", "the T6 train chain")
for arm in ("T6_s0", "T6_s1"):
    if not os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE"):
        say(f"ZZ READ-AFTER FAIL ZZ no ARM_DONE for {arm}")
        sys.exit(1)
wait_for(R + "/db_chain.rc", R + "/db_chain.out", "ZZ DB CHAIN DONE ZZ", "the bank chain (identity control)")
for d in ("identity", "identity_mutant_red", "pytest_read"):
    if not os.path.isfile(f"{R}/done_db/{d}.done"):
        say(f"ZZ READ-AFTER FAIL ZZ done_db/{d}.done missing")
        sys.exit(1)
say("identity control, mutant RED and read tests: done; starting the read sequence")
env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "-1"
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONDONTWRITEBYTECODE"] = "1"
with open(R + "/read_seq.out", "a", encoding="utf-8") as fh:
    rc = subprocess.run([PY, "-I", "-u", RD + "/db_read_seq.py"], cwd=RD, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT).returncode
say(f"read sequence rc {rc}: {last_line(R + '/read_seq.out')}")
if rc != 0:
    say("ZZ READ-AFTER FAIL ZZ read sequence")
    sys.exit(1)
say("ZZ READ-AFTER DONE ZZ")
