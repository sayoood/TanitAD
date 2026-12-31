"""relaunch_after_s0.py -- one-shot waiter (MM 2026-11-28 ~23:55Z). Bank s0 started 4 shards at once and took the box's free commit to 0.7 GiB,
so the MM killed shards 2 and 3 (own processes). The running bank_gen (old code) will report them failed once shards 0 and 1 end, and the chain
loop will exit 1 at bank_s0. This waiter then relaunches the chain once (run_chain.cmd via launch_chain_wmi.py); the patched bank_gen runs
shards 2 and 3 at most 2 at a time. It relaunches ONLY if: the loop ended with exit 1 at bank_s0, shards 0 and 1 are complete, and the bank
log names shards 2 and 3 as the failures. Anything else: it writes RELAUNCH_NOT_DONE.txt with the reason and stops."""
import os, subprocess, sys, time

R = "C:/Users/Admin/lever3"
RC = R + "/done_l3_loop.rc"
LOOP = R + "/done_l3/LOOP.rc"
LOG = R + "/done_l3/chain.log"
B = R + "/bank/s0"
OUT = R + "/done_l3/relaunch_after_s0.log"


def say(m):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(time.strftime("%FT%TZ", time.gmtime()) + " " + m + "\n")


def stop(why):
    say("NOT RELAUNCHED: " + why)
    open(R + "/done_l3/RELAUNCH_NOT_DONE.txt", "w").write(why + "\n")
    sys.exit(1)


say("waiting for " + RC)
t_end = time.time() + 20 * 3600
while not os.path.isfile(RC):
    if time.time() > t_end:
        stop("loop rc file did not appear within 20 h")
    time.sleep(60)
time.sleep(5)
loop = open(LOOP, encoding="utf-8", errors="replace").read() if os.path.isfile(LOOP) else ""
log = open(LOG, encoding="utf-8", errors="replace").read()
tail = log[-4000:]
done = [os.path.isfile(f"{B}/shard_{k:03d}of004.npz") and os.path.isfile(f"{B}/shard_{k:03d}of004.provenance.json") for k in range(4)]
say(f"loop.rc={loop.strip()[:200]!r} shards_done={done}")
if not loop.startswith("1 ") or "ZZ L3 CHAIN FAIL ZZ bank_s0 rc=1" not in loop:
    stop("the loop did not end at bank_s0 rc=1: " + loop.strip()[:200])
if not (done[0] and done[1]):
    stop(f"shards 0 and 1 are not both complete: {done}")
if "shard 2 rc=" not in tail or "shard 3 rc=" not in tail or "shard 0 rc=" in tail or "shard 1 rc=" in tail:
    stop("the bank log does not name exactly shards 2 and 3 as failed")
p = subprocess.run(["C:/Users/Admin/venvs/tanitad/Scripts/python.exe", "-I", "F:/TanitAD-scratch/rollhist/lever3/kit/launch_chain_wmi.py"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
say("relaunch: " + (p.stdout + p.stderr).strip())
sys.exit(p.returncode)
