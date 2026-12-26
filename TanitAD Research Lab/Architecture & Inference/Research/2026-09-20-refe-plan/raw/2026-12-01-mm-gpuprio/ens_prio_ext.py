"""ENS1 hold EXTENSION (MM 2026-12-01 ~08:35Z). Adopts the hold of ens_prio.py and keeps it past its 90-min cap.

Why: ens_prio.py took the dev-box GPU lock for ENS1 at 08:13:32Z (VAGT s1 done) and stopped both training chains. ENS1's
shard-7 seam cannot reach the lock yet: its memgate needs available physical RAM >= 4,500 MB on 5 consecutive 1-min
samples, and the box sits at ~2 GB because two other sessions' CPU jobs started after VAGT freed its memory (ADD169's
encode, ~2.8 h from 07:37Z; the deepbank generator, ~7.5 h). ens_prio.py would yield at 09:43:32Z and relaunch VDAC-TRK
and VAGT, and the first training arm to pass its commit gate would take the GPU and ~10 GB for 5-10 h: ENS1 would lose
the PI's priority ("ENS1 can get the gpu ahead of the training arms") to a memory wait it cannot win.

What it does:
1. checks the lock names the old broker (job refe-mm-ens1-priority-hold, pid 56256) and that ENS1 has not reached the
   lock yet (no 'waiting for the GPU lock' in the shard-7 seam log), else exits 3 and changes nothing;
2. stops the old broker's tree by PID, parents first (cmd, cgate x2, venv launcher, broker), after checking each command
   line names ens_prio / run_ens_prio; the lock stays held (taskkill skips its handlers);
3. adopts the hold: atomically replaces the lock content (os.replace; the file never disappears, so no O_EXCL taker can
   slip in) with this process's identity;
4. hands the lock to ENS1 exactly as ens_prio.py step 4 does (release 0.8 s before its next 60-s attempt, verify the lock
   names refe-ens-ens_ens1, up to 5 attempts), until DEADLINE_UTC or ENS chain.FAILED, then yields;
5. relaunches VDAC-TRK, then VAGT 30 s later (both were stopped by ens_prio.py), and writes PRIO_EXT.DONE / YIELDED.
Any exception releases a hold that is ours (old or new content) and relaunches both chains (PRIO_EXT.FAILED).

  python ens_prio_ext.py [--dry]
"""
import argparse
import calendar
import json
import os
import socket
import subprocess
import sys
import time
import traceback

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import ens_prio as E  # noqa: E402

E.LOG = os.path.join(OUT, "ens_prio_ext.log")
OLD_JOB = "refe-mm-ens1-priority-hold"
OLD_PID = 56256
OLD_TREE = [58404, 44588, 81104, 56364, 56256]   # parents first: cmd.exe, cgate (launcher, real), ens_prio (launcher, real)
DEADLINE_UTC = "2026-12-01T13:00:00Z"
DEADLINE = calendar.timegm(time.strptime(DEADLINE_UTC, "%Y-%m-%dT%H:%M:%SZ"))
NEW_ME = json.dumps({"job": OLD_JOB, "pid": os.getpid(), "host": socket.gethostname(), "ext": 1, "adopted_from": OLD_PID,
                     "acquired": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def lock_obj():
    c = E.read(E.LOCK)
    if c is None:
        return None, None
    try:
        return c, json.loads(c)
    except ValueError:
        return c, {}


def relaunch_both(st):
    for name, cmd, pause in (("vdac", E.VDAC_CMD, 0), ("vagt", E.VAGT_CMD, 30)):
        try:
            time.sleep(pause)
            E.wmi_launch(cmd, False)
            st["relaunched"].append(name)
        except Exception as e:  # keep going: the other chain must still come back
            E.log("relaunch %s FAILED: %r" % (name, e))
            st["steps"].append("relaunch %s failed" % name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    dry = ap.parse_args().dry
    st = {"tool": "ens_prio_ext/1", "dry": dry, "me": NEW_ME, "deadline": DEADLINE_UTC, "relaunched": [], "steps": []}
    old_content = None
    killed = adopted = held = False
    try:
        old_content, o = lock_obj()
        E.log("start (dry=%s) pid %d; lock %s" % (dry, os.getpid(), (old_content or "")[:160]))
        if not o or o.get("job") != OLD_JOB or o.get("pid") != OLD_PID:
            E.log("lock is not the old broker's hold: nothing done")
            return 3
        sl = E.seam_log()
        if sl and "waiting for the GPU lock" in (E.read(sl) or ""):
            E.log("ENS1 already waits on the lock (%s): the old broker hands off; nothing done" % sl)
            return 3
        P = E.procs()
        for q in OLD_TREE:
            c = (P.get(q) or {}).get("CommandLine") or ""
            if "ens_prio" not in c:
                E.log("PID %d is not part of the old broker (%r): nothing done" % (q, c[:120]))
                return 3
        if dry:
            E.log("DRY: would stop %s, adopt the lock, hand it to ENS1 until %s, then relaunch VDAC + VAGT" % (OLD_TREE, DEADLINE_UTC))
            return 0
        for q in OLD_TREE:
            r = subprocess.run(["taskkill", "/F", "/PID", str(q)], capture_output=True, text=True, encoding="utf-8",
                               errors="replace", stdin=subprocess.DEVNULL)
            E.log("taskkill %d: rc %d %s" % (q, r.returncode, (r.stdout + r.stderr).strip()[:120]))
        killed = True
        time.sleep(3)
        alive = [q for q in OLD_TREE if q in E.procs()]
        if alive:
            raise RuntimeError("old broker processes still alive: %s" % alive)
        if E.read(E.LOCK) != old_content:
            raise RuntimeError("lock changed while stopping the old broker: %r" % (E.read(E.LOCK) or "")[:160])
        tmp = E.LOCK + ".ext_tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(NEW_ME)
        os.replace(tmp, E.LOCK)
        if E.read(E.LOCK) != NEW_ME:
            raise RuntimeError("adoption did not stick: %r" % (E.read(E.LOCK) or "")[:160])
        E.ME = NEW_ME
        adopted = held = True
        E.log("ADOPTED the hold (old broker tree stopped); handing to ENS1 until %s" % DEADLINE_UTC)
        # ---- hand the lock to ENS1 (ens_prio.py step 4, deadline instead of 90 min)
        done = False
        for attempt in range(1, 6):
            n = 0
            while True:
                sl = E.seam_log()
                if E.ens_failed():
                    why = "ENS chain.FAILED present"
                    break
                if time.time() > DEADLINE:
                    why = "ENS1 did not reach the lock by %s" % DEADLINE_UTC
                    break
                if sl and "waiting for the GPU lock" in (E.read(sl) or ""):
                    why = None
                    break
                n += 1
                if n % 360 == 1:
                    E.log("holding for ENS1; ENS last line: %s" % E.last_line(E.ENS_W + "/CHAIN.log")[:160])
                time.sleep(5)
            if why:
                E.drop_hold()
                held = False
                E.log("YIELD: " + why + "; hold released")
                st["steps"].append("yield: " + why)
                break
            t = E.wait_wait_line(sl, 130)
            if t is None:
                E.log("no new waiting line in %s within 130 s; retrying" % sl)
                continue
            time.sleep(max(0.0, t + 60.0 - E.LEAD_S - time.time()))
            if not E.drop_hold():
                raise RuntimeError("our hold vanished before the handoff (lock job %s)" % E.lock_job())
            held = False
            E.log("released 0.8 s before ENS1's predicted attempt (its waiting line at %.2f)" % t)
            t_end = time.time() + 70
            j = None
            while time.time() < t_end:
                j = E.lock_job()
                if j and not j.startswith("?"):
                    break
                time.sleep(0.02)
            if j == E.ENS_JOB:
                E.log("HANDOFF OK: the lock now names %s (%s)" % (E.ENS_JOB, (E.read(E.LOCK) or "")[:160]))
                done = True
                break
            if j is None:
                E.log("handoff attempt %d: ENS did not take the lock within 70 s; taking it back" % attempt)
                if E.take_hold():
                    held = True
                    continue
                j = E.lock_job()
            E.log("handoff attempt %d: the lock went to %s, not ENS1" % (attempt, j))
            st["steps"].append("lost to %s" % j)
            break
        st["handoff_ok"] = done
        relaunch_both(st)
        time.sleep(120)
        st["vdac_last"] = E.last_line(E.VDAC_LOG)[:200]
        st["vagt_last"] = E.last_line(E.VAGT_RUN + "/CHAIN.log")[:200]
        E.log("after relaunch: VDAC %s | VAGT %s" % (st["vdac_last"], st["vagt_last"]))
        st["lock_job_end"] = E.lock_job()
        name = "PRIO_EXT.DONE" if done else "PRIO_EXT.YIELDED"
        E.marker(name, st)
        E.log(name)
        return 0
    except Exception:
        tb = traceback.format_exc()
        E.log("EXCEPTION:\n" + tb)
        st["exception"] = tb
        if killed:
            c = E.read(E.LOCK)
            if c is not None and c in (old_content, NEW_ME):
                os.remove(E.LOCK)
                E.log("released our hold after the exception")
            relaunch_both(st)
        E.marker("PRIO_EXT.FAILED", st)
        E.log("PRIO_EXT.FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
