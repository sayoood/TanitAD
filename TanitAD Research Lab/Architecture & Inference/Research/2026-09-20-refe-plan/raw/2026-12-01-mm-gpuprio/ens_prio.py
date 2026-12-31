"""ENS1 GPU priority broker (MM 2026-12-01; PI ruling the same day: "ENS1 can get the gpu ahead of the training arms").

The dev-box GPU lock (C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock, stage2_sft.take_lock protocol) is first come, first
served, and every waiter polls every 60 s. ENS1's last seam shard (shard 7 of 8) can only reach the lock about 6-8 min after
VAGT s1 releases it (its memgate needs 5 good 1-min samples, then CTRL-SHA). VDAC-TRK s1 (already polling) and VAGT shuf
(right after its zero-grad gate) would win. This broker makes ENS1 win without editing any running chain:

1. now:  stop the VDAC-TRK chain, which is idle in its take_lock loop (no python child; parents first, by PID).
2. VAGT s1 releases the lock -> take it within 0.5 s under the job name "refe-mm-ens1-priority-hold" (MARK respected).
3. VAGT zero-grad s1 done -> stop the VAGT chain, idle before its shuf arm (no python child); its stale chain.running is
   moved aside (taskkill skips its EXIT trap).
4. ENS1's shard-7 seam prints "waiting for the GPU lock" -> release ours 0.8 s before its next 60-s attempt, so its attempt
   is the first one to see the lock free; verify the lock now names refe-ens-ens_ens1.
5. relaunch both chains detached (WMI, CreateFlags 0x08000200), VDAC-TRK first; they re-queue on the lock behind ENS1.
   The relaunched VAGT chain re-sources vagt_env.sh (training memgate 14,000 MB) and skips the VDAC wait
   (inputs/SKIP_VDAC_WAIT, written by the MM), so the two arms take the GPU first come, first served after ENS1.

Guards: never touches a process with a python child; never removes a lock whose content is not ours; if ENS1 has not reached
the lock 90 min after we took it (or its chain failed), the hold is released and the chains are relaunched (PRIO.YIELDED).
Any exception releases our hold and relaunches whatever was stopped (PRIO.FAILED). Markers and log in this file's directory.

  python ens_prio.py [--dry]      (--dry: report what each step sees and would do; changes nothing)
"""
import argparse
import base64
import glob
import json
import os
import socket
import subprocess
import sys
import time
import traceback

LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
OUT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(OUT, "ens_prio.log")
VDAC_LOG = "F:/vdactrk_run/CHAIN.log"
VDAC_CMD = r"E:\Projects\TanitAD-artifacts\vdactrk\chain\run_chain.cmd"
VAGT_RUN = "F:/vagt_run"
VAGT_CMD = r"E:\Projects\TanitAD-artifacts\vagt\chain\run_vagt_chain_cpumint.cmd"
ENS_W = "E:/Projects/TanitAD-artifacts/ensscore/work"
ENS_SEAM_GLOB = ENS_W + "/logs/seam_ens_ens1_s7_a*.log"
ENS_JOB = "refe-ens-ens_ens1"
VDAC_PAT = "run_vdt" + "_chain"
VDAC_CMD_PAT = "vdactrk" + "\\chain\\run_chain.cmd"
VAGT_PAT = "run_vagt" + "_chain"
HOLD_MAX_S = 90 * 60
LEAD_S = 0.8
ME = json.dumps({"job": "refe-mm-ens1-priority-hold", "pid": os.getpid(), "host": socket.gethostname(),
                 "acquired": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def marker(name, payload):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def last_line(path):
    t = read(path) or ""
    ls = [x for x in t.splitlines() if x.strip()]
    return ls[-1] if ls else ""


def lock_job():
    c = read(LOCK)
    if c is None:
        return None
    try:
        return json.loads(c).get("job", "?")
    except ValueError:
        return "?unparsed:" + c[:60]


def ps(cmd, timeout=180):
    enc = base64.b64encode(cmd.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", enc], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=timeout)
    return r.stdout


def procs():
    out = ps("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress")
    return {p["ProcessId"]: p for p in json.loads(out)}


def subtree(P, root):
    order, todo = [], [root]
    while todo:
        x = todo.pop(0)
        order.append(x)
        todo += sorted(q for q, p in P.items() if p["ParentProcessId"] == x and q != x)
    return order


def chain_root(P, pat):
    """The chain's top process: a cmd.exe / bash.exe whose command line names the chain and whose parent does not."""
    hit = {q for q, p in P.items() if p["Name"] in ("cmd.exe", "bash.exe") and pat in (p["CommandLine"] or "")}
    roots = [q for q in hit if P[q]["ParentProcessId"] not in hit]
    return roots


def has_python(P, tree):
    return [q for q in tree if P.get(q, {}).get("Name", "").lower().startswith("python")]


def kill_tree(P, root, dry):
    tree = subtree(P, root)
    desc = ["%d %s %s" % (q, P[q]["Name"], (P[q]["CommandLine"] or "")[:90]) for q in tree]
    if dry:
        log("DRY would stop (parents first): " + " | ".join(desc))
        return tree
    for q in tree:
        r = subprocess.run(["taskkill", "/F", "/PID", str(q)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", stdin=subprocess.DEVNULL)
        log("taskkill %d (%s): rc %d %s" % (q, P[q]["Name"], r.returncode, (r.stdout + r.stderr).strip()[:120]))
    time.sleep(3)
    alive = [q for q in tree if q in procs()]
    if alive:
        raise RuntimeError("processes still alive after taskkill: %s" % alive)
    log("stopped tree %s" % tree)
    return tree


def wmi_launch(cmdfile, dry):
    if dry:
        log("DRY would launch detached: cmd.exe /c " + cmdfile)
        return
    out = ps("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}\n"
             "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c %s'; "
             "ProcessStartupInformation=$su}\n'ReturnValue=' + $r.ReturnValue + ' ProcessId=' + $r.ProcessId\n" % cmdfile)
    log("launched %s: %s" % (cmdfile, out.strip()))
    if "ReturnValue=0" not in out:
        raise RuntimeError("WMI launch failed for " + cmdfile)


def take_hold():
    if os.path.exists(MARK):
        return False
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, ME.encode())
    os.close(fd)
    return True


def drop_hold():
    if read(LOCK) == ME:
        os.remove(LOCK)
        return True
    return False


def fsize(path):
    try:
        with open(path, "rb") as f:
            return f.seek(0, 2)
    except OSError:
        return -1


def seam_log():
    c = sorted(glob.glob(ENS_SEAM_GLOB), key=os.path.getmtime)
    return c[-1] if c else None


def wait_wait_line(path, timeout):
    """Wall time at which ENS appends its next 'waiting for the GPU lock' line (its failed attempt is ms before it)."""
    s0 = fsize(path)
    t_end = time.time() + timeout
    while time.time() < t_end:
        s = fsize(path)
        if s > s0:
            t = time.time()
            with open(path, "rb") as f:
                f.seek(s0)
                new = f.read().decode("utf-8", "replace")
            s0 = s
            if "waiting for the GPU lock" in new:
                return t
        time.sleep(0.05)
    return None


def ens_failed():
    return os.path.exists(ENS_W + "/markers/chain.FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    dry = a.dry
    st = {"tool": "ens_prio/1", "dry": dry, "me": ME, "stopped": {}, "relaunched": [], "steps": []}
    held = False
    stopped_vdac = stopped_vagt = False
    try:
        log("start (dry=%s) pid %d; lock job %s; mark %s" % (dry, os.getpid(), lock_job(), os.path.exists(MARK)))
        P = procs()
        # ---- 1. VDAC-TRK: idle in take_lock -> stop it
        r = chain_root(P, VDAC_PAT) + chain_root(P, VDAC_CMD_PAT)
        r = sorted(set(q for q in r if P[q]["Name"] == "cmd.exe")) or sorted(set(r))
        ll = last_line(VDAC_LOG)
        log("VDAC roots %s; last log line: %s" % (r, ll[:160]))
        if len(r) == 1:
            tree = subtree(P, r[0])
            py = has_python(P, tree)
            if py or "waiting for the GPU lock" not in ll:
                raise RuntimeError("VDAC chain is not idle in take_lock (python %s; last line %s)" % (py, ll[:120]))
            st["stopped"]["vdac"] = kill_tree(P, r[0], dry)
            stopped_vdac = not dry
        elif len(r) > 1:
            raise RuntimeError("more than one VDAC chain root: %s" % r)
        else:
            log("no VDAC chain running: nothing to stop, nothing to relaunch")
        if dry:
            log("DRY: VAGT roots %s; markers %s" % (chain_root(P, VAGT_PAT), sorted(os.listdir(VAGT_RUN + "/markers"))))
            log("DRY: ENS seam log %s; ENS chain.FAILED %s" % (seam_log(), ens_failed()))
            log("DRY: SKIP_VDAC_WAIT present %s; chain.running %r" % (os.path.exists(VAGT_RUN + "/inputs/SKIP_VDAC_WAIT"),
                                                                       read(VAGT_RUN + "/chain.running")))
            return 0
        # ---- 2. take the lock the moment it is free (or find ENS already holding it)
        n = 0
        while True:
            j = lock_job()
            if j == ENS_JOB:
                log("ENS1 already holds the lock")
                break
            if j is None and take_hold():
                held = True
                t_hold = time.time()
                log("HOLD taken for ENS1 (previous holder released)")
                break
            n += 1
            if n % 1200 == 1:
                log("waiting for the lock to free (holder %s)" % j)
            time.sleep(0.5)
        # ---- 3. VAGT: after its zero-grad s1 (or its own failure) stop the idle chain
        M = VAGT_RUN + "/markers"
        while True:
            if os.path.exists(M + "/CHAIN.FAILED"):
                log("VAGT CHAIN.FAILED present: not stopped, not relaunched: " + (read(M + "/CHAIN.FAILED") or "").strip()[:200])
                break
            if os.path.exists(M + "/ZG_s1.DONE"):
                time.sleep(10)
                P = procs()
                r = chain_root(P, VAGT_PAT)
                r = sorted(set(q for q in r if P[q]["Name"] == "cmd.exe")) or sorted(set(r))
                if len(r) == 1:
                    tree = subtree(P, r[0])
                    py = has_python(P, tree)
                    if py:
                        log("VAGT tree still has python %s; waiting" % py)
                        time.sleep(20)
                        continue
                    run_pid = (read(VAGT_RUN + "/chain.running") or "").strip()
                    st["stopped"]["vagt"] = kill_tree(P, r[0], False)
                    stopped_vagt = True
                    cr = VAGT_RUN + "/chain.running"
                    if os.path.exists(cr):
                        dst = cr + ".stopped_%s" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                        os.rename(cr, dst)
                        log("moved the stale %s (content %s) to %s" % (cr, run_pid, dst))
                else:
                    log("VAGT roots %s: nothing stopped" % r)
                break
            if held and time.time() - t_hold > HOLD_MAX_S:
                break
            time.sleep(5)
        # ---- 4. hand the lock to ENS1's shard-7 seam
        if held:
            done = False
            for attempt in range(1, 6):
                while True:
                    sl = seam_log()
                    if ens_failed():
                        raise_y = "ENS chain.FAILED present"
                        break
                    if time.time() - t_hold > HOLD_MAX_S:
                        raise_y = "ENS1 did not reach the lock within %d min" % (HOLD_MAX_S // 60)
                        break
                    if sl and "waiting for the GPU lock" in (read(sl) or ""):
                        raise_y = None
                        break
                    time.sleep(5)
                if raise_y:
                    drop_hold()
                    held = False
                    log("YIELD: " + raise_y + "; hold released")
                    st["steps"].append("yield: " + raise_y)
                    break
                t = wait_wait_line(sl, 130)
                if t is None:
                    log("no new waiting line in %s within 130 s; retrying" % sl)
                    continue
                rel = t + 60.0 - LEAD_S
                time.sleep(max(0.0, rel - time.time()))
                if not drop_hold():
                    raise RuntimeError("our hold vanished before the handoff (lock job %s)" % lock_job())
                held = False
                log("released 0.8 s before ENS1's predicted attempt (its waiting line at %.2f)" % t)
                t_end = time.time() + 70
                j = None
                while time.time() < t_end:
                    j = lock_job()
                    if j and not j.startswith("?"):
                        break
                    time.sleep(0.02)
                if j == ENS_JOB:
                    log("HANDOFF OK: the lock now names %s (%s)" % (ENS_JOB, (read(LOCK) or "")[:160]))
                    done = True
                    break
                if j is None:
                    log("handoff attempt %d: ENS did not take the lock within 70 s; taking it back" % attempt)
                    if take_hold():
                        held = True
                        continue
                    j = lock_job()
                log("handoff attempt %d: the lock went to %s, not ENS1" % (attempt, j))
                st["steps"].append("lost to %s" % j)
                break
            st["handoff_ok"] = done
        else:
            st["handoff_ok"] = lock_job() == ENS_JOB
        # ---- 5. relaunch, VDAC-TRK first
        if stopped_vdac:
            wmi_launch(VDAC_CMD, False)
            st["relaunched"].append("vdac")
        if stopped_vagt:
            time.sleep(30)
            wmi_launch(VAGT_CMD, False)
            st["relaunched"].append("vagt")
        time.sleep(120)
        st["vdac_last"] = last_line(VDAC_LOG)[:200]
        st["vagt_last"] = last_line(VAGT_RUN + "/CHAIN.log")[:200]
        log("after relaunch: VDAC %s | VAGT %s" % (st["vdac_last"], st["vagt_last"]))
        st["lock_job_end"] = lock_job()
        name = "PRIO.DONE" if st.get("handoff_ok") else "PRIO.YIELDED"
        marker(name, st)
        log(name)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log("EXCEPTION:\n" + tb)
        st["exception"] = tb
        if held:
            st["hold_dropped"] = drop_hold()
        for flag, cmd, key in ((stopped_vdac, VDAC_CMD, "vdac"), (stopped_vagt, VAGT_CMD, "vagt")):
            if flag and key not in st["relaunched"]:
                try:
                    wmi_launch(cmd, False)
                    st["relaunched"].append(key)
                except Exception as e:
                    st["relaunch_error_" + key] = repr(e)
        if not dry:
            marker("PRIO.FAILED", st)
        return 1


if __name__ == "__main__":
    sys.exit(main())
