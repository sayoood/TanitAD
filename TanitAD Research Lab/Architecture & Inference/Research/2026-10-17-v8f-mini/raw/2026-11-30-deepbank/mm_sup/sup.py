"""sup.py [--dry] -- runs the W 4.0 read driver and then the per-window head driver, with every log of the two drivers on C:. F: (USB) dropped out at 14:53:32Z and 15:40:48Z on 2026-12-13 and
each time broke the open log handles, the second time the read driver's own. Both drivers skip finished steps, so a relaunch goes on where the last one stopped.
A driver that ends without an answer is relaunched when (a) its inputs were missing or its end marker is older than its start (it died), or (b) it made progress since the last launch.
Three launches in a row without progress end the run (STOP_NO_PROGRESS). State: sup.log, sup.rc (on C:)."""
import glob, os, subprocess, sys, time
H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; S = "C:/Users/Admin/deepbank/sup"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
E_IN = ["E:/Projects/TanitAD-artifacts/sfresh_inputs/inputs/native_tracks.pt", "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache"]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")


def say(s):
    with open(S + "/sup.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + s + "\n")


def wait_drives(need, poll=15, sleep=time.sleep):
    t = 0
    while not all(os.path.exists(p) for p in need):
        if t % 40 == 0:
            say("waiting for " + ", ".join(p for p in need if not os.path.exists(p)))
        t += 1
        sleep(poll)
    if t:
        sleep(30)                                                 # a drive that has just come back: let it settle


def progress(globs):
    """names, sizes and times of the output files that count as progress"""
    out = []
    for g in globs:
        for p in glob.glob(g):
            try:
                out.append((p, os.path.getsize(p)))
            except OSError:
                pass
    return sorted(out)


def supervise(name, cmd, need, globs, ended, max_stuck=3, run=None, sleep=time.sleep):
    """ended(rc, started) -> a final status string or None (relaunch)"""
    stuck, n = 0, 0
    while True:
        wait_drives(need, sleep=sleep)
        before, t0 = progress(globs), time.time()
        n += 1
        say(f"{name}: launch {n}")
        with open(f"{S}/{name}.out", "a", encoding="utf-8") as fh:
            rc = (run or (lambda: subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, cwd=S).returncode))()
        wait_drives(need, sleep=sleep)
        st = ended(rc, t0)
        say(f"{name}: launch {n} ended rc {rc}, status {st}")
        if st:
            return st
        stuck = 0 if progress(globs) != before else stuck + 1
        if stuck >= max_stuck:
            return "STOP_NO_PROGRESS"
        sleep(60)


def read_ended(rc, t0):
    if rc == 0:
        return "READS_DONE"
    try:
        p = H + "/bs4r/BS4.done"
        st = open(p, encoding="utf-8").read().split(None, 1)[1].strip() if os.path.getmtime(p) >= t0 - 5 else ""
    except (OSError, IndexError):
        st = ""
    return st if st and not st.startswith(("STOP_REPLAY", "STOP_STEP", "STOP_ARGV_DIFF")) else None       # those three can come from a lost drive; the progress rule bounds the relaunches


def head_ended(rc, t0):
    return "DVKEY_DONE" if rc == 0 else None


def main():
    b = H + "/bs4r"
    # memory gates 14.5 / 6.0 GiB since 2026-12-14 (8.5 / 3.5 before): own peak 8.4 + 6 free, agreed with the REFe session
    st = supervise("read", [PY, "-I", "-u", b + "/run_bs4_read.py", "--start-gib", "14.5", "--kill-gib", "6.0"], E_IN + [b + "/run_bs4_read.py"],
                   [b + "/replay/REC_*.npz", b + "/diag/DVHAT_*.json", b + "/HEADFIT_BS4_*.json", b + "/BS_BLOCK_CHECK.json", b + "/BESIDE_FAMILIES.json", b + "/RESULT_BS4.json", b + "/out/t1/*/T1_DONE"], read_ended)
    ok = st == "READS_DONE" or st.startswith("STOP_READ rc 2")
    open(b + "/run_bs4_read.rc", "w").write("RC 0\n" if st == "READS_DONE" else "RC 2\n" if ok else "RC 1\n")
    open(S + "/read.state", "w").write(st + "\n")
    if not ok:
        open(S + "/sup.rc", "w").write("RC 1 " + st + "\n")
        return 1
    d = H + "/dvkey"
    st2 = supervise("dvkey", [PY, "-I", "-u", d + "/run_dvkey.py"], E_IN + [d + "/run_dvkey.py"], [d + "/out/*.npz", d + "/out/*.ok", d + "/RESULT_DVKEY_*.json"], head_ended)
    open(S + "/sup.rc", "w").write(("RC 0 " if st2 == "DVKEY_DONE" else "RC 1 ") + st + " | " + st2 + "\n")
    return 0 if st2 == "DVKEY_DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
