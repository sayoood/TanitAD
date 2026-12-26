"""MM 2026-11-29 gate F2 waiter: launch the 3 MF-T shards (BelowNormal, hidden, stdin NUL; each waits for commit free >= 6 GB itself),
relaunch a shard that exits without its DONE file (max 3 tries), then merge_f2.py -> ttc_analyse_f2.py -> gate_f2.py, and write F2_DONE.
Paths are built with os.path.join (a "\\r" in a plain string broke the first TTC waiter)."""
import os, subprocess, sys, time

D = "E:/Projects/TanitAD-artifacts/ttcveto/mft/"
FL = 0x08000000 | 0x00004000
py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
procs, tries = {}, {i: 0 for i in range(3)}


def launch(i):
    tries[i] += 1
    cmd = os.path.normpath(os.path.join(D, "run_shard%d.cmd" % i))
    assert os.path.isfile(cmd), cmd
    procs[i] = subprocess.Popen(["cmd.exe", "/c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=FL)
    open(D + "pids.txt", "a", encoding="utf-8").write("%s shard%d try%d cmd_pid=%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), i, tries[i], procs[i].pid))


for i in range(3):
    launch(i)
while True:
    time.sleep(30)
    done = [os.path.exists(D + "full/DONE_%dof3" % i) for i in range(3)]
    if all(done):
        break
    for i in range(3):
        if not done[i] and procs[i].poll() is not None:
            if tries[i] >= 3:
                open(D + "F2_FAILED", "w", encoding="utf-8").write("shard %d failed 3 times\n" % i); sys.exit(1)
            launch(i)
log = open(D + "f2_post.log", "w", encoding="utf-8")
for args in ([py, "-W", "ignore", D + "merge_f2.py"],
             [py, "-W", "ignore", D + "ttc_analyse_f2.py", D + "merged/", D],
             [py, "-W", "ignore", D + "gate_f2.py"]):
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    log.write("== %s rc=%d\n%s\n%s\n" % (os.path.basename(args[-1] if args[-1].endswith(".py") else args[3]), r.returncode, r.stdout[-4000:], r.stderr[-4000:])); log.flush()
    if r.returncode != 0:
        open(D + "F2_FAILED", "w", encoding="utf-8").write("post step rc=%d: %s\n" % (r.returncode, " ".join(args[-2:]))); sys.exit(1)
open(D + "F2_DONE", "w", encoding="utf-8").write("ok\n")
