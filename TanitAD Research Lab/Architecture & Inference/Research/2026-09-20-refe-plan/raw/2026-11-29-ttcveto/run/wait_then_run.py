"""Detached waiter: (1) poll ncveto DONE_{0,1,2}of3; (2) launch the 3 ttc shards (BelowNormal, hidden, stdin NUL; each waits for commit free >= 6 GB itself);
(3) relaunch a shard that exits without its DONE file (resumable, max 3 tries); (4) run ttc_analyse.py and write ANALYSE_DONE."""
import os, subprocess, sys, time
D = "E:/Projects/TanitAD-artifacts/ttcveto/"
N = "E:/Projects/TanitAD-artifacts/ncveto/full/"
while not all(os.path.exists(N + "DONE_%dof3" % i) for i in range(3)):
    time.sleep(30)
FL = 0x08000000 | 0x00004000   # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
procs, tries = {}, {i: 0 for i in range(3)}
def launch(i):
    tries[i] += 1
    procs[i] = subprocess.Popen(["cmd.exe", "/c", D.replace("/", "\\") + "run\run_shard%d.cmd" % i], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=FL)
    open(D + "run/pids.txt", "a", encoding="utf-8").write("%s shard%d try%d cmd_pid=%d\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), i, tries[i], procs[i].pid))
for i in range(3): launch(i)
while True:
    time.sleep(30)
    done = [os.path.exists(D + "full/DONE_%dof3" % i) for i in range(3)]
    if all(done): break
    for i in range(3):
        if not done[i] and procs[i].poll() is not None:
            if tries[i] >= 3:
                open(D + "run/waiter_gaveup.txt", "a").write("shard %d failed 3 times\n" % i); sys.exit(1)
            launch(i)
py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
r = subprocess.run([py, "-W", "ignore", D + "ttc_analyse.py"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
open(D + "run/analyse.log", "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr)
open(D + "ANALYSE_DONE", "w").write("rc=%d\n" % r.returncode)
