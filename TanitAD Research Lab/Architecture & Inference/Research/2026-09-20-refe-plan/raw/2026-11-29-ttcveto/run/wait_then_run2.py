"""MM 2026-11-29: corrected TTC waiter. wait_then_run.py built the shard path as "run\run_shard%d.cmd" in a plain string, so "\r" became a
carriage return; cmd.exe got a broken path and every shard exited at once (3 x 3 tries, waiter_gaveup.txt at 17:43:04 local, no shard log).
Same job otherwise: launch the 3 ttc shards (BelowNormal, hidden, stdin NUL; each waits for commit free >= 6 GB itself), relaunch a shard that
exits without its DONE file (resumable, max 3 tries each), then run ttc_analyse.py and write ANALYSE_DONE."""
import os, subprocess, sys, time

D = "E:/Projects/TanitAD-artifacts/ttcveto/"
FL = 0x08000000 | 0x00004000   # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
procs, tries = {}, {i: 0 for i in range(3)}


def launch(i):
    tries[i] += 1
    cmd = os.path.normpath(os.path.join(D, "run", "run_shard%d.cmd" % i))
    assert os.path.isfile(cmd), cmd
    procs[i] = subprocess.Popen(["cmd.exe", "/c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=FL)
    open(D + "run/pids.txt", "a", encoding="utf-8").write("%s shard%d try%d cmd_pid=%d (wait_then_run2)\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), i, tries[i], procs[i].pid))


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
                open(D + "run/waiter_gaveup.txt", "a", encoding="utf-8").write("wait_then_run2: shard %d failed 3 times\n" % i)
                sys.exit(1)
            launch(i)
py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
r = subprocess.run([py, "-W", "ignore", D + "ttc_analyse.py"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
open(D + "run/analyse.log", "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr)
open(D + "ANALYSE_DONE", "w", encoding="utf-8").write("rc=%d\n" % r.returncode)
