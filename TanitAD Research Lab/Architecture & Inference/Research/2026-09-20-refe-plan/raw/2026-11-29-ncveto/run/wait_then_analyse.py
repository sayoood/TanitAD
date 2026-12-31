import os, subprocess, sys, time
D = "E:/Projects/TanitAD-artifacts/ncveto/"
while not all(os.path.exists(D + "full/DONE_%dof3" % i) for i in range(3)):
    time.sleep(30)
py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
r = subprocess.run([py, "-W", "ignore", D + "nc_analyse.py"], capture_output=True, text=True, encoding="utf-8", errors="replace")
open(D + "run/analyse.log", "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr)
open(D + "ANALYSE_DONE", "w").write("rc=%d\n" % r.returncode)
