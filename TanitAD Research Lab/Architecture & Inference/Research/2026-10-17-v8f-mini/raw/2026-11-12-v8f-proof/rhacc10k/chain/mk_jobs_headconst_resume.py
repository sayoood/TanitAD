"""Card ADD154: job files headconst_r2 / headconst_r3 (chunks 2 and 3 with --skip-runs), CRLF."""
import os

CH = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\tanitad\venv\Scripts\python.exe"
Q = r"D:\tanitad\rhacc10k\kit\box2_headconst_queue.py"
for name, args in (("r2", "--skip-runs 6 --max-runs 12"), ("r3", "--skip-runs 12 --max-runs 18")):
    with open(os.path.join(CH, "headconst_%s.cmd" % name), "w", newline="\r\n") as f:
        f.write("@echo off\n%s %s %s\n" % (PY, Q, args))
print("ok")
