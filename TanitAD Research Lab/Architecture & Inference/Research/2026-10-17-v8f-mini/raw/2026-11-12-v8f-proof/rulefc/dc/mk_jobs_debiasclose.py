"""Card ADD159: box-2 job files debiasclose_c1 / c2 / c3 (three chunks of four runs, one model seed each), CRLF, written next to this file."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\tanitad\venv\Scripts\python.exe"
Q = r"D:\tanitad\rhacc10k\kit\box2_debiasclose_queue.py"
for name, args in (("c1", "--max-runs 4"), ("c2", "--skip-runs 4 --max-runs 8"), ("c3", "--skip-runs 8 --max-runs 12")):
    with open(os.path.join(HERE, "debiasclose_%s.cmd" % name), "w", newline="\r\n") as f:
        f.write("@echo off\n%s %s %s\n" % (PY, Q, args))
print("ok")
