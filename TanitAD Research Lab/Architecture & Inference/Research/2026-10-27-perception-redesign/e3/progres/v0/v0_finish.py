"""Detached finisher: waits for the V0-E cross-fit to write DONE, then runs cell E (seeds 0, 1) and the report. Started with nohup; logs to raw/finish.log."""
import subprocess, sys, time
from pathlib import Path
V0 = Path("C:/Users/Admin/pres_work/v0"); PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
while "DONE" not in (V0 / "raw/crossfit.log").read_text(errors="ignore").split("\n")[-3:].__str__() and not (V0 / "raw/crossfit_S6.npz").exists():
    time.sleep(10)
time.sleep(5)
for args in (["v0_run.py", "cells", "E"], ["v0_report.py"]):
    r = subprocess.run([PY, "-I", "-X", "utf8", *args], cwd=V0, capture_output=True, text=True, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "-1"})
    print(args, r.returncode, r.stdout[-600:], r.stderr[-600:], flush=True)
    if r.returncode:
        sys.exit(r.returncode)
(V0 / "raw/FINISH_DONE").write_text("ok")
