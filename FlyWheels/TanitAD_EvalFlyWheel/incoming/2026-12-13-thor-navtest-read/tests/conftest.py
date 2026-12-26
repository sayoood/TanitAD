"""Locates the kit, the repo-shaped export and the pod kit it ports. The kit sits inside a `git archive` export of the tip (stack, taniteval, FlyWheels/...incoming/...) or in the repo itself."""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, ".."))
INC = os.path.abspath(os.path.join(KIT, ".."))
REPO = os.path.abspath(os.path.join(KIT, "..", "..", "..", ".."))
R10 = os.path.join(INC, "2026-12-07-r10-arm-read")
A1XC = os.path.join(INC, "2026-12-06-a1xc-read")
A1 = os.path.join(INC, "2026-12-02-nt-a1-navtest-read")
BANKED = os.path.join(A1XC, "results", "read")
THOR = os.path.join(KIT, "thor")
CODE = os.path.join(KIT, "code")
BASH = os.environ.get("THOR_BASH") or ("C:/Program Files/Git/bin/bash.exe" if os.path.exists("C:/Program Files/Git/bin/bash.exe") else shutil.which("bash"))   # NEVER a bare `bash`: it can be WSL
sys.path.insert(0, CODE)
sys.path.insert(0, THOR)
sys.path.insert(0, os.path.join(R10, "code"))
sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
