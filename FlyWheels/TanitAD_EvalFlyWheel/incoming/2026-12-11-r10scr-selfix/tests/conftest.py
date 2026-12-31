"""Locates this kit's code, the arm-read kit's code and tests (stand-in generator), and A1's pinned instruments. In the repo layout they sit in sibling folders; for a staged copy set
R10_EXPORT to a `git archive` of the tip (stack / taniteval / FlyWheels/...incoming/{2026-10-19-refcv8-navsim, 2026-12-02-nt-a1-navtest-read, 2026-12-04-capscorecard, 2026-12-07-r10-arm-read})."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, ".."))
INC_LOCAL = os.path.abspath(os.path.join(KIT, ".."))
REPO = os.path.abspath(os.path.join(KIT, "..", "..", "..", ".."))
EXP = os.environ.get("R10_EXPORT") or (REPO if os.path.exists(os.path.join(REPO, "taniteval", "adapters", "navsim_ci.py")) else "")
INC = os.path.join(EXP, "FlyWheels", "TanitAD_EvalFlyWheel", "incoming") if EXP else INC_LOCAL
ARM_KIT = os.path.join(INC, "2026-12-07-r10-arm-read")
for p in (os.path.join(KIT, "code"), os.path.join(ARM_KIT, "code"), os.path.join(ARM_KIT, "tests"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
if EXP:
    os.environ.setdefault("A1READ_CODE", os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "code"))
    os.environ.setdefault("NAVSIM_BARS8_PATH", os.path.join(INC, "2026-10-19-refcv8-navsim", "code", "navsim_bars8.py"))
    os.environ.setdefault("NAVSIM_CI_PATH", os.path.join(EXP, "taniteval", "adapters", "navsim_ci.py"))
    sys.path.insert(0, os.path.join(EXP, "taniteval"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
