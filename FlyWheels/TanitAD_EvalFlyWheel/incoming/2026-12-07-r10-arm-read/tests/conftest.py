"""Locates A1's pinned instruments. In the repo layout they sit in sibling folders; for a staged copy set R10_EXPORT to a `git archive` of the tip
(stack / taniteval / FlyWheels/...incoming/2026-10-19-refcv8-navsim and 2026-12-02-nt-a1-navtest-read)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
KIT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(KIT, "..", "..", "..", ".."))
EXP = os.environ.get("R10_EXPORT") or (REPO if os.path.exists(os.path.join(REPO, "taniteval", "adapters", "navsim_ci.py")) else "")
if EXP:
    inc = os.path.join(EXP, "FlyWheels", "TanitAD_EvalFlyWheel", "incoming")
    os.environ.setdefault("A1READ_CODE", os.path.join(inc, "2026-12-02-nt-a1-navtest-read", "code"))
    os.environ.setdefault("NAVSIM_BARS8_PATH", os.path.join(inc, "2026-10-19-refcv8-navsim", "code", "navsim_bars8.py"))
    os.environ.setdefault("NAVSIM_CI_PATH", os.path.join(EXP, "taniteval", "adapters", "navsim_ci.py"))
    sys.path.insert(0, os.path.join(EXP, "taniteval"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
