"""Paths for the X-TAC kit tests (CPU only).  ``code/`` goes on sys.path; the repo tree (``stack/``, ``taniteval/``, the NavSim kits) is found, in order, from
``XTAC_TREE``, then the repo root above this kit.  ``stack/tests/_refcv8_rig.py`` (the repo's tiny REAL ``RefCV3Model`` with the refcv8 seams) is imported by path.
If no ``taniteval`` is importable the minimal shim of the 2026-12-02 fanhead tests (real copies of ci.py / navsim_ci.py) is appended."""
import importlib.util
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
INC = os.path.dirname(KIT)
ROOT = os.path.abspath(os.environ.get("XTAC_TREE") or os.path.join(KIT, *([".."] * 4)))
os.environ.setdefault("XTAC_TREE", ROOT)
sys.path.insert(0, os.path.join(KIT, "code"))
for _p in (os.path.join(ROOT, "stack", "tests"), os.path.join(ROOT, "stack", "scripts"), os.path.join(ROOT, "stack"), os.path.join(ROOT, "taniteval")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:        # noqa: BLE001
    _have = False
REF = os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "fanhead", "tests", "_ref")
if not _have and os.path.isdir(REF):
    sys.path.append(REF)
BARS8 = os.path.join(INC, "2026-10-19-refcv8-navsim", "code", "navsim_bars8.py")
NAVSIM_CI = os.path.join(ROOT, "taniteval", "adapters", "navsim_ci.py")
if not os.path.exists(NAVSIM_CI):
    NAVSIM_CI = os.path.join(REF, "taniteval", "adapters", "navsim_ci.py")
X2READ = os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "code", "x2_read.py")
