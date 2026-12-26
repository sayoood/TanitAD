"""Puts ../code, the L7-NS-0 kit and the E-NS-HEAD reader on sys.path; the minimal taniteval shim lives in the L7-NS-0 kit's tests/_ref (real copies of ci.py, navsim_ci.py)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
X2POD = os.path.dirname(BUILD)
sys.path.insert(0, os.path.join(BUILD, "code"))
for p in (os.environ.get("L7NS0_CODE") or os.path.join(X2POD, "l7ns0_build", "code"), os.environ.get("FANHEAD_CODE") or os.path.join(X2POD, "fanhead_build", "code")):
    if p not in sys.path:
        sys.path.append(p)
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:  # noqa: BLE001
    _have = False
_REF = os.path.join(X2POD, "l7ns0_build", "tests", "_ref")
if not _have:
    sys.path.append(_REF)
NAVSIM_CI = os.environ.get("NAVSIM_CI_PATH") or os.path.join(_REF, "taniteval", "adapters", "navsim_ci.py")
FANHEAD_TESTS = os.path.join(X2POD, "fanhead_build", "tests")
