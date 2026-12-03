"""Puts ../code and the fan_headroom reader's code dir on sys.path; a minimal taniteval shim (_ref: real copies of ci.py and adapters/navsim_ci.py)
is appended when no real taniteval is importable."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BUILD, "code"))
FANHEAD_CODE = os.environ.get("FANHEAD_CODE") or os.path.join(os.path.dirname(BUILD), "fanhead_build", "code")
sys.path.append(FANHEAD_CODE)
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:  # noqa: BLE001
    _have = False
if not _have:
    sys.path.append(os.path.join(HERE, "_ref"))
NAVSIM_CI = os.environ.get("NAVSIM_CI_PATH") or os.path.join(HERE, "_ref", "taniteval", "adapters", "navsim_ci.py")
