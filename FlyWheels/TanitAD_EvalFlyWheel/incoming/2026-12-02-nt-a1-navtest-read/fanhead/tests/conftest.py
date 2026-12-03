"""Puts ../code on sys.path; if no real ``taniteval`` is importable (the dev box / a bare pod venv) the minimal test shim in ./_ref is appended
(real copies of ci.py, bench/navsim/bridge.py, adapters/navsim_ci.py from the repo mirror; the shim's package __init__ files are empty)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:        # noqa: BLE001
    _have = False
if not _have:
    sys.path.append(os.path.join(HERE, "_ref"))
NAVSIM_CI = os.environ.get("NAVSIM_CI_PATH") or os.path.join(HERE, "_ref", "taniteval", "adapters", "navsim_ci.py")
