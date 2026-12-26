"""Puts ../code, ./_ref/ext (verbatim copies of the pinned instruments: navsim_bars8, x2_read, nt_decide_rules, x3_identity_check, gate_knockout)
and -- when no real ``taniteval`` is importable -- ./_ref (ci.py, bridge.py, navsim_ci.py) on sys.path.  Gate tests need ``tanitad`` (refc decoder):
PYTHONPATH must carry <tree>/stack (Windows ';').  Run the WHOLE tree: ``pytest -q`` from the gatek_build folder."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(HERE, "_ref", "ext"))
try:
    _have = importlib.util.find_spec("taniteval") is not None
except Exception:        # noqa: BLE001
    _have = False
if not _have:
    sys.path.append(os.path.join(HERE, "_ref"))
os.environ.setdefault("NAVSIM_CI_PATH", os.path.join(HERE, "_ref", "taniteval", "adapters", "navsim_ci.py"))
os.environ.setdefault("NAVSIM_BARS8_PATH", os.path.join(HERE, "_ref", "ext", "navsim_bars8.py"))
