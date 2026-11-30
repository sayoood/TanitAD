"""Import-path bootstrap for the VAGT build (CPU-only B-stage).

Resolution order for the two source roots the build imports from (never edits):
  REFE  = $TANITAD_REFE_PKG   (the dir holding model.py, aux_drivable_head.py, vdt_train.py, ...)
  STACK = $TANITAD_STACK      (the dir holding the `tanitad` package)
Defaults: the remote-tip export under vagt/tip/ (scratch of the build agent).  Once landed next to
refe/, set TANITAD_REFE_PKG to that refe dir; the stack dir is then <repo>/stack.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_TIP = HERE.parent / "tip"
_REFE_REL = Path("TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe")
# MM 2026-11-29: once landed IN refe/ (next to launch_gate.py and vdt_train.py) the defaults are that refe dir and <repo>/stack
# (refe = <repo>/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe, so <repo> = HERE.parents[4]).
_LANDED = (HERE / "launch_gate.py").is_file() and (HERE / "vdt_train.py").is_file()


def refe_dir() -> Path:
    e = os.environ.get("TANITAD_REFE_PKG")
    if e:
        return Path(e)
    return HERE if _LANDED else _TIP / _REFE_REL


def stack_dir() -> Path:
    e = os.environ.get("TANITAD_STACK")
    if e:
        return Path(e)
    return HERE.parents[4] / "stack" if _LANDED else _TIP / "stack"


def ensure_paths() -> None:
    for p in (str(HERE), str(refe_dir()), str(stack_dir())):
        if p not in sys.path:
            sys.path.insert(0, p)
