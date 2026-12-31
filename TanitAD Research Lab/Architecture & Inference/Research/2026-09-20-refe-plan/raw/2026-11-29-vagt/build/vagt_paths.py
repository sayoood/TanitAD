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


def refe_dir() -> Path:
    e = os.environ.get("TANITAD_REFE_PKG")
    return Path(e) if e else _TIP / _REFE_REL


def stack_dir() -> Path:
    e = os.environ.get("TANITAD_STACK")
    return Path(e) if e else _TIP / "stack"


def ensure_paths() -> None:
    for p in (str(HERE), str(refe_dir()), str(stack_dir())):
        if p not in sys.path:
            sys.path.insert(0, p)
