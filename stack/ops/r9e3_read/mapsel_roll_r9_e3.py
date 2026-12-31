"""mapsel_roll_r9_e3.py -- the E2 MAPSEL roll wrapper (``r9e2_read/mapsel_roll_r9_e2.py``) over ALL eval139 windows.  NEW file (E3-READ, 2026-11-29).

The S6c read of the E3 judge scores the HOLD half of the trace (``s6c_hold.py`` filters a trace to HOLD) for BOTH arms at inference seeds 0 AND 1, so the roll keeps every window
(the E2 wrapper restricts to DEV and refuses the rest).  Same pins, same staging, same own-planes switch.  ``--windows-json`` is replaced by a copy next to ``--trace-out`` named
``windows_dev.json`` by the E2 code (a misnomer here: it holds ALL windows); the all-window check is ``run_battery_r9_e3.make_all_window_filter``.

    python mapsel_roll_r9_e3.py --mapsel-code D --infer-seed N --own-planes skip|require --trace-out T.npz --rast-dir R --map-gt-root G --require-seal -- <battery child argv>
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "r9e2_read"))
import run_battery_r9_e3 as E3  # noqa: E402  (also imports the E2 driver as R9)
import mapsel_roll_r9_e2 as MR  # noqa: E402


def main(argv=None) -> int:
    E3.R9.make_dev_window_filter = E3.make_all_window_filter      # dev_windows_arg looks it up on the R9 module at call time
    return MR.main(argv)


if __name__ == "__main__":
    sys.exit(main())
