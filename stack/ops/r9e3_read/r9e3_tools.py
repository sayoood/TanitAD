#!/usr/bin/env python3
"""r9e3_tools.py -- the small helpers r9e3_roll.sh needs around the all-window MAPSEL rolls.  NEW file (E3-READ, 2026-11-29).  numpy + json only (Thor has numpy, no scipy).

    python r9e3_tools.py final <trace.npz> <DEV_HOLD_SPLIT.json>
        rc 0 iff the trace record is FINAL and holds exactly the split's DEV + HOLD S2 window count (2397 + 2357 = 4754): the E2 helper ``r9e2_s6c_tools.py final`` demands the
        DEV count only.  Prints ``n_windows`` on rc 0, ``BAD <why>`` on rc 1 (partial / wrong count / unreadable).
    python r9e3_tools.py summary-done <run dir>/summary.json
        rc 0 iff the E3 run's summary says ``done: true`` and ``final_step`` 73280 (the roll's own refusal, in python for the dry-run tests; the shell uses grep).
"""
from __future__ import annotations

import json
import sys

import numpy as np

SCORED_EMA_STEP = 73280


def check_final_all(trace, split) -> tuple:
    try:
        z = np.load(trace, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        n = int(len(z["ws"]))
        j = json.loads(open(split, encoding="utf-8").read())
        want = int(j["DEV"]["n_windows_s2"]) + int(j["HOLD"]["n_windows_s2"])
    except Exception as e:                                                  # noqa: BLE001 -- any unreadable input is a BAD, never a pass
        return False, f"unreadable ({type(e).__name__}: {e})"
    if meta.get("final") is not True:
        return False, "not final"
    if n != want or int(meta.get("n_windows", -1)) != want:
        return False, f"{n} windows (meta {meta.get('n_windows')}) != the split's DEV + HOLD {want}"
    return True, str(n)


def summary_done(path) -> tuple:
    try:
        s = json.loads(open(path, encoding="utf-8").read())
    except Exception as e:                                                  # noqa: BLE001
        return False, f"unreadable ({type(e).__name__}: {e})"
    if s.get("done") is True and int(s.get("final_step", -1)) == SCORED_EMA_STEP:
        return True, str(s["final_step"])
    return False, f"done={s.get('done')!r} final_step={s.get('final_step')!r}"


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) == 3 and a[0] == "final":
        ok, msg = check_final_all(a[1], a[2])
    elif len(a) == 2 and a[0] == "summary-done":
        ok, msg = summary_done(a[1])
    else:
        print("usage: r9e3_tools.py final <trace.npz> <DEV_HOLD_SPLIT.json> | summary-done <summary.json>", file=sys.stderr)
        return 2
    print(msg if ok else "BAD " + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
