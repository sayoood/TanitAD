"""r9_fam1_read_w_map.py -- read the map-dose controller's weight at the FAM-1 branch source step (MM 4a3d05, hold_r9_fam1_build; PREREG_FAM1_LATERAL_LEVER 3a).

FL1's fixed ``--w-map-hires`` is "the share controller's weight at the branch source (step 60,500)". The controller writes ``dc_w_eff`` (the weight it set at a firing) into E3's
``metrics.jsonl`` row of the firing step; that weight acts from the NEXT step, so the weight in force AT step S is the ``dc_w_eff`` of the last firing row whose step is <= S.
NEVER chosen from any FAM-1 number: this tool reads E3's own log only.

  python r9_fam1_read_w_map.py <metrics.jsonl> [--at 60500] [--json]

Exit 0: a firing row at step <= --at exists AND the log reaches --at (the weight is the one in force at --at); the literal is printed.
Exit 2: the log has not reached --at yet (the LATEST reading is printed, labelled NOT the source reading); exit 3: no firing row at all / unreadable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys


def read(path: str, at: int = 60500) -> dict:
    """``{'at', 'last_step', 'reached', 'fire_step', 'w_eff', 'w_before', 'n_fire_rows'}`` from E3's metrics.jsonl. Pure of side effects."""
    last_step, fire, n = None, None, 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue                                               # a torn last line while the run writes
            s = r.get("step")
            if not isinstance(s, int):
                continue
            last_step = s if last_step is None else max(last_step, s)
            w = r.get("dc_w_eff")
            if isinstance(w, (int, float)) and math.isfinite(w) and s <= at:
                n += 1
                if fire is None or s >= fire[0]:
                    fire = (s, float(w), r.get("dc_w_before"))
    return {"at": at, "last_step": last_step, "reached": last_step is not None and last_step >= at,
            "fire_step": None if fire is None else fire[0], "w_eff": None if fire is None else fire[1],
            "w_before": None if fire is None else fire[2], "n_fire_rows": n}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("metrics")
    ap.add_argument("--at", type=int, default=60500)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        rec = read(a.metrics, a.at)
    except OSError as e:
        print(f"[fam1-wmap] cannot read {a.metrics}: {e}", file=sys.stderr)
        return 3
    if a.json:
        print(json.dumps(rec, sort_keys=True))
    if rec["w_eff"] is None:
        print(f"[fam1-wmap] no dc_w_eff firing row at step <= {a.at} (log reaches {rec['last_step']})", file=sys.stderr)
        return 3
    if not rec["reached"]:
        print(f"[fam1-wmap] NOT THE SOURCE READING: the log reaches step {rec['last_step']} < {a.at}; the latest firing (step {rec['fire_step']}) set "
              f"dc_w_eff {rec['w_eff']!r}. Re-run once E3 passes {a.at}.", file=sys.stderr)
        return 2
    print(f"W_MAP_HIRES_AT_{a.at} {rec['w_eff']!r}  (firing row step {rec['fire_step']}, log reaches {rec['last_step']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
