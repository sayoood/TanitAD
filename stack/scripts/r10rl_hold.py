#!/usr/bin/env python3
"""RL-HOLD (MM ruling 2026-12-13): draw the training logs the RL epoch never sees, BEFORE any run.  WHOLE DRIVES, at least 100 logs.

    python r10rl_hold.py --pool-logs <file with one pool log name per line, or a json list> --out-dir D [--n 100] [--unit drive|log]

Rule: a drive is the log name without its two segment numbers (one car, one start time).  The drives are ordered by the sha256 of the drive
NAME and taken whole until at least `n` logs are held.  Why whole drives (MEASURED 2026-12-13 on the real pool, before any run): the first rule,
100 single logs, came from 61 drives and all 61 were also in the pool, so a "held-out" log had neighbours from the same drive in the fit.
`--unit log` is that first rule: the first `n` of the pool's distinct log names ordered by the sha256 of the NAME.  The
draw is a pure function of the name list (no seed, no RNG).  Writes `RL_HOLD_LOGS.txt` (one name per line, in draw order) and
`RL_HOLD_LOGS.sha256.txt` (`<sha256 of the names file>  RL_HOLD_LOGS.txt`).  Never overwrites an existing draw (a re-draw would change what
the probe's L1 fit excluded).  Pool tokens of these logs are excluded from L1's fit (`r10rl_probe_read.py --hold-file`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

NAMES = "RL_HOLD_LOGS.txt"
SHA = "RL_HOLD_LOGS.sha256.txt"


def draw_hold(logs, n: int = 100) -> list:
    uniq = sorted({str(x).strip() for x in logs if str(x).strip()})
    if len(uniq) < n:
        raise ValueError(f"the pool has {len(uniq)} distinct logs < {n}")
    return sorted(uniq, key=lambda s: (hashlib.sha256(s.encode("utf-8")).hexdigest(), s))[:n]


def drive_of(log: str) -> str:
    """`<start>_veh-<n>_<from>_<to>` -> `<start>_veh-<n>`.  A name of another form is a refusal, never its own drive."""
    parts = str(log).strip().split("_")
    if len(parts) != 4 or not parts[1].startswith("veh-") or not (parts[2].isdigit() and parts[3].isdigit()):
        raise ValueError(f"not a log name of the form <start>_veh-<n>_<from>_<to>: {log!r}")
    return "_".join(parts[:2])


def draw_hold_drives(logs, n: int = 100) -> list:
    """Whole drives in sha256 order of the drive name until at least `n` logs are held.  -> the logs, drive by drive."""
    by: dict = {}
    for x in sorted({str(x).strip() for x in logs if str(x).strip()}):
        by.setdefault(drive_of(x), []).append(x)
    out: list = []
    for d in sorted(by, key=lambda s: (hashlib.sha256(s.encode("utf-8")).hexdigest(), s)):
        if len(out) >= n:
            return out
        out += by[d]
    raise ValueError(f"the pool has {len(out)} logs in {len(by)} drives: holding {n} would leave no drive for the fit")


def sha256_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_logs(path: str) -> list:
    txt = open(path, encoding="utf-8").read()
    if txt.lstrip().startswith("["):
        return list(json.loads(txt))
    return txt.splitlines()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-logs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--unit", choices=("drive", "log"), default="drive")
    a = ap.parse_args(argv)
    names, sha = os.path.join(a.out_dir, NAMES), os.path.join(a.out_dir, SHA)
    if os.path.exists(names) or os.path.exists(sha):
        print("ZZREFUSE_hold_exists: an RL-HOLD draw already exists here and is never overwritten")
        return 12
    chosen = (draw_hold_drives if a.unit == "drive" else draw_hold)(read_logs(a.pool_logs), a.n)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(names, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(chosen) + "\n")
    with open(sha, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{sha256_file(names)}  {NAMES}\n")
    nd = len({drive_of(x) for x in chosen}) if a.unit == "drive" else "not-grouped"
    print(f"ZZR10RL_HOLD n={len(chosen)} drives={nd} unit={a.unit} sha256={sha256_file(names)}  (pass --expect-hold {len(chosen)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
