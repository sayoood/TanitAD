#!/usr/bin/env python3
"""RL-HOLD (MM ruling APPROVED 2026-12-13): draw the 100 training logs the RL epoch never sees, BEFORE any run.

    python r10rl_hold.py --pool-logs <file with one pool log name per line, or a json list> --out-dir D [--n 100]

Rule (design sec. 9 / card sec. 2): the logs are the first `n` of the pool's distinct log names ordered by the sha256 of the NAME.  The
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
    a = ap.parse_args(argv)
    names, sha = os.path.join(a.out_dir, NAMES), os.path.join(a.out_dir, SHA)
    if os.path.exists(names) or os.path.exists(sha):
        print("ZZREFUSE_hold_exists: an RL-HOLD draw already exists here and is never overwritten")
        return 12
    chosen = draw_hold(read_logs(a.pool_logs), a.n)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(names, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(chosen) + "\n")
    with open(sha, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{sha256_file(names)}  {NAMES}\n")
    print(f"ZZR10RL_HOLD n={len(chosen)} sha256={sha256_file(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
