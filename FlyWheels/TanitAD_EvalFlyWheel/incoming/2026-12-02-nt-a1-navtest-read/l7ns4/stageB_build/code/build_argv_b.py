#!/usr/bin/env python3
"""build_argv_b -- the Stage B argv builder: the SEALED recipe literals (l7ns4b_gate.RECIPE_B) for a profile, plus the path flags the MM supplies.  Writes ARGV.json (a JSON list).

    python build_argv_b.py --profile l7ns4-b-s0red --bank-fan F --bank-q Q --bank-scores DIR --bank-tokens T --navsim-ci C --cache-dir DIR --a1-ckpt CK --out DIR --argv-file ARGV.json

Every lever is NAMED (no enabling default exists); the values come from the profile, never from the command line, so a lever cannot be changed here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4b_gate as GB  # noqa: E402
import l7ns4b_train as TB  # noqa: E402


def build(profile: str, paths: dict) -> list:
    prof = GB.profiles_b()[profile]
    missing = [p for p in TB.PATHS if p not in paths]
    if missing:
        raise ValueError(f"missing path flags {missing}")
    argv = []
    for lev in TB.LEVERS:
        argv += ["--" + lev, prof["expect"][lev]]
    for p in TB.PATHS:
        argv += ["--" + p, str(paths[p])]
    return argv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--argv-file", required=True)
    for p in TB.PATHS:
        ap.add_argument("--" + p, required=True)
    a = ap.parse_args(argv)
    av = build(a.profile, {p: getattr(a, p.replace("-", "_")) for p in TB.PATHS})
    with open(a.argv_file, "w", encoding="utf-8") as f:
        json.dump(av, f)
    print(f"wrote {len(av)} tokens to {a.argv_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
