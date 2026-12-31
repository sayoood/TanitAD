#!/usr/bin/env python3
"""quote_progress_threshold -- finds NAVSIM's `progress_distance_threshold` in the pod's navsim source and quotes it file:line (PREREG_R10SCR_SELFIX sec. 2, arm P).

    python quote_progress_threshold.py --roots <dir>[:<dir>...] --expect-m 5.0 --out progress_threshold.json

Scans every .py / .yaml / .yml under the roots (and the directory of an importable `navsim` package, if any) for an assignment of `progress_distance_threshold`. Writes
{"found": [{"where": "<file>:<line>", "text": ..., "value_m": ...}], "value_m", "where", "expect_m", "match"}. match is True only when at least one assignment was found and EVERY
one reads the expected value. Exit 0 on match, 3 otherwise (nothing found = no match: the constant in refcv10_scorer.EP_GEOM_FLOOR_M is then not a quoted fact).
"""
import argparse
import importlib.util
import json
import os
import re
import sys

PAT = re.compile(r"progress_distance_threshold\s*[:=]\s*(?:[A-Za-z_\.\[\]]+\s*=\s*)?([0-9]+(?:\.[0-9]+)?)")


def scan(roots):
    found = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in (".git", "__pycache__", "node_modules")]
            for f in fn:
                if not f.endswith((".py", ".yaml", ".yml")):
                    continue
                p = os.path.join(dp, f)
                try:
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        for i, ln in enumerate(fh, 1):
                            m = PAT.search(ln)
                            if m:
                                found.append({"where": f"{p}:{i}", "text": ln.strip()[:200], "value_m": float(m.group(1))})
                except OSError:
                    continue
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True)
    ap.add_argument("--expect-m", required=True, type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    roots = [r for r in a.roots.split(":") if r]
    try:
        sp = importlib.util.find_spec("navsim")
        if sp and sp.submodule_search_locations:
            roots += list(sp.submodule_search_locations)
    except Exception:  # noqa: BLE001 -- an import problem is not a quote
        pass
    found = scan(roots)
    vals = sorted({f["value_m"] for f in found})
    match = bool(found) and vals == [a.expect_m]
    rec = {"schema": "r10_selfix_progress_threshold-1", "roots": roots, "found": found, "value_m": vals[0] if len(vals) == 1 else None, "where": found[0]["where"] if found else None,
           "expect_m": a.expect_m, "match": match}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print("ZZPROGRESS_THRESHOLD_" + ("MATCH" if match else "NO_MATCH"), json.dumps({"values": vals, "n_found": len(found), "expect_m": a.expect_m}))
    return 0 if match else 3


if __name__ == "__main__":
    sys.exit(main())
