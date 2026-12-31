#!/usr/bin/env python3
"""x3_identity_check -- runbook X3-0.  The knockout wrapper with ``--x3-knockout off`` must reproduce the BANKED unknocked rows.

    python3 x3_identity_check.py --new <smoke rows_R8_LEGAL.jsonl> --banked <banked full rows_R8_LEGAL.jsonl> --out id.json [--tol 1e-3] [--mutate]

Joins on ``token``; compares ``poses`` and ``knots`` (the plan the scorer reads).  PASS iff every smoke token is in the banked file and
max |delta| <= tol (metres/rad; default 1e-3, ESTIMATED -- a same-device rerun is expected bit-identical, the tolerance only absorbs
bf16 kernel nondeterminism).  ``--mutate`` perturbs one new row by 0.05 and must give FAIL (exit 3).  Exit 0 PASS, 3 FAIL.
"""
import argparse
import json
import sys


def load(p):
    d = {}
    for ln in open(p, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("source", "refcv8") == "refcv8":
            d[r["token"]] = r
    return d


def maxabs(a, b):
    fa = [x for row in a for x in row]
    fb = [x for row in b for x in row]
    if len(fa) != len(fb):
        return float("inf")
    return max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--banked", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--mutate", action="store_true")
    a = ap.parse_args(argv)
    new, bank = load(a.new), load(a.banked)
    if a.mutate and new:
        k = sorted(new)[0]
        new[k] = dict(new[k], poses=[[v + 0.05 for v in row] for row in new[k]["poses"]])
    missing = [t for t in new if t not in bank]
    worst, exact = 0.0, 0
    for t in new:
        if t in bank:
            d = max(maxabs(new[t]["poses"], bank[t]["poses"]), maxabs(new[t]["knots"], bank[t]["knots"]))
            worst = max(worst, d)
            exact += d == 0.0
    ok = bool(new) and not missing and worst <= a.tol
    rec = {"PASS": ok, "n_new": len(new), "n_missing_in_banked": len(missing), "max_abs_delta": worst, "n_bit_identical": exact,
           "tol": a.tol, "mutate": a.mutate}
    json.dump(rec, open(a.out, "w"), indent=1)
    print("ZZX3ID_" + ("PASS" if ok else "FAIL"), json.dumps(rec))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
