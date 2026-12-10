#!/usr/bin/env python3
"""eq_a1xc -- MM RULING D8(d): the EQ-A1XC equivalence comparator. Stdlib only (runs under the pod's python3 shim and on the dev box).

    python3 eq_a1xc.py --banked-dir <A1X-C x4c/navtest/xc_SMOKE20/bridge_navtest> --new-dir <re-rolled .../bridge_navtest> --tree-commit <arm launch commit> --out EQ_A1XC.json [--tol 1e-4]

Compares the EMITTED PLAN of every token at both inference seeds (``rows_R8_LEGAL.jsonl`` and ``rows_R8_LEGAL_s1.jsonl`` in each dir). One row = one token; the plan is
the row's ``poses`` (what the NavSim scorer reads) AND ``knots`` (the trajectory the model emitted; ``run_bridge8.py`` writes both). Rows are matched BY TOKEN.
PASS iff for BOTH arms the token sets are equal, n_tokens == 20 and the max abs difference over every number of poses and knots is <= tol (default 1e-4 m: it absorbs float
formatting only; the K0 bit-identity rule allows 0). FAIL = a finite difference above tol (exit 3). REFUSES (exit 2, nothing written) rather than guessing when a file is missing,
the token sets differ, a token is duplicated, a row lacks a numeric ``poses`` / ``knots`` field, or the shapes differ.
The JSON carries verdict, n_tokens, max_abs_m per arm, the tolerance, the tree commit and both files' md5 per arm (the verdict is bound to those bytes).
"""
import argparse
import hashlib
import json
import math
import os
import sys

ARMS = ("R8_LEGAL", "R8_LEGAL_s1")
PLAN_FIELDS = ("poses", "knots")
N_EXPECTED = 20
TOL = 1e-4


class Refusal(Exception):
    pass


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(path):
    if not os.path.isfile(path):
        raise Refusal(f"missing rows file {path}")
    out = {}
    for i, ln in enumerate(open(path, encoding="utf-8"), 1):
        if not ln.strip():
            continue
        r = json.loads(ln)
        tok = r.get("token")
        if tok is None:
            raise Refusal(f"{path}:{i} row has no token")
        tok = str(tok)
        if tok in out:
            raise Refusal(f"{path}:{i} duplicate token")
        out[tok] = r
    return out


def flat(x, where):
    if isinstance(x, bool) or x is None:
        raise Refusal(f"{where}: non-numeric plan value {x!r}")
    if isinstance(x, (int, float)):
        if not math.isfinite(x):
            raise Refusal(f"{where}: non-finite plan value {x!r}")
        return [float(x)]
    if isinstance(x, list):
        out = []
        for v in x:
            out.extend(flat(v, where))
        return out
    raise Refusal(f"{where}: non-numeric plan value {x!r}")


def plan(row, where):
    out = {}
    for f in PLAN_FIELDS:
        if f not in row:
            raise Refusal(f"{where}: row has no plan field {f!r} (source={row.get('source')!r}); refusing to guess")
        v = flat(row[f], f"{where}.{f}")
        if not v:
            raise Refusal(f"{where}.{f}: empty")
        out[f] = v
    return out


def compare(banked_dir, new_dir, tol=TOL):
    """-> record dict (verdict PASS|FAIL); raises Refusal."""
    per_arm, md5s, ntok = {}, {}, set()
    for arm in ARMS:
        bp, np_ = os.path.join(banked_dir, f"rows_{arm}.jsonl"), os.path.join(new_dir, f"rows_{arm}.jsonl")
        b, n = load_rows(bp), load_rows(np_)
        if set(b) != set(n):
            raise Refusal(f"{arm}: token sets differ (banked-only {len(set(b) - set(n))}, new-only {len(set(n) - set(b))})")
        if len(b) != N_EXPECTED:
            raise Refusal(f"{arm}: {len(b)} tokens, expected {N_EXPECTED}")
        worst = 0.0
        for t in sorted(b):
            pb, pn = plan(b[t], f"{arm} banked {t}"), plan(n[t], f"{arm} new {t}")
            for f in PLAN_FIELDS:
                if len(pb[f]) != len(pn[f]):
                    raise Refusal(f"{arm} {t}.{f}: shapes differ ({len(pb[f])} vs {len(pn[f])} values)")
                worst = max(worst, max(abs(x - y) for x, y in zip(pb[f], pn[f])))
        per_arm[arm] = worst
        md5s[arm] = {"banked_rows_md5": md5(bp), "new_rows_md5": md5(np_)}
        ntok.add(len(b))
    ok = all(v <= tol for v in per_arm.values())
    return {"schema": "eq_a1xc-1", "verdict": "PASS" if ok else "FAIL", "n_tokens": ntok.pop(), "max_abs_m": per_arm, "tolerance_m": tol,
            "plan_fields": list(PLAN_FIELDS), "md5": md5s}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--banked-dir", required=True)
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--tree-commit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=TOL)
    a = ap.parse_args(argv)
    try:
        rec = compare(a.banked_dir, a.new_dir, a.tol)
    except Refusal as e:
        print("ZZREFUSE_eq_a1xc", e)
        return 2
    rec["tree_commit"] = a.tree_commit
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print("ZZEQ_A1XC_" + rec["verdict"], json.dumps(rec))
    return 0 if rec["verdict"] == "PASS" else 3


if __name__ == "__main__":
    sys.exit(main())
