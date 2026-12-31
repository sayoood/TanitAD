#!/usr/bin/env python3
"""r9e3_kbase.py -- writes the judge's ``kbase`` input ``{"sha256_match": bool, "forward_refit_reproduces": bool|null}``.  CPU, stdlib only.  NEW file (E3-READ, 2026-11-29).

    python r9e3_kbase.py --registered-sha REGISTERED_PF_TABLE.sha256 --banked FROZEN_GAINS_RETIME_train_pf.json [--rederived <re-fit output>.json] --out kbase.json

SEAL DECISION (SEAL_DECISIONS_PRE_DATA_2026-11-08, "K-BASE, must reproduce"): the stricter reading binds -- the sha256 of the registered table matches AND the forward fit re-run on the stored
train tree reproduces the table; the hash alone does not close it.  This script does the two COMPARISONS; it does not run the fit (that is the CPU chain
``FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-20-refcv8-perframe-final/code/chain_trainfit_pf.sh`` -> ``trainfit_pf.py`` -> ``retime_trainfit_r8.py``, run on the dev box on the stored
train139 tree; its output is ``--rederived``).
  sha256_match              sha256(--banked) == the first token of --registered-sha (full 64 hex).
  forward_refit_reproduces  null when --rederived is absent (K-BASE stays OPEN -> verdict INCOMPLETE); else True iff the recursive comparison of --banked and --rederived finds NO differing key and
                            every numeric leaf EXACTLY equal (``--tol`` default 0.0: a tolerance is a decision for the MM, never taken here) and every non-numeric leaf equal EXCEPT the exact paths of
                            ``PROVENANCE_ALLOW`` (timestamp, input-tree paths; MM decision 2026-11-29); False otherwise.  The comparison is
                            ``e3/refcv8_hold/kbase/kbase_cmp.py``'s walk, made a function.  NOTE: byte-different JSON with identical numbers (key order / formatting) is reported in ``sha256_rederived``
                            but does not fail the numeric comparison.
The output also records every number it compared (leaf count, max abs diff, differing keys) -- the judge ignores keys beyond the two it reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


#: MM DECISION 2026-11-29 (pre-data): K-BASE "reproduces" = EVERY NUMERIC LEAF equal at tolerance 0.  Provenance-only STRING leaves are excluded by THIS explicit, listed set of exact paths --
#: never by a pattern, never by key name.  The six below are the only leaves that differ between the banked table (sha 2aacc9ff...) and the re-derived one (sha 6f8c5a70...), MEASURED
#: 2026-11-29 (229 numeric leaves, max |diff| 0.0): the generation timestamp and the absolute path of the input tree (the banked run read C:/Users/Admin/refcv8_pf/trainfit/...,
#: the re-fit a scratch copy).  A path here is skipped only while BOTH sides are strings: a numeric difference, a missing key or a type change at one of these paths is still a difference.
PROVENANCE_ALLOW = frozenset({"/generated", "/tree", "/input_files/S2|s0/dir", "/input_files/S2|s1/dir", "/input_files/S6|s0/dir", "/input_files/S6|s1/dir"})


def walk(a, b, path, stats, tol):
    if path in PROVENANCE_ALLOW and isinstance(a, str) and isinstance(b, str):
        stats.setdefault("excluded", []).append({"path": path, "banked": a, "rederived": b})
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                stats["diff_keys"].append(f"{path}/{k} ONE-SIDED")
            else:
                walk(a[k], b[k], f"{path}/{k}", stats, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            stats["diff_keys"].append(f"{path} LEN {len(a)} {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", stats, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        stats["num"] += 1
        same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if not same:
            d = abs(a - b)
            stats["maxdiff"] = max(stats["maxdiff"], d)
            if d > tol:
                stats["diff_keys"].append(path)
    elif a != b:
        stats["diff_keys"].append(f"{path} STR {str(a)[:60]} | {str(b)[:60]}")


def compare(banked, rederived, tol=0.0) -> dict:
    stats = {"num": 0, "maxdiff": 0.0, "diff_keys": []}
    walk(banked, rederived, "", stats, float(tol))
    return {"numeric_leaves": stats["num"], "max_abs_diff": stats["maxdiff"], "n_differing_keys": len(stats["diff_keys"]), "differing_keys": stats["diff_keys"][:50], "tol": float(tol),
            "provenance_allow_set": sorted(PROVENANCE_ALLOW), "provenance_excluded": stats.get("excluded", []),
            "reproduces": bool(stats["num"] > 0 and not stats["diff_keys"])}


def build(registered_sha_file, banked, rederived=None, tol=0.0) -> dict:
    reg = Path(registered_sha_file).read_text(encoding="utf-8").split()[0].lower()
    if len(reg) != 64 or any(c not in "0123456789abcdef" for c in reg):
        raise SystemExit(f"[r9e3-kbase] REFUSED: {registered_sha_file} does not start with a 64-hex sha256 (a truncated prefix is not a registration)")
    got = sha256_file(banked)
    doc = {"schema": "r9e3-kbase-v1", "sha256_match": got == reg, "sha256_banked": got, "sha256_registered": reg, "banked": str(banked), "registered_file": str(registered_sha_file),
           "forward_refit_reproduces": None, "note": "forward_refit_reproduces null = the re-fit was not run: K-BASE OPEN, verdict INCOMPLETE (seal decision: the hash alone does not close it)"}
    if rederived is not None:
        cmp_ = compare(json.loads(Path(banked).read_text(encoding="utf-8")), json.loads(Path(rederived).read_text(encoding="utf-8")), tol)
        doc.update(forward_refit_reproduces=cmp_["reproduces"], comparison=cmp_, rederived=str(rederived), sha256_rederived=sha256_file(rederived), note="numeric compare, tol "
                   + str(tol) + " (0.0 = exact); sha256_rederived beside, not compared")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registered-sha", required=True)
    ap.add_argument("--banked", required=True)
    ap.add_argument("--rederived", default=None)
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    doc = build(a.registered_sha, a.banked, a.rederived, a.tol)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"[r9e3-kbase] sha256_match={doc['sha256_match']} forward_refit_reproduces={doc['forward_refit_reproduces']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
