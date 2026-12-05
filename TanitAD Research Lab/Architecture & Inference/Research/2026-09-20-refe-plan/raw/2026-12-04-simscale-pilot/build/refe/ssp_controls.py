#!/usr/bin/env python3
"""SSPOOL controls that run without a training launch (PREREG_SSPOOL.md section 6).  Each returns a dict with `pass` and the raw fields it judged; every one has a deliberate-regression arm (tests).  CPU.

  ctrl_union      CTRL-UNION      the real rows of index_ss are byte-identical to index_l2.csv; every other row has src == simscale; no duplicate token
  ctrl_foldmap    CTRL-FOLDMAP    a run's built.json fold_of_log (and its (log, fold) pair count) equals section 2.2's rule on every log; the real logs' folds equal Level 2's sealed ones
  ctrl_oofreal    CTRL-OOFREAL    the OOF's tokens_sha256 equals Level 2's (the same real tokens in the same order)
  ctrl_leak_ss    CTRL-LEAK-SS    no SimScale base log is a navtest log; no SimScale token is a real-pool token
  ctrl_real_only  the train-only guard as a check: an index handed to an OOF / CV / navtest read carries no SimScale row

    python ssp_controls.py union --union index_ss.csv --l2-index index_l2.csv
    python ssp_controls.py foldmap --union index_ss.csv --l2-index index_l2.csv [--built <run>/built.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_common as S  # noqa: E402


def ctrl_union(union_path, l2_path) -> dict:
    r = S.union_reasons(union_path, l2_path)
    return {"pass": not r, "reasons": r, "union_sha256": S.sha256_file(union_path), "l2_index_sha256": S.sha256_file(l2_path), "l2_sha_matches_card_prefix": S.sha256_file(l2_path).startswith(S.L2_INDEX_SHA_PREFIX)}


def ctrl_foldmap(union_rows, l2_rows, built=None) -> dict:
    """The union's folds (and, if given, a run's built record) against section 2.2.  Also the real logs against Level 2's OWN sealed fold column (not merely against cv_folds): a re-derived rule that happens to
    agree with itself proves nothing about the index Level 2 trained on."""
    reasons = S.fold_rule_reasons(union_rows, (built or {}).get("fold_of_log") if built else None, (built or {}).get("n_log_fold_pairs") if built else None)
    l2_fold = {r["log"]: int(r["fold"]) for r in l2_rows}
    real = [r for r in union_rows if not S.is_ss(r)]
    moved = sorted({(r["log"], int(r["fold"]), l2_fold.get(r["log"])) for r in real if l2_fold.get(r["log"]) != int(r["fold"])})
    if moved:
        reasons.append(f"CTRL-FOLDMAP: {len(moved)} real log(s) are not in the fold Level 2 sealed (first {moved[:2]})")
    exp = S.expected_fold_of_log(union_rows)
    shared = sorted({r["log"] for r in union_rows if S.is_ss(r)} & set(l2_fold))
    new = sorted({r["log"] for r in union_rows if S.is_ss(r)} - set(l2_fold))
    return {"pass": not reasons, "reasons": reasons, "n_logs": len(exp), "n_real_logs": len(l2_fold), "n_shared_logs_inherited": len(shared), "n_new_logs": len(new)}


def ctrl_oofreal(meta: dict, l2_tokens_sha256: str) -> dict:
    ok = meta.get("tokens_sha256") == l2_tokens_sha256
    return {"pass": bool(ok), "oof_n": meta.get("n"), "tokens_sha256": meta.get("tokens_sha256"), "l2_tokens_sha256": l2_tokens_sha256}


def ctrl_leak_ss(union_rows, navtest_logs, navtest_tokens=()) -> dict:
    ss = [r for r in union_rows if S.is_ss(r)]
    real = [r for r in union_rows if not S.is_ss(r)]
    bad_logs = sorted({r["log"] for r in ss} & set(navtest_logs))
    bad_tok = sorted(({r["token"] for r in ss} & {r["token"] for r in real}) | ({r["token"] for r in union_rows} & set(navtest_tokens)))
    return {"pass": not bad_logs and not bad_tok, "n_ss_logs": len({r["log"] for r in ss}), "navtest_logs_shared": bad_logs[:5], "tokens_shared": bad_tok[:5]}


def ctrl_real_only(rows) -> dict:
    n = sum(S.is_ss(r) for r in rows)
    return {"pass": n == 0, "n_simscale_rows": n, "n_rows": len(rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("union")
    u.add_argument("--union", required=True)
    u.add_argument("--l2-index", required=True)
    f = sub.add_parser("foldmap")
    f.add_argument("--union", required=True)
    f.add_argument("--l2-index", required=True)
    f.add_argument("--built", default=None)
    o = sub.add_parser("oofreal")
    o.add_argument("--meta", required=True, help="the SSPOOL run's OOF oof_meta.json")
    o.add_argument("--l2-meta", default=None, help="Level 2's (or the L2p) oof_meta.json")
    o.add_argument("--l2-tokens-sha256", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "oofreal":
        want = a.l2_tokens_sha256 or json.load(open(a.l2_meta))["tokens_sha256"]
        r = ctrl_oofreal(json.load(open(a.meta)), want)
    elif a.cmd == "union":
        r = ctrl_union(a.union, a.l2_index)
    else:
        r = ctrl_foldmap(S.read_index(a.union), S.read_index(a.l2_index), json.load(open(a.built)) if a.built else None)
    print("ZZSSP_CTRL", a.cmd, json.dumps(r))
    return 0 if r["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
