#!/usr/bin/env python3
"""SSPOOL (PREREG_SSPOOL.md, sha256 67f8a7d7...): shared pure helpers.  Imports Level 2's machinery, edits none of it.  CPU, numpy, no torch.

  expected_fold_of_log   the card's fold rule (section 2.2): the real logs keep Level 2's sealed fold (= cv_folds over the real logs), a SimScale row of a base log that is already
                         a real log INHERITS that fold, the other base logs take cv_folds over THEMSELVES only.
  fold_rule_reasons      the pure check of an index (and optionally the trainer's built record) against that rule -- the one the gate's G-DVB, CTRL-FOLDMAP and the pod pre-check all call
  assert_real_only       the train-only rule: no row with src == simscale may ever reach an OOF / CV / navtest read
  union_reasons          CTRL-UNION on raw index lines: the real rows are byte-identical to index_l2.csv, every other row is src == simscale, no duplicate token
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402,F401  (puts the parent machinery on sys.path)
import safehead_data as D  # noqa: E402

SIMSCALE = "simscale"
N_FOLDS = 5
POD_DEVICE_SUBSTR = "A5000"                      # the card (R5, section 3): the shared pod A5000.  UNVERIFIED: the exact torch device-name string; a substring is matched
L2_INDEX_SHA_PREFIX = "55b07a8e"                 # card section 2.1: the sealed index_l2.csv
STATE_FORMAT = "ssp-state/1"
FORMAT = "ssp/1"


def sha256_file(p, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_index(path) -> list:
    import csv
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def is_ss(row) -> bool:
    return row.get("src") == SIMSCALE


def split_rows(rows) -> tuple:
    return [r for r in rows if not is_ss(r)], [r for r in rows if is_ss(r)]


def expected_fold_of_log(rows, n_folds: int = N_FOLDS) -> dict:
    """The card's section 2.2 rule over an index's rows (a real-only index degenerates to Level 2's rule: cv_folds over its logs)."""
    real, ss = split_rows(rows)
    real_logs = sorted({r["log"] for r in real})
    new_logs = sorted({r["log"] for r in ss} - set(real_logs))
    out = dict(D.cv_folds(real_logs, n_folds)) if real_logs else {}
    if new_logs:
        out.update(D.cv_folds(new_logs, n_folds))
    return out


def fold_rule_reasons(rows, built_fold_of_log=None, built_pairs=None) -> list:
    """PURE.  `rows` = the index's dict rows (token, log, fold, src).  Judges (a) every row's `fold` column against the rule, (b) a log never in two folds, (c) optionally the trainer's built
    `fold_of_log` and its distinct (log, fold) pair count.  -> reasons ([] = the rule holds)."""
    exp = expected_fold_of_log(rows)
    out = []
    bad = sorted({(r["log"], int(r["fold"])) for r in rows if int(r["fold"]) != exp[r["log"]]})
    if bad:
        out.append(f"fold rule: {len(bad)} (log, fold) pair(s) in the index differ from section 2.2 (first {bad[:2]}; expected fold {[exp[b[0]] for b in bad[:2]]})")
    by_log: dict = {}
    for r in rows:
        by_log.setdefault(r["log"], set()).add(int(r["fold"]))
    multi = sorted(lg for lg, s in by_log.items() if len(s) > 1)
    if multi:
        out.append(f"fold rule: {len(multi)} log(s) have rows in more than one fold (first {multi[:2]}): a held-out fold would share a log with its own training rows")
    if built_fold_of_log is not None and {k: int(v) for k, v in built_fold_of_log.items()} != exp:
        wrong = sorted(k for k in set(exp) | set(built_fold_of_log) if int((built_fold_of_log or {}).get(k, -1)) != exp.get(k, -2))
        out.append(f"fold rule: the trainer's built fold_of_log differs from section 2.2 on {len(wrong)} log(s) (first {wrong[:2]})")
    if built_pairs is not None and int(built_pairs) != len(by_log):
        out.append(f"fold rule: the trainer built {built_pairs} distinct (log, fold) pairs for {len(by_log)} logs (a log is in two folds)")
    return out


def assert_real_only(rows, who: str) -> None:
    n = sum(is_ss(r) for r in rows)
    if n:
        raise SystemExit(f"REFUSED: {who}: the index carries {n} row(s) with src == {SIMSCALE!r}; SimScale rows only ever TRAIN (card section 2.3): OOF, CV and every read use the real tokens only")


def pool_tokens_sha(rows) -> str:
    """== oof_meta.json tokens_sha256 of l2_train.oof_arrays for this index (the pool's canonical (log, token) order)."""
    order = sorted(rows, key=lambda r: (r["log"], r["token"]))
    return sha256_bytes("\n".join(r["token"] for r in order).encode())


def union_reasons(union_path, l2_path) -> list:
    """CTRL-UNION on raw text lines: header equal over Level 2's columns; every Level 2 data line appears BYTE-IDENTICAL in the union (as a multiset); every remaining line is src == simscale; no duplicate token."""
    import csv
    import io
    out = []
    ub = Path(union_path).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    lb = Path(l2_path).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    ub = [x for x in ub if x != b""]
    lb = [x for x in lb if x != b""]
    uh, ul = ub[0], ub[1:]
    lh, ll = lb[0], lb[1:]
    ucols, lcols = uh.decode().split(","), lh.decode().split(",")
    if ucols[:len(lcols)] != lcols:
        out.append(f"CTRL-UNION: the union's header {ucols[:len(lcols)]} does not start with index_l2's {lcols}")
    if len(ucols) == len(lcols) and uh != lh:
        out.append("CTRL-UNION: the union's header line differs from index_l2's")
    from collections import Counter
    cu, cl = Counter(ul), Counter(ll)
    missing = cl - cu
    if missing:
        out.append(f"CTRL-UNION: {sum(missing.values())} of index_l2's {len(ll)} real row(s) are not byte-identical in the union (first {next(iter(missing))[:90]!r})")
    rest = list((cu - cl).elements())
    toks = set()
    for ln in rest:
        row = next(csv.DictReader(io.StringIO(uh.decode() + "\n" + ln.decode())))
        if not is_ss(row):
            out.append(f"CTRL-UNION: a non-real row has src {row.get('src')!r}, not {SIMSCALE!r} (token {row.get('token')})")
            break
    allrows = list(csv.DictReader(io.StringIO("\n".join([uh.decode()] + [x.decode() for x in ul]))))
    toks = [r["token"] for r in allrows]
    if len(set(toks)) != len(toks):
        out.append(f"CTRL-UNION: {len(toks) - len(set(toks))} duplicate token(s) in the union")
    return out
