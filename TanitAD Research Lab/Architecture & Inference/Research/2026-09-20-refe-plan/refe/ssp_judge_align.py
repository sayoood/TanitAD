#!/usr/bin/env python3
"""CTRL-JUDGE-ALIGN (MM 2026-12-06, AMENDMENT_1_SSPOOL section 1.3: "the judge never reads a metadata-route label").  CPU, no numpy.

    python ssp_judge_align.py --judge index_l2_pod.csv --train index_l2p_pod.csv [--judge-table-sha 874263af...] [--out report.json]

OOF and CV (l2_cv.py reads its labels from --index) must read the DB-route pod index; the L2p arm TRAINS on index_l2md's pod index.  PASS iff
  1. same row count, and row for row equal on token, log, split, src, fold, oos, frames (the two indexes score the SAME tokens with the SAME frames, in the same order);
  2. every judge row's sha256 == --judge-table-sha (the DB-route compact table, labels7760.npz) and, where the file exists here, its actual sha256 too;
  3. the judge's table sha256 != the training index's table sha256 (a judge index that IS the training index is RED);
  4. neither index carries a SimScale row.
Prints ZZJUDGE_ALIGN_OK / ZZJUDGE_ALIGN_FAIL; rc 0 / 3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_common as S  # noqa: E402

JUDGE_TABLE_SHA = "874263af2b8bdd61813a8b4afed03a20c4c338592510e9a5cd3edf54ed80008a"   # labels7760.npz, Level 3's pod table of index_l2 (02_HANDOFF.md, 06_make_full.log)
SAME = ("token", "log", "split", "src", "fold", "oos", "frames")


def judge_align(judge, train, judge_table_sha=JUDGE_TABLE_SHA, hash_files=True) -> dict:
    J, T = S.read_index(judge), S.read_index(train)
    fails = []
    if len(J) != len(T):
        fails.append(f"row counts differ: judge {len(J)} != train {len(T)}")
    else:
        for k in SAME:
            bad = [i for i in range(len(J)) if J[i][k] != T[i][k]]
            if bad:
                fails.append(f"column {k} differs in {len(bad)} row(s) (first {bad[:3]})")
    js = {r["sha256"] for r in J}
    ts = {r["sha256"] for r in T}
    if js != {judge_table_sha}:
        fails.append(f"judge sha256 column {sorted(x[:16] for x in js)} != the DB-route table {judge_table_sha[:16]}")
    if js & ts:
        fails.append("the judge index and the training index share a table sha256 (the judge would read training labels)")
    nh = 0
    if hash_files:
        for f in sorted({r["file"] for r in J}):
            if os.path.isfile(f):
                nh += 1
                got = S.sha256_file(f)
                if got != judge_table_sha:
                    fails.append(f"judge table {f}: sha256 {got[:16]} != {judge_table_sha[:16]}")
            else:
                fails.append(f"judge table {f} does not exist")
    nss = sum(S.is_ss(r) for r in J) + sum(S.is_ss(r) for r in T)
    if nss:
        fails.append(f"{nss} SimScale row(s) in the judge / train index")
    return {"ctrl": "CTRL-JUDGE-ALIGN", "judge_index_sha256": S.sha256_file(judge), "train_index_sha256": S.sha256_file(train), "n": len(J), "judge_tables_hashed": nh,
            "fails": fails, "pass": not fails}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--judge-table-sha", default=JUDGE_TABLE_SHA)
    ap.add_argument("--skip-file-sha", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = judge_align(a.judge, a.train, a.judge_table_sha, not a.skip_file_sha)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(("ZZJUDGE_ALIGN_OK " if r["pass"] else "ZZJUDGE_ALIGN_FAIL ") + json.dumps({"n": r["n"], "fails": r["fails"][:4]}))
    return 0 if r["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
