#!/usr/bin/env python3
"""SSPOOL pod index pre-check (MM resolution Q7; the form of Level 3's pre_check.py).  Runs ON THE POD before step 0, CPU, numpy-free.

    python ssp_pod_check.py --pod-index <index_ss_pod.csv> --dev-index <index_ss.csv (the sealed dev-box union)> [--l2p-pod-index <index_l2p_pod.csv>] [--out report.json]
    python ssp_pod_check.py --pod-index <index_l2p_pod.csv> --dev-index <index_l2.csv>                    (the L2p pool: Level 2's real index)

Asserts, every failure printed and exit 3 (PASS = exit 0, the line `PRE PASS`):
  1. the pod index has the dev-box index's rows ROW FOR ROW: token, log, split, src, fold, oos equal (order included)
  2. `frames`: four paths per row; each pod path ends with the dev-box path's last N components (N = 3 for a real row `<log>/<CAM>/<name>`, 2 for a SimScale row `<scene>/<CAM>.jpg`) -- only the root differs --
     and EVERY frame file exists
  3. `file` / `sha256`: every distinct data file named by the pod index exists and hashes to the recorded sha256 (a file never changes after sealing); rows of one file carry one sha
  4. the fold rule of section 2.2 holds on the pod index (a real-only index degenerates to Level 2's cv_folds over its logs)
  5. a union pool's real rows are BYTE-identical to the L2p pod index's rows (--l2p-pod-index): SS and L2p train on the same real rows; every other row is src == simscale; no duplicate token
  6. both index sha256 are RECORDED in the report (the pod index is sealed by its own sha256; the token's data manifest binds it)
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

KEYS = ("token", "log", "split", "src", "fold", "oos")


def tail(p: str, n: int) -> str:
    return "/".join(str(p).replace("\\", "/").split("/")[-n:])


def pod_check(pod_index, dev_index, l2p_pod_index=None, tail_real: int = 3, tail_ss: int = 2, check_frames: bool = True, check_file_sha: bool = True) -> dict:
    fails = []
    P, Dv = S.read_index(pod_index), S.read_index(dev_index)
    rep = {"pod_index_sha256": S.sha256_file(pod_index), "dev_index_sha256": S.sha256_file(dev_index), "n_pod_rows": len(P), "n_dev_rows": len(Dv),
           "n_simscale_rows": sum(S.is_ss(r) for r in P)}
    if len(P) != len(Dv):
        fails.append(f"row counts differ: pod {len(P)} != dev-box {len(Dv)}")
    else:
        for k in KEYS:
            bad = [i for i in range(len(P)) if P[i][k] != Dv[i][k]]
            if bad:
                fails.append(f"column {k} differs from the dev-box index in {len(bad)} row(s) (first {bad[:3]})")
        badt = []
        for i in range(len(P)):
            n = tail_ss if S.is_ss(Dv[i]) else tail_real
            pf, df = P[i]["frames"].split("|"), Dv[i]["frames"].split("|")
            if len(pf) != len(df) or any(tail(a, n) != tail(b, n) for a, b in zip(pf, df)):
                badt.append(i)
        if badt:
            fails.append(f"`frames` differs from the dev-box index by more than the root in {len(badt)} row(s) (first {badt[:3]})")
    nf, miss = 0, []
    if check_frames:
        for r in P:
            for f in r["frames"].split("|"):
                nf += 1
                if not os.path.isfile(f):
                    miss.append(f)
        if miss:
            fails.append(f"{len(miss)} of {nf} frame files do not exist (first {miss[:2]})")
    rep.update({"n_frames": nf, "n_frames_missing": len(miss)})
    by_file: dict = {}
    for r in P:
        by_file.setdefault(r["file"], set()).add(r["sha256"])
    multi = sorted(f for f, s in by_file.items() if len(s) > 1)
    if multi:
        fails.append(f"{len(multi)} data file(s) carry more than one sha256 in the index (first {multi[:2]})")
    nsha = 0
    for f, shas in sorted(by_file.items()):
        if not os.path.isfile(f):
            fails.append(f"data file {f} does not exist")
        elif check_file_sha:
            nsha += 1
            got = S.sha256_file(f)
            if got not in shas:
                fails.append(f"data file {f}: sha256 {got[:16]}... != the recorded {sorted(shas)[0][:16]}...")
    rep["n_data_files"] = len(by_file)
    rep["n_data_files_hashed"] = nsha
    fr = S.fold_rule_reasons(P)
    fails += ["pod index " + x for x in fr]
    if l2p_pod_index:
        fails += ["pod index vs L2p pod index: " + x for x in S.union_reasons(pod_index, l2p_pod_index)]
        rep["l2p_pod_index_sha256"] = S.sha256_file(l2p_pod_index)
    if len({r["token"] for r in P}) != len(P):
        fails.append("duplicate tokens in the pod index")
    rep["fails"] = fails
    rep["pass"] = not fails
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod-index", required=True)
    ap.add_argument("--dev-index", required=True)
    ap.add_argument("--l2p-pod-index", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tail-real", type=int, default=3)
    ap.add_argument("--tail-ss", type=int, default=2)
    ap.add_argument("--skip-file-sha", action="store_true")
    a = ap.parse_args(argv)
    rep = pod_check(a.pod_index, a.dev_index, a.l2p_pod_index, a.tail_real, a.tail_ss, True, not a.skip_file_sha)
    print("rows", rep["n_pod_rows"], rep["n_dev_rows"], "frames", rep["n_frames"], "missing", rep["n_frames_missing"], "data files", rep["n_data_files"])
    print("pod index sha256", rep["pod_index_sha256"], "| dev-box index sha256", rep["dev_index_sha256"])
    print("PRE", "PASS" if rep["pass"] else "FAIL")
    for f in rep["fails"]:
        print("FAIL:", f)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0 if rep["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
