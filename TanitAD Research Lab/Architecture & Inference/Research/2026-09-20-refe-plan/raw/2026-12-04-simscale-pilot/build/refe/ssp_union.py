#!/usr/bin/env python3
"""Build and seal `index_ss.csv`, the SSPOOL union index (PREREG_SSPOOL.md section 2.1): Level 2's 7,760 real rows BYTE-identical, then one row per labelled SimScale scene (`ss_merge.py`'s
index_l2_ss.csv, reduced to Level 2's nine columns, src = simscale).  CPU, no torch.

    python ssp_union.py --l2-index index_l2.csv --ss-index index_l2_ss.csv --out <dir> [--check-files]
    python ssp_union.py --ss-only-from index_ss.csv --out index_ss_only.csv           (the SimScale rows alone: CTRL-REPRO-SS reads their first 300 sorted tokens)

It never fixes anything: a SimScale row whose fold is not section 2.2's rule, a duplicate token, or a row whose src is not simscale REFUSES the build (CTRL-UNION / CTRL-FOLDMAP are run on the
result and written beside it).  Writes <dir>/index_ss.csv, <dir>/index_ss.sha256, <dir>/union_report.json.  The SimScale rows' `file` / `sha256` are those of the merged npz parts (verified to exist
when --check-files is given).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_common as S  # noqa: E402
import ssp_controls as K  # noqa: E402

COLS = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"]
NL = "\n"


def build_union(l2_index, ss_index, out_dir, check_files: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lb = [x for x in Path(l2_index).read_bytes().replace(b"\r\n", b"\n").split(b"\n") if x]
    header, real_lines = lb[0], lb[1:]
    if header.decode().split(",") != COLS:
        raise SystemExit(f"REFUSED: index_l2's header is {header.decode()!r}, not {','.join(COLS)}")
    ss_rows = S.read_index(ss_index)
    for r in ss_rows:
        if not S.is_ss(r):
            raise SystemExit(f"REFUSED: {ss_index}: row {r.get('token')} has src {r.get('src')!r}, not {S.SIMSCALE!r}")
    if check_files:
        miss = sorted({r["file"] for r in ss_rows if not Path(r["file"]).is_file()})
        if miss:
            raise SystemExit(f"REFUSED: {len(miss)} SimScale part file(s) do not exist (first {miss[:2]})")
    ss_rows.sort(key=lambda r: (r["log"], r["token"]))
    path = out / "index_ss.csv"
    with open(path, "wb") as fh:
        fh.write(header + b"\n")
        for ln in real_lines:
            fh.write(ln + b"\n")
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator=NL)
        for r in ss_rows:
            w.writerow([r[c] for c in COLS])
    union_rows = S.read_index(path)
    l2_rows = S.read_index(l2_index)
    cu = K.ctrl_union(path, l2_index)
    cf = K.ctrl_foldmap(union_rows, l2_rows)
    rep = {"n_real_rows": len(real_lines), "n_simscale_rows": len(ss_rows), "n_rows": len(union_rows), "n_logs": len({r["log"] for r in union_rows}), "n_simscale_base_logs": len({r["log"] for r in ss_rows}),
           "fold_tokens": {str(f): sum(int(r["fold"]) == f for r in union_rows) for f in range(5)}, "ctrl_union": cu, "ctrl_foldmap": cf, "index_ss_sha256": S.sha256_file(path),
           "index_l2_sha256": S.sha256_file(l2_index), "evidence": "MEASURED (this build)"}
    (out / "union_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if not (cu["pass"] and cf["pass"]):
        raise SystemExit("REFUSED: the union index fails its controls: " + " | ".join((cu["reasons"] + cf["reasons"])[:4]))
    (out / "index_ss.sha256").write_text(f"{rep['index_ss_sha256']} *index_ss.csv\n", encoding="utf-8")
    return rep


def ss_only_index(union_index, out_path) -> int:
    """The SimScale rows of a union index as an index of their own (CTRL-REPRO-SS: `l2_repro.py --index <this> --n-tokens 300` reads the first 300 sorted SimScale tokens against the pod-dumped logits).  -> n rows."""
    rows = [r for r in S.read_index(union_index) if S.is_ss(r)]
    if not rows:
        raise SystemExit(f"REFUSED: {union_index} holds no SimScale row")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator=NL)
        w.writerow(COLS)
        for r in rows:
            w.writerow([r[c] for c in COLS])
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l2-index", default=None)
    ap.add_argument("--ss-index", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-files", action="store_true")
    ap.add_argument("--ss-only-from", default=None, help="instead of building: write the SimScale rows of this union index to --out (CTRL-REPRO-SS)")
    a = ap.parse_args(argv)
    if a.ss_only_from:
        print("ZZSSP_SSONLY_OK", ss_only_index(a.ss_only_from, a.out))
        return 0
    if not (a.l2_index and a.ss_index):
        ap.error("--l2-index and --ss-index are required to build")
    rep = build_union(a.l2_index, a.ss_index, a.out, a.check_files)
    print("ZZSSP_UNION_OK", json.dumps({k: rep[k] for k in ("n_real_rows", "n_simscale_rows", "n_logs", "index_ss_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
