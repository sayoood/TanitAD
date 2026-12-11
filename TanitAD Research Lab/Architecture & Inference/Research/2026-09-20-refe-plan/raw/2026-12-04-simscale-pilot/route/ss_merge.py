#!/usr/bin/env python3
"""ss_merge.py -- join the dump parts (ss_dump.py) and the label parts (ss_label.py props) into Level 2's pool format.  CPU, numpy only.

INPUT   <dump-dir>/part_*.npz   token, props [n,64,20,3], props8, logits [n,64,6], pick, s, ego, cmd
        <lab-dir>/lab_part_*.npz  token, tr_nc, tr_dac, tr_ddc, tr_ttc, tr_c, tr_ep, tr_pdms [n,64]
        ss_index.csv            (ss_index.py)
OUTPUT  <out-dir>/out/ss_<part>.npz   the DATA-SCALE `out` contract Level 2's Pool reads: token, props, logits, pick, tr_nc..tr_ddc, tr_pdms (+ props8, s, ego, cmd carried along)
        <out-dir>/index_l2_ss.csv     ss_index rows that survived (dump AND labels present), with `file` = the out npz path as `--file-root` will see it and `sha256` = its hash,
                                      so  l2_common.Pool(index_l2_ss.csv)  loads it UNCHANGED (and runs its CTRL-S check argmax agg32(logits) == pick)
        <out-dir>/merge_report.json   counts, exclusions by reason (no label / no dump / non-finite label), label distributions
A scene without labels or without a dump row is EXCLUDED AND COUNTED, never imputed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LAB = ("tr_nc", "tr_dac", "tr_ddc", "tr_ttc", "tr_c", "tr_ep", "tr_pdms")
DUMP = ("props", "props8", "logits", "pick", "s", "ego", "cmd")


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def merge(dump_glob, lab_dir, index_csv, out_dir, file_root=None):
    out = Path(out_dir)
    (out / "out").mkdir(parents=True, exist_ok=True)
    rows = {r["token"]: r for r in csv.DictReader(open(index_csv, newline="", encoding="utf-8"))}
    excl: dict = {"no dump row": 0, "no label row": 0, "non-finite label": 0, "token not in index": 0}
    keep_rows, dist = [], {k: [] for k in LAB}
    n_dump = 0
    for pf in sorted(glob.glob(dump_glob)):
        name = Path(pf).stem
        lf = Path(lab_dir) / f"lab_{name}.npz"
        z = np.load(pf, allow_pickle=False)
        dt = [str(t) for t in z["token"]]
        n_dump += len(dt)
        if not lf.is_file():
            excl["no label row"] += len(dt)
            continue
        lz = np.load(lf, allow_pickle=False)
        lt = {str(t): j for j, t in enumerate(lz["token"])}
        sel_d, sel_l = [], []
        for i, t in enumerate(dt):
            if t not in rows:
                excl["token not in index"] += 1
            elif t not in lt:
                excl["no label row"] += 1
            elif not all(np.isfinite(lz[k][lt[t]]).all() for k in LAB):
                excl["non-finite label"] += 1
            else:
                sel_d.append(i)
                sel_l.append(lt[t])
        if not sel_d:
            continue
        arrs = {"token": np.array([dt[i] for i in sel_d])}
        for k in DUMP:
            if k in z.files:
                arrs[k] = z[k][sel_d]
        for k in LAB:
            arrs[k] = lz[k][sel_l].astype(np.float32)
            dist[k].append(arrs[k])
        fp = out / "out" / f"ss_{name}.npz"
        tmp = fp.with_suffix(".tmp.npz")
        np.savez(tmp, **arrs)
        tmp.replace(fp)
        sha = sha256_file(fp)
        shown = (str(file_root).rstrip("/") + f"/out/{fp.name}") if file_root else str(fp).replace("\\", "/")
        for t in arrs["token"]:
            r = dict(rows[str(t)])
            r["file"], r["sha256"] = shown, sha
            keep_rows.append(r)
    keep_rows.sort(key=lambda r: (r["log"], r["token"]))
    cols = list(next(iter(rows.values())).keys())
    with open(out / "index_l2_ss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(keep_rows)
    rep = {"n_dump_rows": n_dump, "n_merged": len(keep_rows), "excluded": excl, "n_logs": len({r["log"] for r in keep_rows}),
           "label_dist": {k: {"mean": float(np.concatenate(v).mean()), "frac_zero": float((np.concatenate(v) == 0).mean()), "frac_one": float((np.concatenate(v) == 1).mean())} for k, v in dist.items() if v},
           "index_sha256": sha256_file(out / "index_l2_ss.csv")}
    (out / "merge_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump-glob", required=True)
    ap.add_argument("--lab-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--file-root", default=None, help="the directory the TRAINING machine will see <out-dir> as (written into the index `file` column)")
    a = ap.parse_args(argv)
    rep = merge(a.dump_glob, a.lab_dir, a.index, a.out_dir, a.file_root)
    print(json.dumps({k: rep[k] for k in ("n_dump_rows", "n_merged", "excluded", "n_logs")}))
    return 0 if rep["n_merged"] else 2


if __name__ == "__main__":
    sys.exit(main())
