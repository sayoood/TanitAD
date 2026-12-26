#!/usr/bin/env python3
"""Stage the SSPOOL pools for the pod (MM 2026-12-06, AMENDMENT_1_SSPOOL).  CPU, numpy only.  Writes, never deletes.

    python ssp_stage_pod.py --l2 index_l2.csv --l2md index_l2md.csv --union index_ss.csv --out <dir> [--pod-root /workspace/refe]

The pod trainer reads pools through l2_common.Pool UNCHANGED, from COMPACT tables (the Level 3 pattern, `08_make_table.py`): one uncompressed .npz holding only
token, props, logits, pick, tr_nc..tr_ddc, tr_pdms in their EXACT source dtypes.  This writes
    <out>/labels7760md.npz      the 7,760 real rows of index_l2md (metadata-route training labels)
    <out>/labels_ss.npz         the SimScale rows of index_ss
    <out>/index_l2p_pod.csv     index_l2md, row for row: file/sha256 -> <pod-root>/ssp/labels7760md.npz, real frames -> <pod-root>/frames/<log>/<CAM>/<name>
    <out>/index_ss_pod.csv      index_ss, row for row: the real rows BYTE-IDENTICAL to index_l2p_pod's lines, the SimScale rows -> <pod-root>/ssp/labels_ss.npz (frames unchanged: already pod paths)
    <out>/index_judge_pod.csv   index_l2 (DB route), row for row: file/sha256 -> <pod-root>/labels/labels7760.npz (Level 3's pod table, sha256 874263af...), frames as above;
                                OOF and CV read THIS (AMENDMENT_1 section 1.3); it must reproduce Level 3's index_l3_pod.csv up to line endings
    <out>/stage_report.json     sizes, sha256, and CTRL-STAGE-CONTENT
CTRL-STAGE-CONTENT (can FAIL): Pool(dev index) and Pool(the staged index with the tables at their LOCAL paths) give bit-identical props, logits, pick and the seven label arrays, for both pools.
The judge table itself is not rebuilt: labels7760.npz is already on the pod; ssp_judge_align.py checks the judge index against the training index there.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import ssp_common as S  # noqa: E402

COLS = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"]
KEYS = ["token", "props", "logits", "pick"] + list(C.ROW_LABELS) + ["tr_pdms"]
BS = chr(92)


def make_table(rows, path: Path) -> dict:
    """Compact table of `rows` (index order kept), EXACT source dtypes; every source npz is sha-verified against the index first."""
    n = len(rows)
    arr, dt, byfile = {}, {}, {}
    for i, r in enumerate(rows):
        byfile.setdefault(r["file"], []).append(i)
    for f, ii in byfile.items():
        if S.sha256_file(f) != rows[ii[0]]["sha256"]:
            raise SystemExit(f"REFUSED: {f}: sha256 differs from the index")
        z = np.load(f, allow_pickle=False)
        tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
        sel = np.array([tk[rows[i]["token"]] for i in ii])
        for k in KEYS:
            a = z[k]
            if k not in arr:
                dt[k] = str(a.dtype)
                arr[k] = np.zeros((n,) + a.shape[1:], a.dtype)
            if str(a.dtype) != dt[k]:
                raise SystemExit(f"REFUSED: {f}: {k} dtype {a.dtype} != {dt[k]}")
            arr[k][np.array(ii)] = a[sel]
        del z
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arr)
    return {"file": str(path), "n": n, "bytes": path.stat().st_size, "sha256": S.sha256_file(path), "dtypes": dt}


def pod_frames(frames: str, pod_root: str) -> str:
    return "|".join(pod_root + "/frames/" + "/".join(p.replace(BS, "/").split("/")[-3:]) for p in frames.split("|"))


def write_index(rows, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLS)
        for r in rows:
            w.writerow([r[c] for c in COLS])


def pool_arrays(index_csv) -> dict:
    p = C.Pool(str(index_csv), verify_sha=True)
    out = {"token": p.token, "props": p.props, "logits": p.logits, "pick": p.pick}
    out.update({k: v for k, v in p.lab.items()})
    return out


def content_equal(dev_index, staged_local_index) -> dict:
    a, b = pool_arrays(dev_index), pool_arrays(staged_local_index)
    diff = [k for k in a if not (a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]))]
    return {"n": int(len(a["token"])), "keys": sorted(a), "differ": diff, "pass": not diff}


JUDGE_TABLE_SHA = "874263af2b8bdd61813a8b4afed03a20c4c338592510e9a5cd3edf54ed80008a"


def stage(l2, l2md, union, out, pod_root="/workspace/refe", regress=None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    md = S.read_index(l2md)
    un = S.read_index(union)
    if any(S.is_ss(r) for r in md):
        raise SystemExit("REFUSED: index_l2md carries a SimScale row")
    real_u, ss_u = S.split_rows(un)
    if [tuple(r[c] for c in COLS) for r in real_u] != [tuple(r[c] for c in COLS) for r in md]:
        raise SystemExit("REFUSED: the union's real rows are not index_l2md's rows (CTRL-UNION is upstream; refusing to stage a union built on another real index)")
    if not ss_u:
        raise SystemExit("REFUSED: the union holds no SimScale row")
    t_real = make_table(md, out / "labels7760md.npz")
    t_ss = make_table(ss_u, out / "labels_ss.npz")
    if regress == "perturb_table":                                   # TEST hook: one logit changes after the table is written -> CTRL-STAGE-CONTENT must go RED
        z = dict(np.load(out / "labels_ss.npz"))
        z["logits"][0, 0, 0] += 1e-3
        np.savez(out / "labels_ss.npz", **z)
        t_ss["sha256"] = S.sha256_file(out / "labels_ss.npz")
    pr, ps = f"{pod_root}/ssp/labels7760md.npz", f"{pod_root}/ssp/labels_ss.npz"
    pod_real = [dict(r, file=pr, sha256=t_real["sha256"], frames=pod_frames(r["frames"], pod_root)) for r in md]
    by_tok = {r["token"]: r for r in pod_real}
    pod_union = [by_tok[r["token"]] if not S.is_ss(r) else dict(r, file=ps, sha256=t_ss["sha256"]) for r in un]
    write_index(pod_real, out / "index_l2p_pod.csv")
    write_index(pod_union, out / "index_ss_pod.csv")
    db = S.read_index(l2)
    if [r["token"] for r in db] != [r["token"] for r in md]:
        raise SystemExit("REFUSED: index_l2 and index_l2md do not list the same tokens in the same order")
    write_index([dict(r, file=f"{pod_root}/labels/labels7760.npz", sha256=JUDGE_TABLE_SHA, frames=pod_frames(r["frames"], pod_root)) for r in db], out / "index_judge_pod.csv")
    # local mirrors (tables at their local paths, frames as on the dev box) for the content control only
    loc_real = [dict(r, file=str(out / "labels7760md.npz"), sha256=t_real["sha256"]) for r in md]
    loc_ss = [dict(r, file=str(out / "labels_ss.npz"), sha256=t_ss["sha256"]) for r in ss_u]
    write_index(loc_real, out / "local_l2p.csv")
    write_index(loc_ss, out / "local_ss.csv")
    write_index(ss_u, out / "dev_ss_only.csv")
    c_real = content_equal(l2md, out / "local_l2p.csv")
    c_ss = content_equal(out / "dev_ss_only.csv", out / "local_ss.csv")
    union_r = S.union_reasons(out / "index_ss_pod.csv", out / "index_l2p_pod.csv")
    rep = {"tables": {"real": t_real, "simscale": t_ss}, "pod_root": pod_root,
           "index_judge_pod_sha256": S.sha256_file(out / "index_judge_pod.csv"), "index_l2p_pod_sha256": S.sha256_file(out / "index_l2p_pod.csv"), "index_ss_pod_sha256": S.sha256_file(out / "index_ss_pod.csv"),
           "n_real": len(md), "n_simscale": len(ss_u), "l2md_sha256": S.sha256_file(l2md), "union_sha256": S.sha256_file(union),
           "ctrl_stage_content": {"real": c_real, "simscale": c_ss, "pass": c_real["pass"] and c_ss["pass"]},
           "ctrl_union_pod": {"reasons": union_r, "pass": not union_r}, "evidence": "MEASURED (this build)"}
    rep["pass"] = rep["ctrl_stage_content"]["pass"] and rep["ctrl_union_pod"]["pass"]
    (out / "stage_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True)
    ap.add_argument("--l2md", required=True)
    ap.add_argument("--union", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pod-root", default="/workspace/refe")
    a = ap.parse_args(argv)
    rep = stage(a.l2, a.l2md, a.union, a.out, a.pod_root)
    print(("ZZSTAGE_OK " if rep["pass"] else "ZZSTAGE_FAIL ") + json.dumps({k: rep[k] for k in ("n_real", "n_simscale", "index_l2p_pod_sha256", "index_ss_pod_sha256")}))
    return 0 if rep["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
