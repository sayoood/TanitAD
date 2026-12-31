#!/usr/bin/env python3
"""Seal `index_l2` (PREREG_LEVEL2.md section 2).  CPU, reads small npz headers + file hashes + frame-file existence.  NEVER writes into the cache (F:/safehead_cache is READ-ONLY).

POOL = the DATA-SCALE cache tokens whose four camera frames are local:
    parent  F:/safehead_cache/index.csv       (2,272 tokens, 35 logs; frames F:/safehead_cache/frames/<log>/<CAM>/<token>.jpg, token-named, all four cameras)
  + x150    F:/safehead_cache/x150/index.csv  (9,541 tokens, 150 logs; frames only where the token is in the vdactrk frame index F:/vdactrk_meta/frame_index_564.json, root F:/vdactrk_frames)
A token is INCLUDED iff (a) its npz holds it with props [64,20,3], logits [64,6], pick and the seven tr_* arrays, (b) all four camera files exist, (c) its log is in the calibration table.
Everything else is EXCLUDED and counted by reason (the card: the sealed count IS the population, disclosed in the build report, never chosen after any number).
Refuses: a duplicate token, a log in both parent and x150, a source file whose sha256 differs from its own index row, a CTRL-LEAK problem (no sealed index is written then).
Folds: sorted log name, index mod 5 over the logs of the SEALED pool (safehead_data.cv_folds).  Out-of-sample stratum (descriptive only): logs in probe/reserve_sessions.json (P7 session reserve; INHERITED).

OUTPUT (in --out, a new directory):  index_l2.csv  (token,log,split,file,sha256,src,fold,oos,frames)   index_l2.json (the report)   index_l2.sha256
    python build_index_l2.py --out E:/Projects/TanitAD-artifacts/level2/run/index_l2 [every path flag below; the defaults are the real locations]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import numpy as np  # noqa: E402

D = C.D
NEED_KEYS = ("token", "props", "logits", "pick") + C.ROW_LABELS + ("tr_pdms",)


def npz_member_shape(zf: zipfile.ZipFile, key: str):
    """(shape, dtype) of an .npy member from its header only (no data read)."""
    with zf.open(key + ".npy") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, _, dt = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
    return tuple(shape), str(dt)


def row_checks(path: str, cache: dict):
    """-> (set of tokens in the file, None) or (None, problem).  Cached per file."""
    if path in cache:
        return cache[path]
    try:
        with zipfile.ZipFile(path) as zf:
            names = {n[:-4] for n in zf.namelist() if n.endswith(".npy")}
            miss = [k for k in NEED_KEYS if k not in names]
            if miss:
                cache[path] = (None, f"missing arrays {miss}")
                return cache[path]
            n = npz_member_shape(zf, "token")[0][0]
            bad = []
            for k, want in (("props", (n, 64, 20, 3)), ("logits", (n, 64, 6)), ("pick", (n,))) + tuple((k, (n, 64)) for k in C.ROW_LABELS + ("tr_pdms",)):
                if npz_member_shape(zf, k)[0] != want:
                    bad.append(f"{k} {npz_member_shape(zf, k)[0]} != {want}")
            if bad:
                cache[path] = (None, "; ".join(bad))
                return cache[path]
        z = np.load(path, allow_pickle=False)
        cache[path] = ({str(t): i for i, t in enumerate(z["token"].astype(str))}, None)
    except Exception as e:                                               # noqa: BLE001
        cache[path] = (None, f"unreadable: {type(e).__name__}: {e}")
    return cache[path]


class DbFrames:
    """token -> the four camera files, from the log's LOCAL nuPlan DB: for each camera the `image` row nearest in time to the token's lidar_pc timestamp, refused beyond 120 ms
    (sh_lib.frame_names == planner.FrameResolver.resolve; the rule the data agent used to fetch the parent frames).  Returns file BASENAMES per camera."""

    def __init__(self, root, cams, max_dt_ms=120.0):
        self.root, self.cams, self.max_dt, self.c = root, tuple(cams), float(max_dt_ms), {}

    def path(self, log):
        for sub in ("", "trainval", "test", "mini"):
            p = os.path.join(self.root, sub, f"{log}.db")
            if os.path.exists(p):
                return p
        return None

    def names(self, log, token):
        import sqlite3
        if log not in self.c:
            p = self.path(log)
            if p is None:
                self.c[log] = None
            else:
                con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
                try:
                    ts = dict(con.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
                    cam = {}
                    for ch in self.cams:
                        row = con.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()
                        rs = con.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (row[0],)).fetchall() if row else []
                        cam[ch] = (np.array([r[0] for r in rs], np.int64), [r[1] for r in rs])
                finally:
                    con.close()
                self.c[log] = (ts, cam)
        if self.c[log] is None:
            return None
        ts, cam = self.c[log]
        if token not in ts:
            return None
        t0, out = ts[token], []
        for ch in self.cams:
            a, nm = cam[ch]
            if a.size == 0:
                return None
            j = int(np.argmin(np.abs(a - t0)))
            if abs(int(a[j]) - t0) / 1000.0 > self.max_dt:
                return None
            out.append(os.path.basename(nm[j].replace("\\", "/")))
        return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a NEW directory (never inside the cache)")
    ap.add_argument("--parent-index", default="F:/safehead_cache/index.csv")
    ap.add_argument("--x150-index", default="F:/safehead_cache/x150/index.csv")
    ap.add_argument("--parent-frames", default="F:/safehead_cache/frames")
    ap.add_argument("--frame-index", default="F:/vdactrk_meta/frame_index_564.json")
    ap.add_argument("--frame-root", default="F:/vdactrk_frames")
    ap.add_argument("--calib-table", default="F:/vdactrk_meta/calib_table_564.json")
    ap.add_argument("--reserve-json", default="E:/Projects/TanitAD-artifacts/level2/probe/reserve_sessions.json")
    ap.add_argument("--heldout-logs", default="E:/Projects/TanitAD-artifacts/level2/probe/sft_heldout_logs.txt")
    ap.add_argument("--navtest-dir", default="F:/safehead_cache/navtest", help="the 136 navtest <log>.npz files (names = navtest logs; their `token` arrays = navtest tokens)")
    ap.add_argument("--db-root", default="E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits", help="local nuPlan DBs (parent tokens that are not in the vdactrk frame index are mapped through them)")
    ap.add_argument("--cams", default=",".join(C.CAMS))
    ap.add_argument("--skip-sha", action="store_true", help="TEST ONLY: do not re-hash the source npz files")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    cams = tuple(a.cams.split(","))
    out = Path(a.out)
    for forbidden in ("F:/safehead_cache", "F:\\safehead_cache"):
        if os.path.normcase(str(out.resolve())).startswith(os.path.normcase(os.path.abspath(forbidden))):
            raise SystemExit(f"REFUSED: --out {out} is inside the read-only cache")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"REFUSED: --out {out} is not empty (a seal never writes over another)")
    srcs = {}
    for nm, p in (("parent", a.parent_index), ("x150", a.x150_index)):
        rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
        root = os.path.dirname(os.path.abspath(p)) + "/out/"
        for r in rows:
            r["_file"] = r["file"] if os.path.isabs(r["file"]) else root + r["file"]
            r["_src"] = nm
        srcs[nm] = rows
    allrows = srcs["parent"] + srcs["x150"]
    problems: list = []
    toks = [r["token"] for r in allrows]
    if len(set(toks)) != len(toks):
        problems.append(f"duplicate tokens across parent+x150: {len(toks) - len(set(toks))}")
    pl, xl = {r["log"] for r in srcs["parent"]}, {r["log"] for r in srcs["x150"]}
    if pl & xl:
        problems.append(f"{len(pl & xl)} log(s) in BOTH parent and x150 (first {sorted(pl & xl)[0]})")
    # source files: sha256 of each file against its own index row (the cache's own seal)
    files = sorted({r["_file"] for r in allrows})
    file_sha = {}
    for f in files:
        want = {r["sha256"] for r in allrows if r["_file"] == f}
        if len(want) != 1:
            problems.append(f"{f}: index rows disagree on sha256")
            continue
        if not os.path.isfile(f):
            problems.append(f"{f}: missing")
            continue
        file_sha[f] = next(iter(want)) if a.skip_sha else C.sha256_file(f)
        if not a.skip_sha and file_sha[f] != next(iter(want)):
            problems.append(f"{f}: sha256 {file_sha[f][:12]} != its own index row {next(iter(want))[:12]}")
    if problems:
        print(json.dumps({"problems": problems}, indent=1))
        raise SystemExit("REFUSED: " + " | ".join(problems[:3]))
    fi = json.load(open(a.frame_index, encoding="utf-8"))["logs"]
    calib = json.load(open(a.calib_table, encoding="utf-8"))["logs"]
    reserve = {x["log"] for s in json.load(open(a.reserve_json, encoding="utf-8"))["sessions"] for x in s["logs"]}
    chk: dict = {}
    dbf = DbFrames(a.db_root, cams)
    keep, excl = [], {}

    def drop(r, why):
        excl.setdefault(r["_src"], {}).setdefault(why, []).append(r["token"])

    for r in allrows:
        tk, prob = row_checks(r["_file"], chk)
        if prob:
            drop(r, "npz: " + prob)
            continue
        if r["token"] not in tk:
            drop(r, "token not in its npz")
            continue
        if r["log"] not in calib or any(c not in calib[r["log"]] for c in cams):
            drop(r, "log not in calibration table")
            continue
        rel = fi.get(r["log"], {}).get(r["token"])
        byc = {}
        if rel is not None:
            for q in rel:
                for c in cams:
                    if f"/{c}/" in q.replace("\\", "/"):
                        byc[c] = q.replace("\\", "/")
        if r["_src"] == "parent":
            # parent frames are named by IMAGE token (not the lidar_pc token): map via the vdactrk frame index (same naming, same files), else the log's local nuPlan DB.
            if set(byc) == set(cams):
                paths = [f"{a.parent_frames}/{byc[c]}" if os.path.isfile(f"{a.parent_frames}/{byc[c]}") else f"{a.frame_root}/{byc[c]}" for c in cams]
            else:
                nm = dbf.names(r["log"], r["token"])
                if nm is None:
                    drop(r, "parent token has no token->frame map (not in the vdactrk frame index; no local nuPlan DB or no frame within 120 ms)")
                    continue
                paths = [f"{a.parent_frames}/{r['log']}/{c}/{n}" for c, n in zip(cams, nm)]
        else:
            if rel is None:
                drop(r, "token not in the vdactrk frame index")
                continue
            if set(byc) != set(cams):
                drop(r, "frame index lacks a camera")
                continue
            paths = [f"{a.frame_root}/{byc[c]}" for c in cams]
        if not all(os.path.isfile(p) for p in paths):
            drop(r, "a camera file is missing on disk")
            continue
        keep.append({**r, "_frames": "|".join(paths)})
    if not keep:
        raise SystemExit("REFUSED: the sealed pool would be empty")
    logs = sorted({r["log"] for r in keep})
    fold_of = D.cv_folds(logs, C.N_FOLDS)
    if len(logs) < C.N_FOLDS:
        raise SystemExit(f"REFUSED: {len(logs)} logs < {C.N_FOLDS} folds")
    # CTRL-LEAK (DATA-SCALE 6): the pool is navtrain; no pool log/token is navtest; held-out split logs are SFT held-out logs; no train log is an SFT held-out log
    navtest_logs, navtest_tokens = [], []
    for f in sorted(Path(a.navtest_dir).glob("*.npz")):
        navtest_logs.append(f.stem)
        navtest_tokens += [str(t) for t in np.load(f, allow_pickle=False)["token"]]
    ho_logs = D.read_log_list(a.heldout_logs)
    cmin = {"log": np.array([r["log"] for r in keep]), "split": np.array([r["split"] for r in keep]), "token": np.array([r["token"] for r in keep])}
    leak = D.leak_problems(cmin, ho_logs, navtest_logs, navtest_tokens)
    rep = {"card": "PREREG_LEVEL2.md", "sealed_count": len(keep), "n_logs": len(logs),
           "by_source": {s: {"tokens": sum(r["_src"] == s for r in keep), "logs": len({r["log"] for r in keep if r["_src"] == s})} for s in ("parent", "x150")},
           "by_split": {s: sum(r["split"] == s for r in keep) for s in sorted({r["split"] for r in keep})},
           "excluded": {s: {why: len(t) for why, t in d.items()} for s, d in excl.items()},
           "excluded_total": sum(len(t) for d in excl.values() for t in d.values()),
           "fold_tokens": {str(f): sum(fold_of[r["log"]] == f for r in keep) for f in range(C.N_FOLDS)},
           "fold_logs": {str(f): sum(v == f for v in fold_of.values()) for f in range(C.N_FOLDS)},
           "oos_stratum": {"tokens": sum(r["log"] in reserve for r in keep), "logs": len({r["log"] for r in keep if r["log"] in reserve}), "rule": "log in P7 session reserve (INHERITED, reserve_sessions.json)"},
           "ctrl_leak": {"problems": leak, "navtest_logs": len(navtest_logs), "navtest_tokens": len(navtest_tokens), "pass": not leak},
           "inputs_sha256": {k: C.sha256_file(v) for k, v in (("parent_index", a.parent_index), ("x150_index", a.x150_index), ("frame_index", a.frame_index), ("calib_table", a.calib_table),
                                                             ("reserve_json", a.reserve_json), ("heldout_logs", a.heldout_logs))},
           "frames": "existence-checked (not hashed): parent = own frames, x150 = vdactrk frame index", "n_source_files": len(file_sha), "evidence": "MEASURED (this build)"}
    # CTRL-INDEX flavour: every parent row is either in the pool or excluded with a reason (nothing silently lost)
    kept_tok = {r["token"] for r in keep}
    ex_tok = {t for d in excl.values() for ts in d.values() for t in ts}
    rep["ctrl_index"] = {"parent_rows": len(srcs["parent"]), "parent_in_pool": sum(r["token"] in kept_tok for r in srcs["parent"]),
                         "every_row_accounted_for": len(kept_tok) + len(ex_tok) == len(allrows)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "index_l2.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if leak:
        print(json.dumps(rep, indent=1))
        raise SystemExit("REFUSED (CTRL-LEAK): " + " | ".join(leak) + "  (report written, NO sealed index)")
    cols = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"]
    keep.sort(key=lambda r: (r["log"], r["token"]))
    with open(out / "index_l2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in keep:
            w.writerow([r["token"], r["log"], r["split"], r["_file"], file_sha[r["_file"]], r["_src"], fold_of[r["log"]], int(r["log"] in reserve), r["_frames"]])
    rep["index_l2_sha256"] = C.sha256_file(out / "index_l2.csv")
    (out / "index_l2.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (out / "index_l2.sha256").write_text(f"{rep['index_l2_sha256']}  index_l2.csv\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("sealed_count", "n_logs", "by_source", "by_split", "excluded", "fold_tokens", "oos_stratum", "ctrl_index", "index_l2_sha256")}, indent=1))
    print("ZZL2_INDEX_SEALED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
