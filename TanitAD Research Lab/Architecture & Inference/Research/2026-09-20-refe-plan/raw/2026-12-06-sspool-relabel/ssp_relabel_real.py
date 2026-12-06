#!/usr/bin/env python3
"""AMENDMENT_1_SSPOOL sections 1-2: re-label the real Level-2 pool (index_l2) by the metadata route -> index_l2md.  CPU only, one thread.

  label  --index index_l2.csv --meta-dir <real_meta> --work <dir> --out-dir <dir> [--shard i/n] [--tokens a,b] [--limit N]
         per real pool token (sorted by (log, token), sharded by LOG): the 12-frame real window + the 64 cached proposals, labelled by ssp_label_id's own
         functions (select/real_window/route_labeller/load_cached are IMPORTED, not re-implemented).  Writes relabel_<log>.npz + relabel_<log>.report.json per log
         (failures listed with reason, never dropped).  Resumable: a log whose chunk exists with report.complete is skipped.
  write  --index index_l2.csv --relabel-dir <dir> --out-dir <dir> [--file-root R]
         index_l2md: per-log copy of the pool npz with ONLY tr_nc/dac/ddc/ttc/ep/c replaced (relabelled tokens) and tr_pdms recomputed (float32, the pool formula).
  check  --index index_l2.csv --md index_l2md.csv [--ref-arrays labelid_arrays.npz --ref-tokens report_full425_diag.json] [--out report.json]
         CTRL-RELABEL-SCOPE / -COVER / -425 + the reported (never deciding) deviation table.  Prints ZZRELABEL_CHECK {...}.
Environment: as run_label_id.cmd (navsim python, PYTHONPATH NAV;SSPREFE;PK/refe;PK/eval/instruments, NUPLAN_MAPS_ROOT, SSP_ROUTE_DIR, 1 thread)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LAB6 = ("nc", "dac", "ddc", "ttc", "ep", "c")                        # the six replaced label arrays (tr_<k>)
LAB_FILES = tuple("tr_" + k for k in LAB6) + ("tr_pdms",)
TOL = {"nc": 1e-6, "dac": 1e-6, "ddc": 1e-6, "c": 1e-6, "ep": 1e-3}  # the parent's CTRL-LABEL-ID tolerances (reported only)
PDMS_TOL = 1e-6
COVER_MAX_UNLABELLED = 38                                          # 0.5 % of 7,760
HERE = Path(__file__).resolve().parent


def _L():
    """ssp_label_id, imported lazily: only `label` needs the NAVSIM environment."""
    import ssp_label_id
    return ssp_label_id


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pdms_formula(nc, dac, ep, ttc, c):
    """The pool's identity (safehead_data.validate): NC*DAC*(5EP+5TTC+2C)/12, float32 in -> float32 out."""
    return (nc * dac * (5 * ep + 5 * ttc + 2 * c) / np.float32(12.0)).astype(np.float32)


def shard_logs(logs, i, n):
    """Round-robin partition of the sorted log list: every log in exactly one shard."""
    return [lg for k, lg in enumerate(sorted(set(logs))) if k % n == i]


def _atomic_npz(path: Path, **arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- label
def label_log(lg, rows, props, loader, labeller, props8_fn, window_fn, out_dir: Path, partial: bool):
    """Label the tokens `rows` of one log.  props [n,64,20,3] are the cached C1 proposals."""
    log_frames, fail = None, None
    try:
        log_frames = loader(lg)
    except Exception as e:  # noqa: BLE001
        fail = f"log load failed: {type(e).__name__}: {str(e)[:150]}"
    n = len(rows)
    lab = {k: np.full((n, 64), np.nan, np.float32) for k in LAB6}
    ok = np.zeros(n, bool)
    failures, times = [], []
    for i, r in enumerate(rows):
        if fail:
            failures.append({"token": r["token"], "reason": fail})
            continue
        w = window_fn(log_frames, r["token"])
        if w is None:
            failures.append({"token": r["token"], "reason": "no 12-frame window [j-3, j+8] in the real log"})
            continue
        t0 = time.time()
        try:
            res, info = labeller(w, props8_fn(props[i]))
        except Exception as e:  # noqa: BLE001
            failures.append({"token": r["token"], "reason": f"labeller raised {type(e).__name__}: {str(e)[:150]}"})
            continue
        times.append(time.time() - t0)
        if res is None:
            failures.append({"token": r["token"], "reason": str((info or {}).get("error", "label failed"))[:200]})
            continue
        vals = {k: np.asarray(res[k], np.float64) for k in LAB6}
        if not all(np.isfinite(v).all() and v.shape == (64,) for v in vals.values()):
            failures.append({"token": r["token"], "reason": "non-finite or wrong-shaped label"})
            continue
        for k in LAB6:
            lab[k][i] = vals[k].astype(np.float32)
        ok[i] = True
    _atomic_npz(out_dir / f"relabel_{lg}.npz", token=np.array([r["token"] for r in rows]), ok=ok, **{"tr_" + k: lab[k] for k in LAB6})
    rep = {"log": lg, "n_tokens": n, "n_ok": int(ok.sum()), "n_failed": len(failures), "failures": failures, "complete": not partial,
           "seconds_per_token_mean": float(np.mean(times)) if times else None}
    tmp = out_dir / f"relabel_{lg}.report.json.tmp"
    tmp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    os.replace(tmp, out_dir / f"relabel_{lg}.report.json")
    return rep


def chunk_done(out_dir: Path, lg: str) -> bool:
    npz, rp = out_dir / f"relabel_{lg}.npz", out_dir / f"relabel_{lg}.report.json"
    if not (npz.is_file() and rp.is_file()):
        return False
    try:
        return bool(json.loads(rp.read_text(encoding="utf-8")).get("complete"))
    except Exception:  # noqa: BLE001
        return False


def run_label(index, meta_dir, work, out_dir, shard=(0, 1), tokens=None, limit=0, route_dir=None, *,
              labeller=None, props8_fn=None, loader=None, window_fn=None, load_cached_fn=None) -> dict:
    """Injectable callables are for tests; by default the real route through ssp_label_id."""
    out_dir, work = Path(out_dir), Path(work)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_rows(index) if r.get("src") != "simscale"]
    rows.sort(key=lambda r: (r["log"], r["token"]))
    partial = bool(tokens or limit)
    if tokens:
        ts = set(tokens)
        rows = [r for r in rows if r["token"] in ts]
    elif limit:
        rows = rows[:limit]
    by_log: dict = {}
    for r in rows:
        by_log.setdefault(r["log"], []).append(r)
    mine = shard_logs(list(by_log), shard[0], shard[1])
    if labeller is None:
        L = _L()
        route_dir = route_dir or os.environ.get("SSP_ROUTE_DIR", str(HERE.parent / "route"))
        sh_work = work / f"shard{shard[0]}of{shard[1]}"
        sh_work.mkdir(parents=True, exist_ok=True)
        labeller, props8_fn = L.route_labeller(route_dir, sh_work)
        loader = lambda lg: L.load_openscene_log(meta_dir, lg, route_dir)  # noqa: E731
        window_fn = L.real_window
        load_cached_fn = L.load_cached
    done, skipped, reps = 0, [], []
    for lg in mine:
        if chunk_done(out_dir, lg) and not partial:
            skipped.append(lg)
            continue
        rs = by_log[lg]
        props, _ = load_cached_fn(rs, True)
        rep = label_log(lg, rs, props, loader, labeller, props8_fn, window_fn, out_dir, partial)
        reps.append(rep)
        done += 1
        print(f"[relabel] {lg}: {rep['n_ok']}/{rep['n_tokens']} ok, {rep['seconds_per_token_mean']} s/token", flush=True)
    return {"logs_in_shard": len(mine), "labelled_now": done, "skipped_existing": skipped, "reports": reps}


# ----------------------------------------------------------------------------------------------- write
def _load_chunks(relabel_dir: Path) -> dict:
    """token -> {key: [64] float32} for every ok token of every chunk."""
    out = {}
    for p in sorted(Path(relabel_dir).glob("relabel_*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        z = np.load(p, allow_pickle=False)
        for i, t in enumerate(z["token"].astype(str)):
            if bool(z["ok"][i]):
                out[str(t)] = {k: z["tr_" + k][i] for k in LAB6}
    return out


def write_md(index, relabel_dir, out_dir, file_root=None, writer_hook=None) -> dict:
    """`writer_hook(arrs: dict)` is the deliberate-regression seam (tests): it may mutate the arrays before they are saved."""
    out_dir = Path(out_dir)
    (out_dir / "out").mkdir(parents=True, exist_ok=True)
    rows = read_rows(index)
    cols = list(rows[0].keys())
    chunks = _load_chunks(relabel_dir)
    files: dict = {}
    for r in rows:
        files.setdefault(r["file"], []).append(r)
    new_file, unl, n_rel = {}, [], 0
    for f, rs in files.items():
        z = np.load(f, allow_pickle=False)
        arrs = {k: z[k] for k in z.files}
        tk = {str(t): j for j, t in enumerate(arrs["token"].astype(str))}
        for r in rs:
            t = r["token"]
            if t not in chunks:
                unl.append({"token": t, "log": r["log"]})
                continue
            j = tk[t]
            for k in LAB6:
                arrs["tr_" + k][j] = chunks[t][k]
            arrs["tr_pdms"][j] = pdms_formula(*(arrs["tr_" + k][j] for k in ("nc", "dac", "ep", "ttc", "c")))
            n_rel += 1
        if writer_hook:
            writer_hook(arrs)
        fp = out_dir / "out" / (rs[0]["log"] + ".npz")
        tmp = fp.with_name(fp.stem + ".tmp.npz")
        np.savez(tmp, **arrs)
        os.replace(tmp, fp)
        sha = sha256_file(fp)
        shown = (str(file_root).rstrip("/") + f"/out/{fp.name}") if file_root else str(fp).replace("\\", "/")
        new_file[f] = (shown, sha)
    for r in rows:
        r["file"], r["sha256"] = new_file[r["file"]]
    csv_p = out_dir / "index_l2md.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    csv_sha = sha256_file(csv_p)
    meta = {"sealed_count": len(rows), "n_logs": len(files), "n_relabelled": n_rel, "n_unlabelled": len(unl), "unlabelled": unl,
            "parent_index": str(index), "parent_index_sha256": sha256_file(index), "index_sha256": csv_sha,
            "replaced_arrays": list(LAB_FILES), "note": "tr_pdms recomputed NC*DAC*(5EP+5TTC+2C)/12 in float32; every other array bit-identical to index_l2"}
    (out_dir / "index_l2md.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out_dir / "index_l2md.sha256").write_text(f"{csv_sha}  index_l2md.csv\n", encoding="utf-8")
    return meta


# ----------------------------------------------------------------------------------------------- check
def _same(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_md(index, md, ref_arrays=None, ref_tokens=None, out=None) -> dict:
    P, M = read_rows(index), read_rows(md)
    md_json = json.loads(Path(str(md)[:-4] + ".json").read_text(encoding="utf-8"))
    unl = {u["token"] for u in md_json["unlabelled"]}
    scope_bad = []
    if len(P) != len(M):
        scope_bad.append(f"row count {len(P)} != {len(M)}")
    for a, b in zip(P, M):
        for c in a:
            if c not in ("file", "sha256") and a[c] != b.get(c):
                scope_bad.append(f"csv column {c} differs at token {a['token']}")
    if set(P[0]) != set(M[0]):
        scope_bad.append("csv columns differ")
    files_p, files_m = {}, {}
    for a, b in zip(P, M):
        files_p.setdefault(a["file"], []).append(a["token"])
        if a["file"] not in files_m:
            files_m[a["file"]] = b["file"]
            if sha256_file(b["file"]) != b["sha256"]:
                scope_bad.append(f"{b['file']}: sha256 column differs from the file")
    dev = {k: [] for k in LAB6}
    pdms_worst, rel_slots = 0.0, 0
    new_lab = {}                                                      # token -> {key: [64]} of the md, for the 425 control
    for f, toks in files_p.items():
        zp, zm = np.load(f, allow_pickle=False), np.load(files_m[f], allow_pickle=False)
        if sorted(zp.files) != sorted(zm.files):
            scope_bad.append(f"{f}: array names differ")
            continue
        tp = {str(t): j for j, t in enumerate(zp["token"].astype(str))}
        idx_rel = sorted(tp[t] for t in toks if t not in unl)
        mask_rel = np.zeros(len(tp), bool)
        mask_rel[idx_rel] = True
        for k in zp.files:
            a, b = zp[k], zm[k]
            if a.dtype != b.dtype or a.shape != b.shape:
                scope_bad.append(f"{f}:{k} dtype/shape differs")
                continue
            if k in LAB_FILES:
                if not _same(a[~mask_rel], b[~mask_rel]):
                    scope_bad.append(f"{f}:{k} changed on a token that was not relabelled")
            elif not _same(a, b):
                scope_bad.append(f"{f}:{k} (a non-label array) is NOT bit-identical")
        if idx_rel:
            ir = np.array(idx_rel)
            pd = pdms_formula(*(zm["tr_" + k][ir] for k in ("nc", "dac", "ep", "ttc", "c")))
            pdms_worst = max(pdms_worst, float(np.abs(pd.astype(np.float64) - zm["tr_pdms"][ir].astype(np.float64)).max()))
            for k in LAB6:
                dev[k].append((zp["tr_" + k][ir].astype(np.float64), zm["tr_" + k][ir].astype(np.float64)))
            rel_slots += len(ir)
        inv = {j: t for t, j in tp.items()}
        for j in idx_rel:
            new_lab[inv[j]] = {k: zm["tr_" + k][j] for k in LAB6}
    if pdms_worst > PDMS_TOL:
        scope_bad.append(f"tr_pdms identity worst {pdms_worst:.3g} > {PDMS_TOL}")
    scope = {"pass": not scope_bad, "problems": scope_bad[:20], "n_problems": len(scope_bad), "pdms_identity_worst_abs": pdms_worst}
    cover = {"pass": len(unl) <= COVER_MAX_UNLABELLED, "n_unlabelled": len(unl), "max_allowed": COVER_MAX_UNLABELLED, "n_rows": len(P), "unlabelled": sorted(unl)[:50]}
    r425 = {"pass": None, "note": "no --ref-arrays given"}
    if ref_arrays and ref_tokens:
        ra = np.load(ref_arrays, allow_pickle=False)
        toks = json.loads(Path(ref_tokens).read_text(encoding="utf-8"))["tokens"]
        bad = []
        for i, t in enumerate(toks):
            if t not in new_lab:
                bad.append({"token": t, "why": "not relabelled"})
                continue
            for k in LAB6:
                if not np.array_equal(ra["new_" + k][i].astype(np.float32), new_lab[t][k]):
                    bad.append({"token": t, "key": k, "n_diff": int((ra["new_" + k][i].astype(np.float32) != new_lab[t][k]).sum())})
        r425 = {"pass": not bad, "n_tokens": len(toks), "n_mismatch": len(bad), "mismatches": bad[:20]}
    table = {}
    for k in LAB6:
        if not dev[k]:
            continue
        a = np.concatenate([x[0] for x in dev[k]])
        b = np.concatenate([x[1] for x in dev[k]])
        d = np.abs(a - b)
        row = {"n_proposals": int(d.size), "tokens_affected": int(sum(int((np.abs(x[0] - x[1]) > TOL.get(k, 0.0)).any(1).sum()) for x in dev[k]))}
        if k == "ttc":
            row.update({"n_flip": int((a != b).sum()), "fraction_flip": float((a != b).mean())})
        else:
            row.update({"tol": TOL[k], "fraction_within_tol": float((d <= TOL[k]).mean()), "n_exceed": int((d > TOL[k]).sum())})
        row["abs_d_quantiles_50_90_99_99.9_100"] = [float(x) for x in np.quantile(d, [.5, .9, .99, .999, 1.0])]
        table[k] = row
    rep = {"SCOPE": scope, "COVER": cover, "R425": r425, "deviation_vs_index_l2_reported_not_deciding": table,
           "n_relabelled_slots": rel_slots, "pass_all": bool(scope["pass"] and cover["pass"] and r425["pass"] is not False)}
    if out:
        Path(out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    line = {"scope": scope["pass"], "cover": cover["pass"], "relabel425": r425["pass"], "n_unlabelled": len(unl), "n_relabelled": rel_slots, "pass_all": rep["pass_all"]}
    print("ZZRELABEL_CHECK", json.dumps(line))
    return rep


# ----------------------------------------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("label")
    a.add_argument("--index", required=True)
    a.add_argument("--meta-dir", required=True)
    a.add_argument("--work", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--shard", default="0/1")
    a.add_argument("--tokens", default=None)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--route-dir", default=os.environ.get("SSP_ROUTE_DIR"))
    w = sp.add_parser("write")
    w.add_argument("--index", required=True)
    w.add_argument("--relabel-dir", required=True)
    w.add_argument("--out-dir", required=True)
    w.add_argument("--file-root", default=None)
    c = sp.add_parser("check")
    c.add_argument("--index", required=True)
    c.add_argument("--md", required=True)
    c.add_argument("--ref-arrays", default=None)
    c.add_argument("--ref-tokens", default=None)
    c.add_argument("--out", default=None)
    x = ap.parse_args(argv)
    if x.cmd == "label":
        i, n = (int(v) for v in x.shard.split("/"))
        rep = run_label(x.index, x.meta_dir, x.work, x.out_dir, (i, n), x.tokens.split(",") if x.tokens else None, x.limit, x.route_dir)
        print("ZZRELABEL_LABEL", json.dumps({k: rep[k] for k in ("logs_in_shard", "labelled_now")}), "skipped", len(rep["skipped_existing"]))
        return 0
    if x.cmd == "write":
        m = write_md(x.index, x.relabel_dir, x.out_dir, x.file_root)
        print("ZZRELABEL_WRITE", json.dumps({k: m[k] for k in ("sealed_count", "n_logs", "n_relabelled", "n_unlabelled")}))
        return 0
    rep = check_md(x.index, x.md, x.ref_arrays, x.ref_tokens, x.out)
    return 0 if rep["pass_all"] else 3


if __name__ == "__main__":
    sys.exit(main())
