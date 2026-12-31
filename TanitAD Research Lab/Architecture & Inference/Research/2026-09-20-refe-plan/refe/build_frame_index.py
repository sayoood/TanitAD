#!/usr/bin/env python3
"""B1b: build the VDAC-TRK token -> 4-camera frame index for every wanted log (POOL50 + HC40) from OpenScene's per-log metadata JSONs (fetch/vdf_meta.py), and PROVE it against the
trainer's nuPlan-DB rule on every log that has a local DB.

  build_frame_index.py --logs F:/vdactrk_meta/logs564.txt --meta-dir F:/vdactrk_frames/_fetch/meta --meta-dir F:/vdactrk_meta/meta
                       --out F:/vdactrk_meta/frame_index_564.json --report F:/vdactrk_meta/FRAME_INDEX_REPORT.json

Index (`vdt_frame_index/1`, deterministic bytes: sorted keys, compact): {"format", "cams", "source", "logs": {log: {token: [CAM_F0, CAM_L0, CAM_R0, CAM_B0 relative jpg paths]}}}.
It holds exactly the label-store keys (shard headers) of each wanted log.  A store key the metadata lacks is a hard failure (exit 2, the index is NOT written): a hole is never papered over.
Parity: for each log with a local DB, vdt_train.DbFrameIndex's rule (nearest image per camera within 120 ms of the lidar_pc timestamp; re-implemented here from fetch/vdf_plan.resolve) must give the SAME four
names as the metadata for every key.  Exit 3 on any difference.
"""
import argparse, hashlib, json, os, sqlite3, struct, sys, time

import numpy as np

FORMAT = "vdt_frame_index/1"
STORE = "E:/Projects/TanitAD-artifacts/aux_drivable/label_store"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
MAX_DT_MS = 120.0


def shard_tokens(store, log):
    """the label-store keys of one log (the shard header's entries), sorted"""
    with open(f"{store}/shards/{log}.aux1", "rb") as f:
        assert f.read(8) == b"AUXSDF1" + bytes([10])      # the shard magic, newline-terminated
        n = struct.unpack("<I", f.read(4))[0]
        head = json.loads(f.read(n))
    return sorted(e["t"] for e in head["entries"])


def db_path(db_root, log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(db_root, sub, f"{log}.db")
        if os.path.exists(p):
            return p
    return None


def resolve(db_root, cams, log, tokens):
    """{token: [rel jpg per cam] or None}: vdt_train.DbFrameIndex.names's rule (nearest image per camera within 120 ms of the lidar_pc timestamp, else None); None if the log has no DB"""
    p = db_path(db_root, log)
    if p is None:
        return None
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
        cam = {}
        for ch in cams:
            row = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()
            rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (row[0],)).fetchall() if row else []
            cam[ch] = (np.array([r[0] for r in rs], np.int64), [r[1] for r in rs])
    finally:
        c.close()
    out = {}
    for t in tokens:
        t0, rel = ts[t], []
        for ch in cams:
            a, nm = cam[ch]
            if a.size == 0:
                rel = None
                break
            j = int(np.argmin(np.abs(a - t0)))
            if abs(int(a[j]) - t0) / 1000.0 > MAX_DT_MS:
                rel = None
                break
            rel.append(nm[j])
        out[t] = rel
    return out


def build(logs, meta_dirs, out, report, store=STORE, db_root=DB_ROOT, cams=CAMS, verbose=True):
    """returns the exit code: 0 ok, 2 a log/key is missing from the metadata (index NOT written), 3 the metadata and the DB rule differ on some key"""
    logs = sorted(set(logs))
    idx, rep = {}, {"logs": len(logs), "keys": 0, "meta_dirs": list(meta_dirs), "missing_meta_file": [], "keys_missing_in_meta": 0, "missing_examples": [],
                    "db_logs": 0, "nodb_logs": 0, "parity_keys": 0, "parity_identical": 0, "parity_differ": 0, "parity_unresolved_by_db": 0, "parity_unmapped_in_meta": 0, "parity_examples": []}
    t0 = time.time()
    for n, lg in enumerate(logs):
        mp = next((f"{d}/{lg}.json" for d in meta_dirs if os.path.exists(f"{d}/{lg}.json")), None)
        if mp is None:
            rep["missing_meta_file"].append(lg)
            continue
        m = json.load(open(mp))
        toks = shard_tokens(store, lg)
        rep["keys"] += len(toks)
        ent = {}
        for t in toks:
            r = m.get(t)
            if r is None:
                rep["keys_missing_in_meta"] += 1
                if len(rep["missing_examples"]) < 5:
                    rep["missing_examples"].append([lg, t])
                continue
            ent[t] = [r[c] for c in cams]
        idx[lg] = ent
        if db_path(db_root, lg) is None:
            rep["nodb_logs"] += 1
        else:
            rep["db_logs"] += 1
            db = resolve(db_root, cams, lg, toks)
            for t in toks:
                rep["parity_keys"] += 1
                d, e = db[t], ent.get(t)
                if d is None or e is None:
                    rep["parity_unresolved_by_db"] += d is None
                    rep["parity_unmapped_in_meta"] += e is None
                    if len(rep["parity_examples"]) < 5:
                        rep["parity_examples"].append({"log": lg, "token": t, "db": d, "meta": e})
                elif d == e:
                    rep["parity_identical"] += 1
                else:
                    rep["parity_differ"] += 1
                    if len(rep["parity_examples"]) < 5:
                        rep["parity_examples"].append({"log": lg, "token": t, "db": d, "meta": e})
        if verbose and n % 50 == 0:
            print(f"{n}/{len(logs)} {time.time() - t0:.0f}s", flush=True)
    bad = bool(rep["missing_meta_file"] or rep["keys_missing_in_meta"])
    parity_bad = bool(rep["parity_differ"] or rep["parity_unresolved_by_db"] or rep["parity_unmapped_in_meta"])
    rep["index_written"] = False
    if not bad:
        doc = {"format": FORMAT, "cams": list(cams), "source": "openscene-v1.1/openscene_metadata_trainval.tgz per-frame cams[c].data_path (fetch/vdf_meta.py); keys = label-store keys of the listed logs", "logs": idx}
        raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        tmp = out + ".part"
        open(tmp, "wb").write(raw)
        os.replace(tmp, out)
        rep.update({"index_written": True, "index_path": out, "index_sha256": hashlib.sha256(raw).hexdigest(), "index_bytes": len(raw), "index_logs": len(idx), "index_keys": sum(len(v) for v in idx.values())})
    rep["parity_ok"] = (not parity_bad) and rep["parity_keys"] == rep["parity_identical"]
    json.dump(rep, open(report, "w"), indent=1)
    if verbose:
        print(json.dumps({k: v for k, v in rep.items() if k != "meta_dirs"}, indent=1))
    return 2 if bad else (3 if parity_bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--meta-dir", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--store", default=STORE)
    ap.add_argument("--db-root", default=DB_ROOT)
    a = ap.parse_args()
    logs = [x.strip() for x in open(a.logs, encoding="utf-8") if x.strip()]
    sys.exit(build(logs, a.meta_dir, a.out, a.report, store=a.store, db_root=a.db_root))


if __name__ == "__main__":
    main()
