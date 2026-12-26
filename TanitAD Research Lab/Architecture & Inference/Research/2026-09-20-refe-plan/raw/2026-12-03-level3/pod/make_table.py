"""Compact label table for Level 3 on the pod. Copies ONLY the fields Pool reads (token, props, logits, pick, tr_nc..tr_ddc, tr_pdms) with their EXACT source dtypes (no cast, no re-quantisation).
Source npz sha256 is verified against the index. Output: one uncompressed .npz + a rewritten index whose file/sha256 columns point at it (Pool then runs UNCHANGED).
usage: make_table.py <index_l2.csv> <out_dir> <name> [--smoke]"""
import csv, sys, json, hashlib, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/level2/build")
import l2_common as C
idx, out, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
smoke = "--smoke" in sys.argv
rows = list(csv.DictReader(open(idx, newline="", encoding="utf-8")))
rows.sort(key=lambda r: (r["log"], r["token"]))
if smoke:
    bylog = collections.OrderedDict()
    for r in rows:
        if r["split"] == "train":
            bylog.setdefault((r["fold"], r["log"]), []).append(r)
    picks, seen = [], set()
    for (f, lg), rs in bylog.items():
        if f in seen or len(rs) < 4: continue
        seen.add(f); picks += rs[:4]
        if len(seen) == 2: break
    rows = picks
    assert len(rows) == 8, len(rows)
keys = ["token", "props", "logits", "pick"] + [k for k in C.ROW_LABELS] + ["tr_pdms"]
N = len(rows); arr = {}; dt = {}
byfile = collections.defaultdict(list)
for i, r in enumerate(rows): byfile[r["file"]].append(i)
for f, ii in byfile.items():
    if C.sha256_file(f) != rows[ii[0]]["sha256"]: raise SystemExit(f"sha mismatch {f}")
    z = np.load(f, allow_pickle=False); tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
    sel = np.array([tk[rows[i]["token"]] for i in ii])
    for k in keys:
        a = z[k]
        if k not in arr:
            dt[k] = str(a.dtype); arr[k] = np.zeros((N,) + a.shape[1:], a.dtype)
        assert str(a.dtype) == dt[k], (k, a.dtype)
        arr[k][np.array(ii)] = a[sel]; del a
    del z
out.mkdir(parents=True, exist_ok=True)
tp = out / f"{name}.npz"; np.savez(tp, **arr)
sha = hashlib.sha256(tp.read_bytes()).hexdigest()
# Pod index: the SAME rows, file/sha256 -> the table; frames filled later (smoke: pod paths)
fn = list(rows[0].keys())
meta = {"n": len(rows), "dtypes": dt, "shapes": {k: list(v.shape) for k, v in arr.items()}, "table_sha256": sha, "source_index": idx, "bytes": tp.stat().st_size}
(out / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
with open(out / f"{name}.rows.json", "w") as fh: json.dump({"rows": rows, "table": tp.name, "sha256": sha}, fh)
print(json.dumps(meta))
