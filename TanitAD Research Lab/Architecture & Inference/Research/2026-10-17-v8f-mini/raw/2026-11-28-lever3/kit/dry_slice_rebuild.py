"""dry_slice_rebuild.py -- rebuild the dry root's 20-clip cache (MM 2026-11-29). The dry root's cache_union junction pointed at
E:/TanitAD-scratch/lever3/b3/repack, deleted after control b3 (DELETIONS.log). The 20 clips are the dry join's clips, in its order.
Copies (never links) each clip from the union cache E:/TanitAD-scratch/lever3/cache_union into C:/Users/Admin/lever3_dry/slice_cache/train/clips,
checks its md5 against the union manifest row, writes those 20 manifest rows (same line bytes) to slice_cache/train/manifest.jsonl, and
repoints the dry root's cache_union junction there. Compares with any per-clip md5 that B3_CHECK.json holds. Record: kit/DRY_SLICE_REBUILD.json."""
import hashlib, json, os, re, shutil, subprocess, sys
import numpy as np

DRY = "C:/Users/Admin/lever3_dry"
UNION = "E:/TanitAD-scratch/lever3/cache_union/train"
SL = f"{DRY}/slice_cache/train"
KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
assert not os.path.exists(f"{DRY}/slice_cache"), "slice_cache exists: delete it by literal path first"
ids = [str(c) for c in np.load(f"{DRY}/merged/join_union.npz")["clip"].tolist()]
assert len(ids) == 20 == len(set(ids)), len(ids)
want, rows = set(ids), {}
with open(f"{UNION}/manifest.jsonl", "rb") as f:
    for line in f:
        c = json.loads(line)["clip"]
        if c in want:
            rows[c] = line if line.endswith(b"\n") else line + b"\n"
assert set(rows) == want, sorted(want - set(rows))
b3 = open(f"{KIT}/B3_CHECK.json", encoding="utf-8").read()
os.makedirs(f"{SL}/clips")
rec = {"ids": ids, "clips": {}}
for c in ids:
    r = json.loads(rows[c])
    src, dst = f"{UNION}/{r['file']}", f"{SL}/{r['file']}"
    shutil.copyfile(src, dst)
    md5 = hashlib.md5(open(dst, "rb").read()).hexdigest()
    rec["clips"][c] = {"bytes": os.path.getsize(dst), "md5": md5, "manifest_md5_ok": md5 == r["md5"], "md5_in_b3_check": md5 in b3, "n_frames": r["n_frames"]}
    assert md5 == r["md5"], (c, md5, r["md5"])
with open(f"{SL}/manifest.jsonl", "wb") as f:
    for c in ids:
        f.write(rows[c])
link = f"{DRY}/cache_union"
if os.path.lexists(link):
    os.rmdir(link)                                   # a junction: removes the link only (its old target is already gone)
r = subprocess.run(["cmd", "/c", "mklink", "/J", link.replace("/", "\\"), f"{DRY}/slice_cache".replace("/", "\\")], capture_output=True, text=True)
assert r.returncode == 0, r.stderr + r.stdout
rec["manifest_sha256"] = hashlib.sha256(open(f"{SL}/manifest.jsonl", "rb").read()).hexdigest()
rec["n_md5_in_b3_check"] = sum(v["md5_in_b3_check"] for v in rec["clips"].values())
rec["total_bytes"] = sum(v["bytes"] for v in rec["clips"].values())
json.dump(rec, open(f"{KIT}/DRY_SLICE_REBUILD.json", "w"), indent=1)
print("DRY SLICE OK", rec["total_bytes"], "B; md5 in B3_CHECK:", rec["n_md5_in_b3_check"], "/ 20; manifest", rec["manifest_sha256"][:16])
