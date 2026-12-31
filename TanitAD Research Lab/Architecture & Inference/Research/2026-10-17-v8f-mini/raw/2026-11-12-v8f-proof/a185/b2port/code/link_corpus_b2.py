#!/usr/bin/env python3
"""link_corpus_b2.py -- RUN ON BOX 2 (D:\\tanitad\\venv python). Hardlinks the 4,512 corpus clips of the union manifest from D:\\tanitad\\cache_full\\train\\clips into D:\\tanitad\\cache_union\\train\\clips
(NTFS: 0 new bytes). Each cache_full file is checked first: size == repack.src_bytes (and with --md5, md5 == repack.src_md5 as the manifest pins it). Never deletes, never overwrites: an existing
target must be the same file (same size) or the script stops. Usage: python link_corpus_b2.py [--md5]   (needs D:\\tanitad\\cache_union\\train\\manifest.jsonl, i.e. the shipped union manifest)"""
import hashlib, json, os, sys
SRC = "D:/tanitad/cache_full/train/clips"
DST = "D:/tanitad/cache_union/train"
rows = [json.loads(l) for l in open(DST + "/manifest.jsonl", encoding="utf-8") if l.strip()]
hs = hashlib.sha256(open(DST + "/manifest.jsonl", "rb").read()).hexdigest()
assert hs == "86024091430ba6fa17308177501853c8b7aee614ee0a5fd15f3e211580f5d473", ("manifest is not the pod's", hs)
os.makedirs(DST + "/clips", exist_ok=True)
n = made = 0
for r in rows:
    if r["repack"]["part"] != "corpus":
        continue
    n += 1
    s, d = f"{SRC}/{r['clip']}.pt", f"{DST}/clips/{r['clip']}.pt"
    assert os.path.getsize(s) == r["repack"]["src_bytes"], ("size", r["clip"])
    if "--md5" in sys.argv:
        h = hashlib.md5()
        with open(s, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        assert h.hexdigest() == r["repack"]["src_md5"], ("md5", r["clip"])
    if os.path.exists(d):
        assert os.path.getsize(d) == r["repack"]["src_bytes"], ("existing target differs", r["clip"])
        continue
    os.link(s, d)
    made += 1
print(f"ZZ LINK OK corpus rows {n} linked now {made}")
assert n == 4512
