"""Move the repacked clips from C:/Users/Admin/lever3/cache_union/train/clips to E:/TanitAD-scratch/lever3/cache_union/train/clips.

Per file: copy to <dst>.tmp, md5 of the copy == the clip's repack row md5 (rows of finished shards and of the corpus;
a clip of the unfinished shard has no row and is compared with the source md5), os.replace, then delete the source.
A leftover <clip>.pt.tmp in the source (the killed job's partial write) is deleted, never moved. Every deletion is
counted into DELETIONS.log as one aggregate line (paths listed in move_record.json). Resumable: a clip already at the
destination with the right md5 is skipped (its source deleted only after that check)."""
import glob, hashlib, json, os, shutil, sys, time

SRC = "C:/Users/Admin/lever3/cache_union/train/clips"
DST = "E:/TanitAD-scratch/lever3/cache_union/train/clips"
B = "F:/TanitAD-scratch/rollhist/lever3/build"
DEL = "F:/TanitAD-scratch/rollhist/lever3/DELETIONS.log"


def md5f(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


rows = {}
for p in glob.glob(B + "/state_tenk/*.rows.jsonl") + [B + "/state_corpus/corpus.rows.jsonl"]:
    done = p.endswith("corpus.rows.jsonl") or os.path.exists(p.replace(".rows.jsonl", ".done.json"))
    if not done:
        continue
    for ln in open(p, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            rows[r["clip"]] = r["md5"]
os.makedirs(DST, exist_ok=True)
names = sorted(os.listdir(SRC))
moved, skipped, tmp_deleted, nobytes, bad = [], 0, [], 0, []
t0 = time.time()
for i, n in enumerate(names):
    s = os.path.join(SRC, n)
    if n.endswith(".tmp"):
        sz = os.path.getsize(s); os.remove(s); tmp_deleted.append((s, sz)); continue
    if not n.endswith(".pt"):
        bad.append(f"unexpected {n}"); continue
    clip = n[:-3]
    want = rows.get(clip) or md5f(s)
    d = os.path.join(DST, n)
    if os.path.exists(d) and md5f(d) == want:
        skipped += 1
    else:
        shutil.copyfile(s, d + ".tmp")
        if md5f(d + ".tmp") != want:
            os.remove(d + ".tmp"); bad.append(f"md5 {clip}"); continue
        os.replace(d + ".tmp", d)
    sz = os.path.getsize(s)
    os.remove(s)
    moved.append((clip, sz, clip in rows))
    nobytes += sz
    if (i + 1) % 500 == 0:
        print(i + 1, "/", len(names), round(time.time() - t0), "s", flush=True)
rec = {"src": SRC, "dst": DST, "n_moved": len(moved), "n_with_row": sum(1 for m in moved if m[2]), "n_skipped_present": skipped,
       "bytes_moved": nobytes, "tmp_deleted": tmp_deleted, "bad": bad, "seconds": round(time.time() - t0)}
json.dump({**rec, "moved": [m[0] for m in moved]}, open(B + "/move_record.json", "w"), indent=1)
with open(DEL, "a", encoding="utf-8") as f:
    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{SRC}/*.pt ({len(moved)} files)\t{nobytes} B\tmoved to {DST}, each copy md5-checked before the source delete (build/move_record.json)\n")
    for s_, sz in tmp_deleted:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{s_}\t{sz} B\tpartial write of the killed tenk job (its shard is redone)\n")
print(json.dumps(rec)[:800])
sys.exit(1 if bad else 0)
