import os, sys, hashlib, shutil, json
src = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_c1"
dst = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_d1"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
files = []
for r, d, fs in os.walk(src):
    d[:] = [x for x in d if x != "__pycache__"]
    for f in fs:
        if f != "COPY_VERIFY_C1.json":
            files.append(os.path.relpath(os.path.join(r, f), src).replace("\\", "/"))
files.sort()
rec, bad = {}, []
for rel in files:
    s = os.path.join(src, rel); t = os.path.join(dst, rel)
    os.makedirs(os.path.dirname(t), exist_ok=True)
    shutil.copyfile(s, t)
    a, b = sha(s), sha(t)
    rec[rel] = {"sha256": b, "src_sha256": a, "bytes": os.path.getsize(t)}
    if a != b: bad.append(rel)
extra = []
for r, d, fs in os.walk(dst):
    d[:] = [x for x in d if x != "__pycache__"]
    for f in fs:
        rel = os.path.relpath(os.path.join(r, f), dst).replace("\\", "/")
        if rel not in rec and rel != "COPY_VERIFY_D1.json": extra.append(rel)
json.dump({"source": src, "n_files": len(files), "mismatch": bad, "extra_in_dst": extra, "ok": not bad and not extra, "files": rec}, open(os.path.join(dst, "COPY_VERIFY_D1.json"), "w"), indent=1)
print("n", len(files), "bad", bad, "extra", extra)
