"""move_c_trees.py (MM, 2026-12-08): free C: by moving the deep-bank's own exported trees to F:.
For each pair: copy the C: tree to F: if the F: copy is absent, then compare EVERY file by sha256
(both directions: same relative-path set, same bytes). Writes records/move_c_trees.json.
It deletes nothing; the MM deletes a C: source by literal path only where its pair reads equal."""
import hashlib, json, os, shutil, sys

PAIRS = [
    ("C:/Users/Admin/deepbank/tree_recov", "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"),
    ("C:/Users/Admin/deepbank/tree_db", "F:/TanitAD-scratch/rollhist/deepbank/c_moved/tree_db"),
    ("C:/Users/Admin/lever3/tree_cdb", "F:/TanitAD-scratch/rollhist/deepbank/c_moved/tree_cdb"),
]
OUT = "F:/TanitAD-scratch/rollhist/deepbank/kit10/records/move_c_trees.json"


def digest(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root).replace("\\", "/")
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            out[rel] = h.hexdigest()
    return out


rec = []
for src, dst in PAIRS:
    r = {"src": src, "copy": dst}
    if not os.path.isdir(src):
        r["status"] = "src absent"
        rec.append(r)
        continue
    if not os.path.isdir(dst):
        shutil.copytree(src, dst)
        r["copied_now"] = True
    a, b = digest(src), digest(dst)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    src_diff = [k for k in diff if "__pycache__" not in k]
    r.update(n_src=len(a), n_copy=len(b), n_diff=len(diff), diff=diff[:20], n_diff_excluding_pycache=len(src_diff), diff_excluding_pycache=src_diff[:20], equal=(len(src_diff) == 0 and len(a) > 0), note="__pycache__ .pyc files are interpreter caches, re-created on import; equality is judged on every other file")
    rec.append(r)
    print(src, "->", dst, "files", len(a), len(b), "diff", len(diff), "EQUAL" if r["equal"] else "NOT-EQUAL", flush=True)
json.dump(rec, open(OUT, "w"), indent=1)
print("wrote", OUT)
sys.exit(0 if all(x.get("equal") for x in rec) else 1)
