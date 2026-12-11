"""build_read_tree.py -- read_tree_l2b = a copy of the read tree (F:/TanitAD-scratch/rollhist/read/tree) with ONLY stack/tanitad/models/v8f_mini.py replaced by tree_l2b's.
Precondition (asserted): the read tree's v8f_mini.py equals tree_recov's byte for byte.  Verified blob for blob (sha256 of every file); record: READ_TREE_L2B.json.  No symlinks (junction-free)."""
import hashlib, json, os, shutil, sys, time
SRC = "F:/TanitAD-scratch/rollhist/read/tree"
DST = "F:/TanitAD-scratch/rollhist/deepbank/read_tree_l2b"
RECOV = "C:/Users/Admin/deepbank/tree_recov/stack/tanitad/models/v8f_mini.py"
NEW = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b/stack/tanitad/models/v8f_mini.py"
REL = "stack/tanitad/models/v8f_mini.py"
OUT = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2b/READ_TREE_L2B.json"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def walk(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root).replace("\\", "/")] = p
    return out
def main():
    s_src, s_rec, s_new = sha(f"{SRC}/{REL}"), sha(RECOV), sha(NEW)
    assert s_src == s_rec, "STOP: the read tree's v8f_mini.py differs from tree_recov's"
    assert not os.path.exists(DST), DST + " exists"
    t = time.time()
    shutil.copytree(SRC, DST, symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(NEW, f"{DST}/{REL}")
    a, b = walk(SRC), walk(DST)
    only_a = sorted(set(a) - set(b)); only_b = sorted(set(b) - set(a))
    diff = sorted(k for k in set(a) & set(b) if sha(a[k]) != sha(b[k]))
    # source side may hold __pycache__ files the copy ignores
    only_a = [k for k in only_a if "__pycache__" not in k]
    rec = {"src": SRC, "dst": DST, "n_src_files": len(a), "n_dst_files": len(b), "only_in_src": only_a, "only_in_dst": only_b, "files_that_differ": diff,
           "v8f_mini_sha256": {"read_tree": s_src, "tree_recov": s_rec, "tree_l2b": s_new, "read_tree_l2b": sha(f"{DST}/{REL}")},
           "pass": bool(diff == [REL] and not only_a and not only_b and sha(f"{DST}/{REL}") == s_new and s_src == s_rec),
           "wall_s": round(time.time() - t, 1), "utc": time.strftime("%FT%TZ", time.gmtime())}
    json.dump(rec, open(OUT, "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("pass", "files_that_differ", "only_in_src", "only_in_dst", "n_dst_files", "wall_s")}))
    return 0 if rec["pass"] else 1
sys.exit(main())
