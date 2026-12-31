#!/usr/bin/env python3
"""mk_expected_tree.py <tree> <out.json> [<pod_b2.sha>] : {relpath: sha256} of every file of the tree (no __pycache__), and with a tree_b2 sha list the diff vs it."""
import hashlib, json, os, sys
tree, out = sys.argv[1], sys.argv[2]
m = {}
for d, ds, fs in os.walk(tree):
    ds[:] = [x for x in ds if x not in ("__pycache__", ".pytest_cache")]
    for f in fs:
        p = os.path.join(d, f)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        m[os.path.relpath(p, tree).replace(os.sep, "/")] = h.hexdigest()
json.dump(m, open(out, "w"), indent=0, sort_keys=True)
print(len(m), "files")
if len(sys.argv) > 3:
    b2 = {}
    for line in open(sys.argv[3], encoding="utf-8"):
        line = line.rstrip("\r\n")
        if line:
            h, p = line.split("  ", 1)
            b2[p[2:] if p.startswith("./") else p] = h
    ch = sorted(k for k in m if k in b2 and m[k] != b2[k])
    add = sorted(k for k in m if k not in b2)
    miss = sorted(k for k in b2 if k not in m)
    print("changed vs tree_b2:", ch, "\nadded:", add, "\nmissing:", miss)
