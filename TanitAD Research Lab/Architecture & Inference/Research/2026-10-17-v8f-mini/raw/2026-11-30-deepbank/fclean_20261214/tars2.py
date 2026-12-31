"""Read-only: compare every member of the 9 tree tars under c_moved_20261103/qland_work/refcv7 with the git tree of the
commit in the tar header (or, without a header, the commit in the file name).   python -I tars2.py"""
import glob
import hashlib
import os
import re
import subprocess
import sys
import tarfile

G = ["git", "-C", "C:/Users/Admin/tanitad-push"]
for t in sorted(glob.glob("F:/TanitAD-scratch/c_moved_20261103/qland_work/refcv7/*/*.tar")):
    name = os.path.basename(t)
    with tarfile.open(t, "r:", encoding="utf-8", errors="surrogateescape") as f:
        sha = f.pax_headers.get("comment", "")
        if not sha:
            m = re.match(r"tree_([0-9a-f]{10})\.tar$", name)
            sha = m.group(1) if m else ""
        if not sha:
            print(name, "no commit id, not compared", flush=True)
            continue
        r = subprocess.run(G + ["ls-tree", "-r", "-z", sha], capture_output=True, stdin=subprocess.DEVNULL)
        if r.returncode:
            print(name, sha[:10], "commit not in the mirror:", r.stderr[:120], flush=True)
            continue
        tree = {}
        for e in r.stdout.split(b"\0"):
            if e:
                meta, nm = e.split(b"\t", 1)
                tree[nm.decode("utf-8", "surrogateescape")] = meta.split()[2].decode()
        n = ok = crlf = bad = extra = 0
        ex = []
        for m in f:
            if not m.isfile():
                continue
            n += 1
            b = f.extractfile(m).read()
            h = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
            w = tree.get(m.name.replace("\\", "/").removeprefix("./"))
            if w is None:
                extra += 1
                ex.append(m.name)
            elif h == w:
                ok += 1
            else:
                c = b.replace(b"\r\n", b"\n")
                if hashlib.sha1(b"blob %d\0" % len(c) + c).hexdigest() == w:
                    crlf += 1
                else:
                    bad += 1
                    ex.append(m.name)
    print(name, sha[:10], "members", n, "equal", ok, "crlf-only", crlf, "different", bad, "not-in-tree", extra, ex[:4],
          flush=True)
print("DONE")
sys.exit(0)
