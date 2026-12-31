"""Read-only: compare every member of the 11 ship tars with the git tree of the commit in the file name."""
import glob
import hashlib
import os
import subprocess
import sys
import tarfile

G = ["git", "-C", "C:/Users/Admin/tanitad-push"]
for t in sorted(glob.glob("F:/TanitAD-scratch/c_relief_20261111/qland_work_ship_tars/ship_*.tar")):
    sha = os.path.basename(t)[5:-4]
    out = subprocess.run(G + ["ls-tree", "-r", "-z", sha], capture_output=True, check=True).stdout
    tree = {}
    for e in out.split(b"\0"):
        if e:
            meta, name = e.split(b"\t", 1)
            tree[name.decode("utf-8", "surrogateescape")] = meta.split()[2].decode()
    n = ok = crlf = bad = extra = 0
    ex = []
    with tarfile.open(t, "r:", encoding="utf-8", errors="surrogateescape") as f:
        hid = f.pax_headers.get("comment", "")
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
    print(os.path.basename(t), "header", hid[:10], "members", n, "equal", ok, "crlf-only", crlf, "different", bad,
          "not-in-tree", extra, ex[:4], flush=True)
print("DONE")
sys.exit(0)
