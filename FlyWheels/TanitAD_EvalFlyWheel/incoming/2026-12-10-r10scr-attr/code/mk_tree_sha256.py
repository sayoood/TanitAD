"""mk_tree_sha256 -- writes thor/r10scr_attr_tree_sha256.tsv: `<sha256> <path>` for every file of the R10-SCR arm tree, read from the git mirror at the launch commit
(git cat-file --batch: raw blob bytes, no filters). Read-only on the mirror. The list is the ground truth r10_attr_tree_install.sh verifies the attr tree against.
Usage: python -I mk_tree_sha256.py <mirror> <commit40> <blobs.tsv (sha1 path)> <out.tsv>
"""
import hashlib
import subprocess
import sys

mirror, commit, blobs, out = sys.argv[1:5]
rows = [ln.rstrip("\r\n").split(" ", 1) for ln in open(blobs, encoding="utf-8") if ln.strip()]
p = subprocess.Popen(["git", "-C", mirror, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
res = []
for sha1, path in rows:
    p.stdin.write((f"{commit}:{path}\n").encode())
    p.stdin.flush()
    hdr = p.stdout.readline().split()
    assert len(hdr) == 3 and hdr[1] == b"blob", (path, hdr)
    n = int(hdr[2])
    data = p.stdout.read(n)
    p.stdout.read(1)
    assert len(data) == n
    # the blob id must equal the list's sha1 (the list the pod verified its tree against)
    assert hashlib.sha1(b"blob %d\0" % n + data).hexdigest() == sha1, path
    res.append((hashlib.sha256(data).hexdigest(), path))
p.stdin.close()
p.wait()
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for s, path in res:
        f.write(f"{s} {path}\n")
print("wrote", len(res), "rows to", out)
