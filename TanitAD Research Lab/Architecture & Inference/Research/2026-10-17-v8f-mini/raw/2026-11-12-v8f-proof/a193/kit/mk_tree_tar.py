"""mk_tree_tar.py PATHS OUT_TAR -- tar of the listed paths at commit 3e264bbf, read blob by blob from the mirror (git cat-file --batch, raw bytes, no filters).
Writes OUT_TAR and OUT_TAR.sha256list (sha256 of every member)."""
import hashlib, io, subprocess, sys, tarfile

C = "3e264bbf3fa2f6f17bea448de09aa972faaf7725"
paths = [p for p in open(sys.argv[1], encoding="utf-8").read().split("\n") if p]
p = subprocess.Popen(["git", "-C", "C:/Users/Admin/tanitad-push", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
out = []
with tarfile.open(sys.argv[2], "w") as tf:
    for path in paths:
        p.stdin.write(f"{C}:{path}\n".encode("utf-8")); p.stdin.flush()
        hdr = p.stdout.readline().decode().split()
        assert hdr[1] == "blob", (path, hdr)
        n = int(hdr[2]); data = p.stdout.read(n); p.stdout.read(1)
        ti = tarfile.TarInfo(path); ti.size = n; ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(data))
        out.append(f"{hashlib.sha256(data).hexdigest()}  {path}")
p.stdin.close(); p.wait()
open(sys.argv[2] + ".sha256list", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print(len(out), "members")
