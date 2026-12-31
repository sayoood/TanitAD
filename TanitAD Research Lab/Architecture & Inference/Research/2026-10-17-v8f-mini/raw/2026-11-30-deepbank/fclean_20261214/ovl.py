"""Read-only: overlay.tar members against the mirror's reachable blobs; gate_r4.tar's three inner files against the files in
gate_r4/; the loose files beside them against the same blobs.   python -I ovl.py"""
import hashlib
import io
import os
import sys
import tarfile

R = "F:/TanitAD-scratch/c_moved_20261103/qland_work/refcv7/"
BL = {}
for ln in open("C:/Users/Admin/deepbank/aside_chk/revlist.txt", encoding="utf-8", errors="replace"):
    BL[ln[:40]] = ln[41:].strip()


def bid(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def where(b):
    h = bid(b)
    if h in BL:
        return "IN GIT " + BL[h]
    h = bid(b.replace(b"\r\n", b"\n"))
    return "IN GIT (line endings) " + BL[h] if h in BL else "NOT IN GIT"


def sha(f):
    h = hashlib.sha256()
    for c in iter(lambda: f.read(1 << 22), b""):
        h.update(c)
    return h.hexdigest()


with tarfile.open(R + "gate_r4/overlay.tar") as t:
    for m in t:
        if m.isfile():
            print("overlay", m.name, m.size, where(t.extractfile(m).read()))
with tarfile.open(R + "r4/gate_r4.tar") as t:
    for m in t:
        if m.isfile():
            p = R + "gate_r4/" + os.path.basename(m.name)
            a = sha(t.extractfile(m))
            b = sha(open(p, "rb")) if os.path.exists(p) else "absent"
            print("gate_r4.tar", m.name, m.size, "same as gate_r4/ copy:", a == b, flush=True)
for d in ("gate_r4", "r4"):
    for w, _, fs in os.walk(R + d):
        for f in fs:
            p = os.path.join(w, f).replace("\\", "/")
            if os.path.getsize(p) < 50_000_000:
                print("loose", p[len(R):], os.path.getsize(p), where(open(p, "rb").read()))
for w, _, fs in os.walk(R):
    for f in fs:
        if f in ("stop_and_bind.sh", "thor_gate_runner2.py"):
            p = os.path.join(w, f)
            print("script", p[len(R):], where(open(p, "rb").read()))
print("DONE")
sys.exit(0)
