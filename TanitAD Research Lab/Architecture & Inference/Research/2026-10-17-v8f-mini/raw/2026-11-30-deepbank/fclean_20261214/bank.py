"""Read-only: for every listed file say whether its bytes are in the mirror's reachable history (raw, LF-folded or CRLF),
a Python cache, a pytest temp file, or UNBANKED.   python -I bank.py <files.csv> <out.csv>"""
import collections
import csv
import hashlib
import os
import re
import sys
import zipfile  # noqa: F401  (kept: only names are used below)

SRC, OUT = sys.argv[1], sys.argv[2]
REV = "C:/Users/Admin/deepbank/aside_chk/revlist.txt"
BLOBS = set()
for ln in open(REV, encoding="utf-8", errors="replace"):
    BLOBS.add(ln[:40])
TMPD = re.compile(r"^(bt|bt[_0-9].*|.*_bt|.*basetemp.*|pytest[-_].*|pt2test_.*|test_.*\d+|btm)$", re.I)


def bid(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


tot, cnt = collections.Counter(), collections.Counter()
rows = []
with open(SRC, newline="", encoding="utf-8") as f:
    for k, p, size, mt in csv.reader(f):
        if k != "F":
            continue
        size = int(size)
        rel = p[len("F:/TanitAD-scratch/"):].split("/")
        parts = rel[1:-1]
        if any(TMPD.match(x) for x in parts):
            c = "PYTEST"
        elif "__pycache__" in parts or p.endswith((".pyc", ".pyo")):
            c = "CACHE"
        elif size == 0:
            c = "EMPTY"
        elif size > 600_000_000:
            c = "BIG"
        else:
            try:
                with open(p, "rb") as g:
                    b = g.read()
            except OSError as e:
                c = "UNREADABLE"
                b = None
            if b is not None:
                if bid(b) in BLOBS:
                    c = "GIT"
                elif size < 20_000_000 and b"\r\n" in b and bid(b.replace(b"\r\n", b"\n")) in BLOBS:
                    c = "GIT-CRLF"
                else:
                    c = "UNBANKED"
        key = "/".join(rel[:3]) if len(rel) > 3 else "/".join(rel[:2])
        tot[(key, c)] += size
        cnt[(key, c)] += 1
        if c in ("UNBANKED", "BIG", "UNREADABLE"):
            rows.append((c, size, p))
rows.sort(key=lambda r: -r[1])
with open(OUT, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(rows)
keys = sorted({k for k, _ in tot}, key=lambda k: -sum(v for (a, _), v in tot.items() if a == k))
for k in keys:
    print("%-62s" % k, "  ".join("%s %.1fMB/%d" % (c, tot[(k, c)] / 1e6, cnt[(k, c)]) for c in
                               ("PYTEST", "CACHE", "EMPTY", "GIT", "GIT-CRLF", "UNBANKED", "BIG", "UNREADABLE") if cnt[(k, c)]))
print("TOTAL", {c: round(sum(v for (_, b), v in tot.items() if b == c) / 1e9, 3) for c in {c for _, c in tot}})
print("DONE")
sys.exit(0)
