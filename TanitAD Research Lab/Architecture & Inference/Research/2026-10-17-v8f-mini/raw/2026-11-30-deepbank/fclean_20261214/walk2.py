"""Read-only: list every file of the three set-aside folders (path, size, mtime) and sum by folder and by extension."""
import collections
import csv
import os
import sys

ROOTS = ["F:/TanitAD-scratch/c_moved_20261103", "F:/TanitAD-scratch/compose_fix",
         "F:/TanitAD-scratch/c_relief_20261111"]
OUT = "C:/Users/Admin/deepbank/aside_chk/files2.csv"


def walk(root):
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            it = list(os.scandir(d))
        except OSError as e:
            yield ("ERR", d, str(e), 0)
            continue
        for e in it:
            if e.is_symlink() or os.path.isjunction(e.path):
                yield ("LINK", e.path.replace("\\", "/"), os.readlink(e.path), 0)
            elif e.is_dir(follow_symlinks=False):
                stack.append(e.path)
            else:
                s = e.stat(follow_symlinks=False)
                yield ("F", e.path.replace("\\", "/"), s.st_size, int(s.st_mtime))


n = 0
bydir, byext, links, errs = collections.Counter(), collections.Counter(), [], []
cnt = collections.Counter()
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for root in ROOTS:
        for k, p, a, b in walk(root):
            w.writerow([k, p, a, b])
            n += 1
            if k == "ERR":
                errs.append((p, a))
                continue
            if k == "LINK":
                links.append((p, a))
                continue
            rel = p[len("F:/TanitAD-scratch/"):].split("/")
            key = "/".join(rel[:3]) if len(rel) > 3 else "/".join(rel[:2])
            bydir[key] += a
            cnt[key] += 1
            byext[os.path.splitext(p)[1].lower()] += a
for k, v in bydir.most_common(70):
    print("%9.1f MB %7d  %s" % (v / 1e6, cnt[k], k))
print("EXT", [(k, round(v / 1e6, 1)) for k, v in byext.most_common(20)])
print("files", n, "total GB %.2f" % (sum(bydir.values()) / 1e9))
print("links", len(links), links[:20])
print("errs", len(errs), errs[:10])
sys.exit(0)
