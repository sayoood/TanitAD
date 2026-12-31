"""Read-only. aside_from_C + aside_from_E: re-read the unreadable files in long-path form, show the test-output
folders that were matched by name, and write the exact list of files that could be deleted (PART.csv) and kept (KEEP.csv)."""
import collections, csv, hashlib, os, re
A = "C:/Users/Admin/deepbank/aside_chk/"
BLOBS = {l[:40] for l in open(A + "revlist.txt", encoding="utf-8", errors="replace")}
TMPD = re.compile(r"^(bt|bt[_0-9].*|.*_bt|.*basetemp.*|pytest[-_].*|pt2test_.*|test_.*\d+|btm)$", re.I)


def bid(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


un = list(csv.reader(open(A + "unbanked.csv", newline="", encoding="utf-8")))
res = collections.Counter()
still = {}
for c, s, p in un:
    if c != "UNREADABLE":
        still[p] = c
        continue
    try:
        with open("\\\\?\\" + p.replace("/", "\\"), "rb") as g:
            b = g.read()
        ok = bid(b) in BLOBS or bid(b.replace(b"\r\n", b"\n")) in BLOBS
        res["in git" if ok else "NOT in git"] += 1
        if not ok:
            still[p] = "UNBANKED"
            print("   not in git:", s, p[-140:])
    except OSError as e:
        res["still unreadable %s" % e.errno] += 1
        still[p] = "UNREADABLE"
print("unreadable ->", dict(res))
pt = collections.defaultdict(lambda: [0, 0, collections.Counter()])
part = keep = 0
npart = nkeep = 0
fp = open(A + "PART.csv", "w", newline="", encoding="utf-8")
fk = open(A + "KEEP.csv", "w", newline="", encoding="utf-8")
wp, wk = csv.writer(fp), csv.writer(fk)
for k, p, s, mt in csv.reader(open(A + "files.csv", newline="", encoding="utf-8")):
    if k != "F":
        continue
    s = int(s)
    q = p[len("F:/TanitAD-scratch/"):].split("/")
    if q[0] not in ("aside_from_C", "aside_from_E"):
        continue
    if "/trigger_probe2_scratch/" in p:
        continue  # already on the first list
    if p in still:
        wk.writerow((still[p], s, p)); keep += s; nkeep += 1
        continue
    wp.writerow((s, p)); part += s; npart += 1
    for i, x in enumerate(q[1:-1], 1):
        if TMPD.match(x):
            d = "/".join(q[:i + 1])
            pt[d][0] += s; pt[d][1] += 1; pt[d][2][os.path.splitext(q[-1])[1].lower()] += s
            break
fp.close(); fk.close()
print("PART %d files %d B   KEEP %d files %d B" % (npart, part, nkeep, keep))
print("test-output folders by name:", len(pt))
for d, (b, n, e) in sorted(pt.items(), key=lambda kv: -kv[1][0])[:45]:
    print("%9.1f MB %6d %s  %s" % (b / 1e6, n, d, " ".join("%s:%.0f" % (a or "-", c / 1e6) for a, c in e.most_common(4))))
