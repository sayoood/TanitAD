import collections, os, sys
R = "F:/TanitAD-scratch/"
rows = []
for l in open("C:/Users/Admin/deepbank/aside_chk/unbanked.csv", encoding="utf-8"):
    k, s, p = l.rstrip("\n").split(",", 2)
    rows.append((k, int(s), p.replace("\\", "/")))
g = collections.defaultdict(list)
for k, s, p in rows:
    q = p[len(R):].split("/")
    key = "/".join(q[:3]) if len(q) > 3 else "/".join(q[:-1])
    g[key].append((s, p, k))
print("rows", len(rows), "bytes", sum(r[1] for r in rows))
for key, v in sorted(g.items(), key=lambda kv: -sum(x[0] for x in kv[1])):
    ext = collections.Counter()
    for s, p, k in v:
        ext[os.path.splitext(p)[1].lower() or "(none)"] += s
    print("%9.1f MB %5d  %s  %s" % (sum(x[0] for x in v) / 1e6, len(v), key,
          " ".join("%s:%.1f" % (e, b / 1e6) for e, b in ext.most_common(6))))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for s, p, k in sorted(v, reverse=True)[:n]:
        print("            %12d %s %s" % (s, k, p[len(R) + len(key) + 1:][:150]))
