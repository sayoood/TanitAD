"""lead_rows.py FREER1.out : rows on the room to the road user ahead whose interval leaves out 0; the family reader prints them without a verdict"""
import re, sys
k = None
for l in open(sys.argv[1], encoding="utf-8"):
    if l.startswith("== "): k = l[3:40].split("|")[0].strip(); print("==", k); continue
    m = re.match(r"\s+(\S.*?/)?(\S*distance_keeping/slices/(\S+?)/metrics/(\S+)) (\S+) \[(\S+), (\S+)\] n (\d+)", l)
    if k and m:
        d, lo, hi = (float(m[i]) for i in (5, 6, 7))
        if lo > 0 or hi < 0: print("  ", "less room" if d < 0 else "more room", m[3], m[4], f"{d:+.3g} [{lo:+.3g}, {hi:+.3g}] n {m[8]}")
