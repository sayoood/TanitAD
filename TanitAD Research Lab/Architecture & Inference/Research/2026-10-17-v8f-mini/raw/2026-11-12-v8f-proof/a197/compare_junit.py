"""a197: compare two junit XML runs per test id. argv: <before.xml> <after.xml>."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter


def load(p):
    out = {}
    for tc in ET.parse(p).getroot().iter("testcase"):
        tid = f"{tc.get('classname')}::{tc.get('name')}"
        st = "passed"
        for ch in tc:
            if ch.tag in ("failure", "error", "skipped"):
                st = {"failure": "failed", "error": "error", "skipped": "skipped"}[ch.tag]
                break
        out[tid] = st if tid not in out or out[tid] == "passed" else out[tid]
    return out


b, a = load(sys.argv[1]), load(sys.argv[2])
print("before:", dict(Counter(b.values())), "n", len(b))
print("after :", dict(Counter(a.values())), "n", len(a))
common = set(a) & set(b)
changed = sorted(t for t in common if a[t] != b[t])
print("same id, different status:", len(changed))
for t in changed:
    print(f"  {b[t]} -> {a[t]}  {t}")
new = sorted(set(a) - set(b))
print("only after:", dict(Counter(a[t] for t in new)), "n", len(new))
for t in new:
    if a[t] != "passed":
        print(f"  {a[t]}  {t}")
gone = sorted(set(b) - set(a))
print("only before:", len(gone))
for t in gone:
    print(f"  {b[t]}  {t}")
