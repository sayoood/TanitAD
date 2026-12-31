"""known_check.py <new verdict> <landed verdict> -- the reader on this machine must reproduce the landed R10-H s0 numbers exactly (reads, paired rows, guards, CAP slices)."""
import json
import math
import sys

n, o = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}/{i}")
    else:
        yield p, x


bad, cnt = [], 0
for key in ("reads_x100", "paired_all_tokens", "metric_guard", "cap_guard", "cap_slices", "pi_list_every_separated_worse_row"):
    a, b = dict(flat(n.get(key))), dict(flat(o.get(key)))
    if set(a) != set(b):
        bad.append((key, "key sets differ", len(set(a) ^ set(b))))
        continue
    for k in a:
        cnt += 1
        x, y = a[k], b[k]
        if isinstance(x, float) or isinstance(y, float):
            if not (x == y or (x is not None and y is not None and math.isclose(x, y, rel_tol=0, abs_tol=1e-9))):
                bad.append((key + k, x, y))
        elif x != y:
            bad.append((key + k, x, y))
print("values compared", cnt, "different", len(bad), bad[:5])
print("deltas new", n["reads_x100"]["delta"], "landed", o["reads_x100"]["delta"])
print("ZZKNOWN_PASS" if cnt > 500 and not bad else "ZZKNOWN_FAIL")
