"""ed.py -- exact-string edit helper for the hand edits of bsmr (every replacement asserts its occurrence count; nothing silent)."""
import io


def read(p):
    with io.open(p, encoding="utf-8", newline="") as f:
        return f.read()


def write(p, s):
    with io.open(p, "w", encoding="utf-8", newline="") as f:
        f.write(s)


def sub(p, old, new, n=1):
    s = read(p)
    c = s.count(old)
    assert c == n, f"{p}: expected {n} occurrence(s), found {c}: {old[:90]!r}"
    write(p, s.replace(old, new))


def between(p, start, end, new, keep_end=True):
    """replace from the first `start` up to (not including) `end` by `new`; both markers must occur exactly once"""
    s = read(p)
    assert s.count(start) == 1 and s.count(end) == 1, (p, start[:60], s.count(start), end[:60], s.count(end))
    i, j = s.index(start), s.index(end)
    assert i < j
    write(p, s[:i] + new + s[j:])
