"""nulcheck.py DIR... -- files holding NUL bytes or zero length among text files (a hard restart leaves such files behind)."""
import os, sys
bad = n = 0
for d in sys.argv[1:]:
    for r, ds, fs in os.walk(d):
        ds[:] = [x for x in ds if x not in ("tmp", "out", "replay", "__pycache__")]
        for f in fs:
            if f.endswith((".py", ".md", ".json", ".cmd", ".sha256", ".txt", ".done", ".rc", ".out")):
                b = open(os.path.join(r, f), "rb").read(); n += 1
                if b"\0" in b or not b:
                    bad += 1; print("BAD", os.path.join(r, f), len(b))
print("checked", n, "bad", bad)
