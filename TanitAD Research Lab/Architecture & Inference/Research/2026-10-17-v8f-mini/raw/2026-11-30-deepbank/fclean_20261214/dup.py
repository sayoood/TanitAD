"""Read-only: are the three frame folders byte-identical, file by file?   python -I dup.py"""
import hashlib
import os
import sys

R = "F:/TanitAD-scratch/c_moved_20261103/box2_ship/v8floraar2_frames_"
S = []
for d in ("10250614", "10250655", "10250735"):
    h = {}
    for w, _, fs in os.walk(R + d):
        for f in fs:
            p = os.path.join(w, f)
            with open(p, "rb") as g:
                h[os.path.relpath(p, R + d)] = hashlib.sha256(g.read()).hexdigest()
    S.append(h)
for i, j in ((0, 1), (1, 2), (0, 2)):
    k = set(S[i]) | set(S[j])
    print(i, j, "files", len(k), "different:", sorted(x for x in k if S[i].get(x) != S[j].get(x)), flush=True)
print("DONE")
sys.exit(0)
