"""cities.py: how the training scenes are spread over the cities, against navtest's 12,146; which recorded scenes of the official training set we do not use at all. Lists and stored picks only."""
import os, glob, json
import numpy as np
H = "/home/nvidia/hact"; MC = os.environ["MC"]; NT = {"sg-one-north": 1914, "us-pa-pittsburgh-hazelwood": 2437, "us-ma-boston": 3731, "us-nv-las-vegas-strip": 4064}; L, allt = {}, set(); C = sorted(NT)
for s in ("train", "x", "d", "r1s0", "r2"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); c, l, t = z["city"].astype(str), z["log"].astype(str), z["token"].astype(str); allt |= set(t.tolist()); L.update(zip(l, c)); print("%-6s %6d scenes, %4d logs, %3d drives |" % (s, len(t), len(set(l)), len({x[:27] for x in l})), " ".join("%s %d (%.0f %%, %d logs)" % (q[:8], (c == q).sum(), 100 * (c == q).mean(), len(set(l[c == q]))) for q in C))
tot = {q: 0 for q in C}
print("navtest 12146 |", " ".join("%s %d (%.0f %%)" % (q[:8], NT[q], 100 * NT[q] / 12146) for q in C)); idx = {}
for f in glob.glob(f"{MC}/metadata/*.csv"):
    for a in open(f).read().split("\n")[1:]:
        if a.strip(): p = a.strip().split("/"); idx[p[-2]] = p[-4]
rest = {t: l for t, l in idx.items() if t not in allt}; rl = sorted(set(rest.values())); kn = [l for l in rl if l in L]; print("official training scenes with a scoring cache", len(idx), "| in none of our packs", len(rest), "scenes of", len(rl), "logs, of which logs we know", len(kn)); 
from collections import Counter
print("  by city (known logs):", Counter(L[rest[t]] for t in rest if rest[t] in L)); ul = Counter(rest[t] for t in rest if rest[t] not in L); print("  in unknown logs:", sum(ul.values()), "scenes", len(ul), "logs", list(ul.items())[:4])
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); print(s, Counter(z["city"].astype(str)))
