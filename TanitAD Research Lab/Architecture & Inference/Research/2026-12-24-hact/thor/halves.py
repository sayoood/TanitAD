"""halves.py: the two training packs, each cut into two halves of whole DRIVES (a drive = a recording, so that no half second of the other half's drives is known) -> pack2_{train,x}.h{0,1}.npz. Scenes keep their order, and their rows in the picture files."""
import sys, numpy as np
W2 = sys.argv[1]
P = {s: dict(np.load(f"{W2}/pack2_{s}.npz")) for s in ("train", "x")}
drive = lambda l: "_".join(str(l).split("_")[:2])
allr = np.array([drive(l) for s in P for l in P[s]["log"].astype(str)]); u, c = np.unique(allr, return_counts=True)
half, size = {}, [0, 0]
for k in np.lexsort((u, -c)):                                               # largest first, each to the smaller half
    j = int(size[1] < size[0]); half[u[k]] = j; size[j] += int(c[k])
for s, p in P.items():
    n = len(p["token"]); h = np.array([half[drive(l)] for l in p["log"].astype(str)])
    for j in (0, 1):
        np.savez(f"{W2}/pack2_{s}.h{j}.tmp.npz", **{k: v[h == j] if np.ndim(v) and len(v) == n else v for k, v in p.items()})
        import os; os.replace(f"{W2}/pack2_{s}.h{j}.tmp.npz", f"{W2}/pack2_{s}.h{j}.npz")
        print("ZZHALF", s, j, int((h == j).sum()), "scenes", len({drive(l) for l in p["log"][h == j].astype(str)}), "drives", flush=True)
print("ZZHALVES_DONE", size)
