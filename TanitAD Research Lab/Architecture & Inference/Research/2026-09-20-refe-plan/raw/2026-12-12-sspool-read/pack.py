"""Pack the DATA-SCALE cache (read-only, F:/safehead_cache) for the pod: s as float16, labels / logits float32. One file at a time (low memory)."""
import csv, hashlib, os, sys
import numpy as np
from numpy.lib.format import open_memmap
OUT = sys.argv[1]; LAB = ("tr_nc", "tr_dac", "tr_ep", "tr_ttc", "tr_c", "tr_ddc", "tr_pdms")
rows = []
for root in ("F:/safehead_cache", "F:/safehead_cache/x150"):
    for r in csv.DictReader(open(root + "/index.csv", encoding="utf-8")):
        if r["split"] in ("train", "navtrain", "heldout", "val"):
            rows.append((r["log"], r["token"], root + "/out/" + r["file"], r["split"]))
assert len({t for _, t, _, _ in rows}) == len(rows), "duplicate tokens"
rows.sort(key=lambda r: (r[0], r[1])); n = len(rows)
print("tokens", n, "logs", len({r[0] for r in rows}), "splits", {s: sum(r[3] == s for r in rows) for s in {r[3] for r in rows}})
S = open_memmap(f"{OUT}/s_f16.npy", "w+", np.float16, (n, 64, 256))
L = np.zeros((n, 64, 7), np.float32); Z = np.zeros((n, 64, 6), np.float32); P = np.zeros(n, np.int64)
byf = {}
for i, r in enumerate(rows): byf.setdefault(r[2], []).append(i)
mx = 0.0
for f, ii in byf.items():
    z = np.load(f, allow_pickle=False); tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
    j = np.array([tk[rows[i][1]] for i in ii]); s = z["s"][j]
    mx = max(mx, float(np.abs(s).max())); S[ii] = s.astype(np.float16)
    Z[ii] = z["logits"][j]; P[ii] = z["pick"][j]
    for k, nm in enumerate(LAB): L[ii, :, k] = z[nm][j]
S.flush()
np.savez(f"{OUT}/lab.npz", lab=L, logits=Z, pick=P, log=np.array([r[0] for r in rows]), token=np.array([r[1] for r in rows]))
print("max |s|", mx, "finite", bool(np.isfinite(L).all() and np.isfinite(Z).all()))
for f in ("s_f16.npy", "lab.npz"):
    h = hashlib.sha256()
    with open(f"{OUT}/{f}", "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    print("SHA", h.hexdigest(), f, os.path.getsize(f"{OUT}/{f}"))
