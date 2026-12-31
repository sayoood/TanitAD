"""cmp_rec.py A.npz B.npz [N0 N1] -- bitwise compare the rows N0..N1 of two replay records (or of a record and a preroll_offsets file)"""
import sys
import numpy as np
a, b = (np.load(p, allow_pickle=True) for p in sys.argv[1:3])
n0, n1 = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 3 else (0, len(a["ci"]))
A = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(a["ci"], a["t0"]))}
sel = np.arange(len(b["ci"])) if "kind" not in b.files else np.flatnonzero(b["kind"] == "model")
B = {(int(b["ci"][i]), int(b["t0"][i])): i for i in sel}
keys = list(A)[n0:n1]
miss = [k for k in keys if k not in B]
print("rows", len(keys), "missing in B", len(miss), "n A", len(A), "n B", len(B), "same order", list(A)[n0:n1] == list(B)[n0:n1])
for c in [c for c in a.files if c in b.files and c not in ("ci", "t0", "build", "argv_txt", "ckpt", "calls", "keyed_calls", "n_bad", "kind")]:
    x = np.asarray([a[c][A[k]] for k in keys if k in B], np.float64)
    y = np.asarray([b[c][B[k]] for k in keys if k in B], np.float64)
    d = np.abs(x - y)
    print(f"  {c}: equal rows {int((d.reshape(len(d), -1).max(1) == 0).sum())} of {len(d)}, max |d| {d.max():.3g}")
