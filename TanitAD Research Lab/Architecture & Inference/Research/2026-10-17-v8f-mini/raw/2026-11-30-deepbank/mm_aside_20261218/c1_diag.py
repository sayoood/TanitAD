"""C1 diagnosis (RH): where do the identity smoke dumps differ from BS's banked aged s0 dumps? Per episode file, per array: max abs diff,
the index of the first differing element along axis 0. Read-only. usage: python -I -X utf8 c1_diag.py IDENT_DUMP_DIR BANKED_DUMP_DIR"""
import os, sys
import numpy as np

a_dir, b_dir = sys.argv[1], sys.argv[2]
files = sorted(f for f in os.listdir(a_dir) if f.endswith(".npz"))
print("files", len(files))
for f in files:
    A, B = np.load(os.path.join(a_dir, f), allow_pickle=False), np.load(os.path.join(b_dir, f), allow_pickle=False)
    ka, kb = set(A.files), set(B.files)
    if ka != kb:
        print(f, "KEYS DIFFER", sorted(ka ^ kb))
    rows = []
    for k in sorted(ka & kb):
        x, y = A[k], B[k]
        if x.shape != y.shape:
            rows.append(f"{k}: SHAPE {x.shape} vs {y.shape}"); continue
        if x.dtype.kind not in "fc":
            if not np.array_equal(x, y):
                rows.append(f"{k}: non-float differs")
            continue
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        if d.size == 0 or np.nanmax(np.where(np.isnan(d), 0, d)) == 0.0:
            continue
        dd = np.where(np.isnan(d), 0, d)
        first = int(np.argmax(dd.reshape(dd.shape[0], -1).max(1) > 0)) if dd.ndim else 0
        per0 = dd.reshape(dd.shape[0], -1).max(1) if dd.ndim else dd
        rows.append(f"{k}: shape {x.shape} dtype {x.dtype} max {dd.max():.3e} first_axis0 {first} axis0_max {np.array2string(per0[:12], precision=2)}")
    print(f, "identical" if not rows else "")
    for r in rows:
        print("   ", r)
