"""kf_diag.py -- diagnostic beside kF (decides nothing): is the 3.8e-6 m difference float32 rounding of eval-141's source join?"""
import json, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add173/s2")
import build173_s2 as B

far_lbl, _ = B.far_fn()
E = np.load(f"{B.WK}/labels/WUA_LABELS.npz", allow_pickle=True); en = [str(n) for n in E["names"]]; eg = E["Y"][:, en.index("lead_gap")]
em = {json.loads(l)["clip"]: json.loads(l) for l in open(B.EVAL_MAN)}
ze = np.load(f"{B.TW}/lead_eval139.npz", allow_pickle=True); Re = B.rows_of(ze)
d64, d32, n = [], [], 0
for j, c in enumerate(E["clips"]):
    s12 = em[str(c)]["sha12"]
    if s12 not in Re:
        continue
    m = E["clip_idx"] == j; t = E["t"][m].astype(int); T = int(em[str(c)]["n_frames"]); ix = Re[s12]
    _, gf, _ = far_lbl(ze["k"][ix], ze["has"][ix], ze["lead"][ix], ze["gap"][ix], T)
    a, b = eg[m], gf[t]
    both = np.isfinite(a) & np.isfinite(b) & ((a >= 60.0) | (b >= 60.0))
    d64 += list(np.abs(a[both] - b[both])); d32 += list(np.abs(a[both].astype(np.float32).astype(np.float64) - b[both].astype(np.float32).astype(np.float64)))
    n += int(both.sum())
out = {"n_both_ge60": n, "max_abs_diff_float64_m": float(max(d64)), "max_abs_diff_after_float32_roundtrip_m": float(max(d32)),
       "n_exact_after_float32": int((np.array(d32) == 0).sum()), "n_exact_float64": int((np.array(d64) == 0).sum())}
print(json.dumps(out)); json.dump(out, open(f"{B.OUT}/KF_DIAG.json", "w"), indent=1)
