"""Are the model's chances honest? Own chance of NC and DAC over all plans against the truth, in tenths, on training scenes and D. Reading only."""
import sys
import numpy as np
H = "/home/nvidia/hact"
for s in ("train", "d"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); T, key, d = z["terms"].astype(np.float64), z["key"], z["ddc"]; fin = np.isfinite(key); u = np.load(f"{H}/work2/infer/{sys.argv[1]}_{s}.npz")["sub"].astype(np.float64)
    r = np.argsort(np.argsort(-np.where(fin, key, -1e9), 1), 1)
    for nm, a, t in (("NC", u[..., 1], T[..., 0] >= 1), ("DAC", u[..., 0], T[..., 1] >= 1), ("TTC", u[..., 2], T[..., 2] >= 1), ("DDC", u[..., 3], d >= 1)):
        for who, w in (("all plans", fin), ("planner's best 16", fin & (r < 16))):
            x, y = a[w], t[w]; o = np.argsort(x); print("%-5s %-4s %-18s kept %.3f own %.3f |" % (s, nm, who, y.mean(), x.mean()), " ".join("%.2f/%.2f" % (x[j].mean(), y[j].mean()) for j in np.array_split(o, 10)))
