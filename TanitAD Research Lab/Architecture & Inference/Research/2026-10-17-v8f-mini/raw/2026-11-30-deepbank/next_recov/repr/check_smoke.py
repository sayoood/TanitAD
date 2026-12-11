import numpy as np, sys
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/next_recov")
z = np.load("F:/TanitAD-scratch/rollhist/deepbank/next_recov/repr/smoke/REPR_T6_s0_smoke.npz")
b = np.load("F:/TanitAD-scratch/rollhist/deepbank/next_recov/replay/REC_T6_s0.npz")
print("feat", z["feat"].shape, z["feat"].dtype, "finite", np.isfinite(z["feat"]).all(), "col sd mean", z["feat"].std(0).mean(), "max sd", z["feat"].std(0).max())
key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(b["ci"], b["t0"]))}
idx = [key[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])]
print("keys found", len(idx), "of", len(z["ci"]))
for k in ("own", "logged", "gt", "dpos"):
    print(k, "max abs diff", float(np.abs(z[k] - b[k][idx]).max()))
