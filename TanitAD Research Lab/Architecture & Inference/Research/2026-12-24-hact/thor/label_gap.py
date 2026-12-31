"""How much is there to learn from HAct 2's own plans on the training scenes: gap between its first pick and the best of its plans, and which part of the score it is lost to."""
import numpy as np
for i in (0, 1):
    z = np.load(f"/home/nvidia/hact/work2/free/free_{i}.npz"); t = z["terms"].astype(np.float64); y = 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
    b = y.argmax(1); r = np.arange(len(y)); g = y[r, b] - y[:, 0]; L = y[:, :32]; print("pack", i, "first %.2f best of 32 %.2f best %.2f" % (y[:, 0].mean(), L.max(1).mean(), y.max(1).mean()))
    print("  gap: >1 point in %.3f of scenes, >50 in %.4f; share of all lost points from >50: %.2f" % ((g > 1).mean(), (g > 50).mean(), g[g > 50].sum() / g.sum()))
    f = t[:, 0]; no = [("collision", f[:, 0] < 1), ("off the road", f[:, 1] < 1)]; rest = ~(no[0][1] | no[1][1])
    print("  lost points by cause:", {k: round(float(g[m].sum() / len(g)), 2) for k, m in no} | {"other terms": round(float(g[rest].sum() / len(g)), 2)}, "first-pick terms NC DAC TTC comfort progress", f.mean(0).round(4))
    print("  scenes whose first 32 differ by more than 1 point: %.3f" % ((L.max(1) - L.min(1)) > 1).mean())
