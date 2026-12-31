"""honest.py ARM ... : what each arm believes about the plan it picks, against the truth, on D. Reading only."""
import sys
import numpy as np
sys.path[:0] = ["/home/nvidia/hact/tree_beb3523bfc70/stack/scripts", "/home/nvidia/hact/tree_beb3523bfc70/stack"]
import hact_read as R1
H = "/home/nvidia/hact"; z = np.load(f"{H}/work2/pack2_d.npz"); T, key, d, pd = z["terms"].astype(np.float64), z["key"], z["ddc"], None; fin = np.isfinite(key); n = np.arange(len(key))
tru = np.stack([T[..., 1] >= 1, T[..., 0] >= 1, T[..., 2] >= 1, d >= 1, T[..., 4]], -1).astype(np.float64)
r = np.argsort(np.argsort(-np.where(fin, key, -1e9), 1), 1); near = fin & (r < 16)
print("%-6s %-22s %s" % ("arm", "plans", "  ".join("%-15s" % k for k in ("DAC own/true", "NC", "TTC", "DDC", "EP")) + "  EP err  TTC loss (log)"))
for a in sys.argv[1:]:
    q = np.load(f"{H}/work2/infer/{a}_d.npz"); u = q["sub"].astype(np.float64); p = R1.pick(key, q["res"])
    for nm, w in (("picked", (n, p)), ("planner's best 16", near), ("all", fin)):
        x, t = u[w], tru[w]; c = np.clip(x[..., 2], 1e-4, 1 - 1e-4)
        print("%-6s %-22s %s  %.4f  %.4f" % (a, nm, "  ".join("%6.2f/%6.2f  " % (100 * x[..., k].mean(), 100 * t[..., k].mean()) for k in range(5)), np.abs(x[..., 4] - t[..., 4]).mean(), -(t[..., 2] * np.log(c) + (1 - t[..., 2]) * np.log(1 - c)).mean()))
