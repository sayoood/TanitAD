"""gapgen.py ARM ... : the same arm on scenes it was trained on (tr4k) and on held-out drives (d), by its own rule. Points left on the table = best plan minus pick. Reading only."""
import sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("tr4k", "d"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; T = z["terms"].astype(np.float64); fin = np.isfinite(z["key"]); n = np.arange(len(fin)); city = z["city"].astype(str)
    pd = np.where(fin, 100 * T[..., 0] * T[..., 1] * (5 * T[..., 4] + 5 * T[..., 2] + 2 * T[..., 3]) / 12, -1); best = pd.max(1); tru = np.stack([T[..., 1] >= 1, T[..., 0] >= 1, T[..., 2] >= 1, z["ddc"] >= 1, T[..., 4]], -1).astype(float)
    pl = z["pick"]; print("%-5s scenes %d planner %.2f best %.2f left %.2f | mean plan %.2f" % (s, len(n), pd[n, pl].mean(), best.mean(), (best - pd[n, pl]).mean(), pd[fin].mean()))
    for a in sys.argv[1:]:
        q = np.load(f"{H}/work2/infer/{a}_{s}.npz"); p = R1.pick(z["key"], q["res"]); v = R2.values(P, p); own = q["sub"].astype(float)[n, p]; u = np.clip(q["sub"].astype(float)[..., 2][fin], 1e-4, 1 - 1e-4); t = tru[..., 2][fin]
        print("  %-5s PDMS %.2f left %.2f NC %.2f DAC %.2f TTC %.2f EP %.2f direction %.2f | believes DAC %.2f NC %.2f TTC %.2f EP %.2f | TTC log loss, all plans %.4f" % (a, v["PDMS"].mean(), (best - pd[n, p]).mean(), *(v[k].mean() for k in ("NC", "DAC", "TTC", "EP", "direction")), *(100 * own[:, k].mean() for k in (0, 1, 2, 4)), -(t * np.log(u) + (1 - t) * np.log(1 - u)).mean()),
              "| left by city", {str(c): round(float((best - pd[n, p])[city == c].mean()), 2) for c in np.unique(city)})
