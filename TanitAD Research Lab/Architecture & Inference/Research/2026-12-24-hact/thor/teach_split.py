"""split.py: exploratory, stored picks. (1) What the "truth about progress" of limits.py is made of: NAVSIM's EP of a plan that leaves the road or hits someone is 0, so it also tells about road and collision. (2) What averaging arms brings."""
import sys
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
torch.set_num_threads(3)
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); prog, ref = z["prog"].astype(np.float64), z["ref"].astype(np.float64)[:, None]
    def rule(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
    val = lambda u: R2.values(P, rule(u).argmax(1)); f = lambda w, b: "PDMS %.2f, %+.2f [%+.2f, %+.2f] | EP %+.2f TTC %+.2f NC %+.2f DAC %+.2f" % (w["PDMS"].mean(), *R2.boot(w["PDMS"] - b["PDMS"], log), *((w[k] - b[k]).mean() for k in ("EP", "TTC", "NC", "DAC")))
    q = np.load(f"{H}/work2/infer/Bf0_{s}.npz"); u = q["sub"].astype(np.float64); b = val(u); m = np.maximum(prog, ref); epf = np.where(m > 5, np.clip(prog, 0, None) / np.maximum(m, 1e-6), 1.0); good = (t[..., 0] * t[..., 1]) > 0; e = lambda x: np.concatenate([u[..., :4], x[..., None]], -1)
    print("==", s, "true EP is 0 for %.1f %% of the plans that fail road or collision; for the others my formula is off by %.4f on average" % (100 * (t[..., 4][~good & fin] == 0).mean(), np.abs(epf - t[..., 4])[good & fin].mean()))
    print("  true EP as before (0 for plans that fail)    ", f(val(e(t[..., 4])), b)); print("  true limit and true progress, failure unknown", f(val(e(epf)), b)); print("  own EP, set to 0 where the plan fails        ", f(val(e(np.where(good, u[..., 4], 0))), b))
    if s == "d" or s == "r1s0":
        for A in ("Bf0 Tf0", "Bf0 Tf0 Xf0", "Bf0 Tf0 Xf0 Mf0", "Of0 Of1", "Bf0 Tf0 Xf0 Of0 Of1"):
            v = np.mean([np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64) for a in A.split()], 0); one = np.mean([val(np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64))["PDMS"].mean() for a in A.split()]); print("  average of %-22s (alone %.2f on average) against Bf0:" % (A, one), f(val(v), b), flush=True)
