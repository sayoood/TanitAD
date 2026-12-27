"""mixb.py: exploratory, stored picks, D and R1. Bf0's beliefs about road, direction and progress with a teacher's beliefs about collision and distance: what the truth about others is worth without the teachers' handicap of half the drives in the other terms."""
import sys
import numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
for s in ("d", "r1s0"):
    z = np.load(f"{H}/work2/pack2_{s}.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); g = lambda a: np.load(f"{H}/work2/infer/{a}_{s}.npz")["sub"].astype(np.float64)
    def val(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return R2.values(P, np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9).argmax(1))
    B = g("Bf0"); T = g("Tf0"); b = val(B); K = ("PDMS", "NC", "DAC", "TTC", "EP"); f = lambda w: " | ".join("%s %+.2f [%+.2f, %+.2f]" % (k, *R2.boot(w[k] - b[k], log)) for k in K)
    def swap(o, ks): v = B.copy(); v[..., ks] = o[..., ks]; return val(v)
    mean = lambda ws: {k: np.mean([w[k] for w in ws], 0) for k in K}; O = [g("Of0"), g("Of1")]
    print("==", s, "Bf0 %.2f" % b["PDMS"].mean()); print("  teachers alone                               ", f(mean([val(o) for o in O]))); print("  Bf0 + a teacher's collision and distance     ", f(mean([swap(o, [1, 2]) for o in O]))); print("  Bf0 + Tf0's collision and distance (control) ", f(swap(T, [1, 2]))); print("  Bf0 + a teacher's road (the handicap)        ", f(mean([swap(o, [0]) for o in O])))
