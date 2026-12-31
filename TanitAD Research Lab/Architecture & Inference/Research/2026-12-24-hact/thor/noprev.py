"""noprev.py mk | read : what the picture of half a second ago is worth. mk: a copy of D's pack in which no scene has it (the arms trained with 18 % of such scenes). read: Ma0 with and without, on the scenes that have it; and by whether a scene has pictures 1.0 and 1.5 s back. Reading only."""
import json, sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
z = dict(np.load(W + "pack2_d.npz"))
if sys.argv[1] == "mk": z["frames"] = z["frames"].copy(); z["frames"][:, 0] = -1; np.savez(W + "pack2_dnop.npz", **z); print("made"); sys.exit()
import hact_read as R1, hact2_read as R2
P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str); has = z["frames"][:, 0] >= 0
a, b = (R2.values(P, R1.pick(P["key"], np.load(W + f"infer/{n}.npz")["res"])) for n in ("Ma0_d", "Ma0_dnop")); same = np.abs(a["PDMS"] - b["PDMS"])[~has].max()
print("scenes with the older picture %d of %d; largest change where there was none %.6f" % (has.sum(), len(has), same))
u, w = (np.load(W + f"infer/{n}.npz")["sub"].astype(float) for n in ("Ma0_d", "Ma0_dnop")); fin = np.isfinite(P["key"]); y = P["terms"][..., 2] >= 1
ll = lambda q: -(np.where(y, np.log(np.clip(q[..., 2], 1e-4, 1)), np.log(np.clip(1 - q[..., 2], 1e-4, 1))))[has][fin[has]].mean()
print("with minus without:", " | ".join("%s %+.2f [%+.2f, %+.2f]" % (k, *R2.boot((a[k] - b[k])[has], log[has])) for k in ("PDMS", "NC", "DAC", "TTC", "EP", "direction", "human_m")), "| level with %.2f, without %.2f | log loss of the distance belief %.4f, %.4f" % (a["PDMS"][has].mean(), b["PDMS"][has].mean(), ll(u), ll(w)))
print("scenes without any older picture: level", round(a["PDMS"][~has].mean(), 2), "planner", round(R2.values(P, z["pick"])["PDMS"][~has].mean(), 2), "| with: planner", round(R2.values(P, z["pick"])["PDMS"][has].mean(), 2))
v = z["v0"]
for nm, m in (("standing under 0.5 m/s", v < .5), ("0.5 to 5", (v >= .5) & (v < 5)), ("over 5", v >= 5)): m = m & has; print("  ", nm, m.sum(), "PDMS %+.2f [%+.2f, %+.2f] TTC %+.2f [%+.2f, %+.2f]" % (*R2.boot((a["PDMS"] - b["PDMS"])[m], log[m]), *R2.boot((a["TTC"] - b["TTC"])[m], log[m])))
