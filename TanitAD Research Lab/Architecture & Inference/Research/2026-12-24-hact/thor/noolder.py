"""noolder.py mk | read : does La0 use the pictures of 1.0 and 1.5 s ago? mk: D's pack without them. read: La0 with and without them, and without the picture of 0.5 s ago too, on the scenes that have both. Reading only."""
import sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_a99f0a33c00d/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
z = dict(np.load(W + "pack2_d_o.npz"))
if sys.argv[1] == "mk":
    z["older"] = np.full_like(z["older"], -1); np.savez(W + "pack2_dnold.npz", **z); print("made"); sys.exit()
import hact_read as R1, hact2_read as R2
P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = z["log"].astype(str); m = (z["older"] >= 0).all(1); fin = np.isfinite(P["key"]); y = P["terms"][..., 2] >= 1
N = ("La0_d", "La0_dnold", "Ma0_d"); V = {n: R2.values(P, R1.pick(P["key"], np.load(W + f"infer/{n}.npz")["res"])) for n in N}; U = {n: np.load(W + f"infer/{n}.npz")["sub"].astype(float) for n in N}
ll = lambda q, j, t: -(np.where(t, np.log(np.clip(q[..., j], 1e-4, 1)), np.log(np.clip(1 - q[..., j], 1e-4, 1))))[m][fin[m]].mean()
print("scenes", m.sum(), "| same where there is none:", float(np.abs(U["La0_d"] - U["La0_dnold"])[(z["older"] < 0).all(1)][fin[(z["older"] < 0).all(1)]].max()))
for a, b in (("La0_d", "La0_dnold"), ("La0_dnold", "Ma0_d")): print(a, "minus", b, " | ".join("%s %+.2f [%+.2f, %+.2f]" % (k, *R2.boot((V[a][k] - V[b][k])[m], log[m])) for k in ("PDMS", "NC", "DAC", "TTC", "EP", "direction", "human_m")))
print("log loss of the distance belief", {n: round(ll(U[n], 2, y), 4) for n in N}, "road", {n: round(ll(U[n], 0, P["terms"][..., 1] >= 1 if False else P["terms"][..., 0] >= 1), 4) for n in N})
