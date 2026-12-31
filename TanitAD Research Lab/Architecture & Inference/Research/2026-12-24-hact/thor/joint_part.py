"""Marks A to D of card H-HACT2-15 as soon as work2/infer/Jf0_d.npz is there: joint_read's own functions, nothing changed. The full judge runs later in the chain."""
import json, sys
sys.path.insert(0, "/home/nvidia/hact"); sys.argv = ["joint_read.py", "Jf0", "Tf0"]
import numpy as np
import joint_read as J
P, S, T = J.pack("d"), J.z(f"{J.I}/Jf0_d.npz"), J.z(f"{J.I}/Tf0_d.npz"); assert np.array_equal(S["token"], P["token"]) and np.array_equal(T["token"], P["token"])
log = P["log"].astype(str); a, b = J.R2.values(P, J.pick(S)), J.R2.values(P, J.R1.pick(P["key"], T["res"]))
d = {k: J.boot_n(a[k] - b[k], log) for k in a}
print("Tf0 %.2f Jf0 %.2f" % (b["PDMS"].mean(), a["PDMS"].mean()))
for k, v in d.items(): print(f"  {k:8s} {np.nanmean(b[k]):8.2f} -> {np.nanmean(a[k]):8.2f}  {J.f3(v)}{' separated' if v[1] > 0 or v[2] < 0 else ''}")
print("A", bool(d["PDMS"][0] >= -0.2 and d["PDMS"][1] >= -0.5))
tr = [({k: np.load(f"{J.W}/pack2_{n}.npz")[k] for k in ("cmd", "v0")}, J.z(f"{J.LAB}/lev_{n}.npz")) for n in ("train", "x")]; L = J.z(f"{J.LAB}/lev_d.npz")
o = J.levels("D", P, L, S, J.Blind(tr), "d", log); print("B", all(o[f"place_{t}s"]["model_minus_table_m"][2] < 0 for t in (10, 20, 30)), "C", o["next"]["right_minus_table"][1] > 0, "D", all(o[k]["mean_over_names"]["difference"][1] > 0 for k in ("lat", "lon")))
