"""Beside card H-HACT2-15, no marks, after row A was known: where Jf0 loses its 0.32 points on D, and what both models' beliefs together pick. Processor only."""
import sys
sys.path.insert(0, "/home/nvidia/hact"); sys.argv = ["joint_read.py", "Jf0", "Tf0"]
import numpy as np
import joint_read as J, inspect
print(inspect.getsource(J.pick)); print(inspect.getsource(J.R1.pick))
P, S, T = J.pack("d"), J.z(f"{J.I}/Jf0_d.npz"), J.z(f"{J.I}/Tf0_d.npz"); log = P["log"].astype(str)
print({k: v.shape for k, v in S.items()}); print({k: v.shape for k, v in T.items()})
v = lambda r: J.R2.values(P, J.R1.pick(P["key"], r)); a, b = v(S["res"]), v(T["res"]); print("check pick equal", np.array_equal(J.pick(S), J.R1.pick(P["key"], S["res"])))
d = a["PDMS"] - b["PDMS"]; v0 = P["v0"]; cmd = P["cmd"].astype(int); go = np.linalg.norm(P["log_xy"][:, 7], axis=1)
for t, m in [(f"command {c}", cmd == c) for c in np.unique(cmd)] + [(f"speed {lo}-{hi}", (v0 >= lo) & (v0 < hi)) for lo, hi in ((0, .5), (.5, 3), (3, 6), (6, 9), (9, 40))]: print(f"{t:14s} n {m.sum():5d} mean {J.f3(J.boot_n(d[m], log[m]))} share {d[m].sum() / d.sum():+.2f}")
print("lose >50:", int((d < -50).sum()), "win >50:", int((d > 50).sum()), "pick differs", float((J.pick(S) != J.R1.pick(P["key"], T["res"])).mean()))
for w in (0.25, 0.5, 0.75):
    e = v((1 - w) * T["res"] + w * S["res"]); q = {k: J.boot_n(e[k] - b[k], log) for k in ("PDMS", "NC", "DAC", "TTC", "EP")}; print("together, share of Jf0", w, "PDMS %.2f" % e["PDMS"].mean(), {k: J.f3(x) for k, x in q.items()})
