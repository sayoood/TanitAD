"""Beside card H-HACT2-15, no marks, written after its result: the picks of Jf0 when the scores it gives with several cuts of the same picture are averaged (every fifth scene of D). Processor only."""
import sys
sys.path.insert(0, "/home/nvidia/hact"); sys.argv = ["joint_read.py", "Jf0", "Tf0"]
import numpy as np
import joint_read as J
P, C, T = J.pack("d"), J.z(f"{J.I}/Jf0_dc.npz"), J.z(f"{J.I}/Tf0_d.npz"); at = {t: i for i, t in enumerate(P["token"].tolist())}; r = np.array([at[t] for t in C["token"].tolist()]); Q = {k: v[r] for k, v in P.items()}; log = Q["log"].astype(str)
val = lambda p: J.R2.values(Q, p); base = val(J.R1.pick(Q["key"], T["res"][r])); one = val(C["one_score"].argmax(1)); f = lambda a, b, k="PDMS": J.f3(J.boot_n(a[k] - b[k], log))
print(len(r), "scenes: Tf0 %.2f, Jf0 one picture %.2f" % (base["PDMS"].mean(), one["PDMS"].mean()))
for n in (("one", "two"), ("one", "three"), ("one", "two", "three"), ("one", "two", "three", "five"), ("two", "three", "five")):
    a = val(np.mean([C[f"{x}_score"].astype(np.float64) for x in n], 0).argmax(1)); print(f"{'+'.join(n):22s} {a['PDMS'].mean():.2f} against one {f(a, one)} | against Tf0 {f(a, base)} | TTC {f(a, base, 'TTC')} DAC {f(a, base, 'DAC')} EP {f(a, base, 'EP')}")
