"""Beside card H-HACT2-22, no marks, written after its result was known: where do the points go when acceleration and yaw rate are set to 0? usage: ARM=Tf0 python ego_lean.py"""
import glob, sys
import numpy as np
sys.argv = [sys.argv[0]]
from ego_copy2 import ARM, D2_, W, picks, sc
from ego_read2 import boot
P = {k: v for k, v in np.load(W + "pack2_d.npz").items() if k in ("log", "cmd", "v0", "a0", "yr", "key", "terms", "fan", "pick")}
f = [np.load(q) for q in sorted(glob.glob(D2_ + "run?.npz"))]; I = np.concatenate([q["I"] for q in f]); a = np.argsort(I); I = I[a]
p = {c: np.concatenate([q[f"pick{c}"] for q in f])[a] for c in range(5)}; lg = P["log"].astype(str)[I]; T = P["terms"]
s = {c: sc(T[I, p[c]].astype(float)) for c in p}; c = 2; d = s[c] - s[0]; a0, yr, v0 = P["a0"][I], P["yr"][I], P["v0"][I]
print(ARM, "scenes", len(I), "loss without the two", boot(lg, lambda r: d[r].mean()))
print("terms (no collision, road, distance, comfort, progress), points x100: as it is", (100 * T[I, p[0]].mean(0)).round(2).tolist(), "| without", (100 * T[I, p[c]].mean(0)).round(2).tolist())
for t, m in (("brakes, a below -0.5", a0 < -.5), ("a between -0.5 and 0.5", abs(a0) <= .5), ("speeds up, a over 0.5", a0 > .5), ("turns, yaw rate over 0.05", abs(yr) > .05), ("straight, yaw rate under 0.05", abs(yr) <= .05), ("neither (|a| <= 0.5, |yaw rate| <= 0.05)", (abs(a0) <= .5) & (abs(yr) <= .05)), ("stands, under 0.5 m/s", v0 < .5)):
    print(f"{t:45s} n {int(m.sum()):4d}  mean loss {boot(lg, lambda r: d[r].mean(), m)}  share of the whole loss {d[m].sum() / d.sum():.2f}  other pick {(p[c] != p[0])[m].mean():.2f}")
b = np.argsort(d); print("scenes that lose over 50 points:", int((d < -50).sum()), "that win over 50:", int((d > 50).sum())); w = d < -50; print("their acceleration", np.round(a0[w], 1).tolist()); print("their yaw rate", np.round(yr[w], 2).tolist()); print("their speed", np.round(v0[w], 1).tolist())
print("which term falls to 0 there (no collision, road, distance, comfort, progress lost over 0.3)", [(int(((T[I, p[0]] - T[I, p[c]])[w][:, j] > .3).sum())) for j in range(T.shape[2])])
