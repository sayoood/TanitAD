"""Recount of "road users outside today's 120 degrees cost at most 0.30 points" (cam_size.py): that count only looked at road users in the list at the decision, and the list stops 12 m behind the car.
Here the road user nearest to the car at the failure is taken whether or not it was in the list at the decision; one that was not is looked up in the recording itself. Reading only, no score is made anew."""
import os, pickle, sys
import numpy as np
R = "/home/nvidia/hact/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
import hact_read as R1, hact_data as D
L = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval/"
P = {k: v for k, v in np.load(R + "work2/pack2_d.npz").items() if k in ("key", "terms", "box", "box_ok", "t_fail", "fan", "log", "token")}; z = np.load(R + "work2/infer/Tf0_d.npz"); k = np.asarray(R1.pick(P["key"], z["res"])); n = np.arange(len(k)); Y = P["terms"][n, k].astype(float)
sc = 100 * Y[:, 0] * Y[:, 1] * (5 * Y[:, 4] + 5 * Y[:, 2] + 2 * Y[:, 3]) / 12; TT = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6]); tf = P["t_fail"][n, k].astype(int); fan = np.concatenate([np.zeros((len(k), 1, 2)), P["fan"][n, k]], 1).astype(float); log = P["log"].astype(str); tok = P["token"].astype(str)
g, was = np.zeros(len(k), int), []; F = np.flatnonzero((Y[:, 0] < 1) | (Y[:, 2] < 1)); last = None
for i in F[np.argsort(log[F])]:
    if log[i] != last: last = log[i]; fr = pickle.load(open(L + last + ".pkl", "rb")); tab = D.log_table(last, L); row = {f["token"]: q for q, f in enumerate(fr)}
    a = row[tok[i]]; kind = 1 if Y[i, 0] < 1 else 2; t = min(max(tf[i, kind], 1), 40) / 10; c = np.array([np.interp(t, TT, fan[i, :, q]) for q in (0, 1)]); best = None
    def at(j):
        if a + j >= len(fr): return {}
        an = fr[a + j]["anns"]; b = np.asarray(an["gt_boxes"], float).reshape(-1, 7); dy = tab["yaw"][a + j] - tab["yaw"][a]; p = D.se2_rel(tab["xy"][a], tab["yaw"][a], tab["xy"][a + j]); return {u: (p[0] + np.cos(dy) * x[0] - np.sin(dy) * x[1], p[1] + np.sin(dy) * x[0] + np.cos(dy) * x[1]) for u, x in zip(an["track_tokens"], b)}
    e, s = at(round(t * 2)), at(0)
    if not e: g[i] = 6; continue
    u = min(e, key=lambda q: np.hypot(e[q][0] - c[0] - 1.4, e[q][1] - c[1]))
    if u not in s: g[i] = 5; continue
    b = np.array(s[u]) - [1.4, 0]; d = abs(np.degrees(np.arctan2(b[1], b[0]))); g[i] = 1 if d <= 60 else 2 if d <= 87 else 3 if d <= 144 else 4
    if g[i] == 4: was.append(s[u][0])
lost = 100 - sc; w = np.unique(log); by = [np.flatnonzero(log == x) for x in w]; G = np.random.default_rng(0); draw = [np.concatenate([by[x] for x in G.integers(0, len(w), len(w))]) for _ in range(1000)]
for name, m in (("in today's 120 degrees", g == 1), ("60 to 87 degrees", g == 2), ("87 to 144", g == 3), ("behind, over 144", g == 4), ("ALL outside today's picture", (g >= 2) & (g <= 4)), ("not recorded at the decision", g == 5), ("recording over", g == 6)): x = lost * m; print(f"{name:32s} {int(m.sum()):4d} scenes, {x.mean():.2f} points {np.round(np.percentile([x[r].mean() for r in draw], [2.5, 97.5]), 2).tolist()}")
print("behind: metres ahead at the decision", np.round(sorted(was), 0).tolist())
