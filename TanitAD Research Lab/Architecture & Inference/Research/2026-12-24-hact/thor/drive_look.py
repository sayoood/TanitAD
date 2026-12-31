"""drive_look.py : does the drive NAVSIM really scores (its car following the plan) explain the too-close picks that show no conflict on the plan as drawn? Reading only."""
import sys, numpy as np, torch
H = "/home/nvidia/hact"; sys.argv = sys.argv[:1]
s = open(f"{H}/cause.py", encoding="utf-8").read().split('for s in ("d", "r1s0"):')[0].replace("ARMS = sys.argv[:1], sys.argv[1:]", "ARMS = sys.argv[:1], []"); exec(s)
q = np.load(f"{H}/work2/drive/sample_d.npz"); I = q["row"]; D = q["drive"]; f = np.load(f"{H}/work2/pack2_d.npz"); z = {k: f[k][I] for k in ("box", "box_ok", "fan", "terms", "key", "t_fail", "v0", "a0", "yr")}; fin = np.isfinite(z["key"])
P = poses(z["fan"]).numpy(); d = D[..., :2] - P[..., :2]; c, si = np.cos(P[..., 2]), np.sin(P[..., 2]); al, la = (c * d[..., 0] + si * d[..., 1])[fin], (-si * d[..., 0] + c * d[..., 1])[fin]; hd = ((D[..., 2] - P[..., 2] + np.pi) % (2 * np.pi) - np.pi)[fin]
for k in (1, 3, 5, 7): print("%.1f s: along median %+.2f m, |along| 90 %% %.2f, 99 %% %.2f | aside |.| median %.2f, 90 %% %.2f, 99 %% %.2f | heading |.| median %.1f, 90 %% %.1f degrees | speed %+.2f, 90 %% %.2f m/s" % ((k + 1) / 2, np.median(al[:, k]), *np.quantile(np.abs(al[:, k]), (.9, .99)), *np.quantile(np.abs(la[:, k]), (.5, .9, .99)), *np.degrees(np.quantile(np.abs(hd[:, k]), (.5, .9))), np.median((D[..., 3] - P[..., 3])[fin][:, k]), np.quantile(np.abs((D[..., 3] - P[..., 3])[fin][:, k]), .9)))
print("start state row (x y h vx vy ax ay steer steer_rate yawrate yawacc)", q["start"][0].round(3)); S = q["start"]; print("start speed against v0", np.abs(np.hypot(S[:, 3], S[:, 4]) - z["v0"]).max(), "ax against a0", np.abs(S[:, 5] - z["a0"]).max(), "steer max", np.abs(S[:, 7]).max(), "yaw rate against yr", np.abs(S[:, 9] - z["yr"]).max())
B, O = torch.from_numpy(z["box"].astype(np.float32)), torch.from_numpy(z["box_ok"].astype(bool)); bad = z["terms"][..., 2] < 1
def nearest(X): return np.stack([near(torch.from_numpy(X[i:i + 1]).float(), B[i:i + 1], O[i:i + 1]).amin(-1)[0].numpy() for i in range(len(X))])
G0, G1 = nearest(P), nearest(D)
for nm, w in (("all plans", fin), ("planner's best 16", fin & (np.argsort(np.argsort(-np.where(fin, z["key"], -1e9), 1), 1) < 16))):
    for g, n in ((G0, "plan as drawn"), (G1, "as driven")):
        h = g <= .05; print("%-18s %-14s conflict found in %.1f %% of the too-close, %.1f %% of the others | agrees in %.2f %%" % (nm, n, 100 * h[w & bad].mean(), 100 * h[w & ~bad].mean(), 100 * (h == bad)[w].mean()))
for a in ("Ma0", "PL0"):
    r = np.load(f"{H}/work2/infer/{a}_d.npz")["res"][I]; p = R1.pick(z["key"], r); n = np.arange(len(I)); b = bad[n, p]; print(a, "too-close picks", b.sum(), "| conflict on the plan as drawn %.0f %%, as driven %.0f %%" % (100 * (G0[n, p][b] <= .05).mean(), 100 * (G1[n, p][b] <= .05).mean()), "| the drive at 4 s against the plan: along %+.2f m median, aside %.2f" % (np.median(((D[n, p, 7, :2] - P[n, p, 7, :2]) * np.stack([np.cos(P[n, p, 7, 2]), np.sin(P[n, p, 7, 2])], -1)).sum(-1)[b]), np.median(np.abs(((D[n, p, 7, :2] - P[n, p, 7, :2]) * np.stack([-np.sin(P[n, p, 7, 2]), np.cos(P[n, p, 7, 2])], -1)).sum(-1))[b])))
