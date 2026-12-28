"""cam_need.py: which cameras would have seen what HAct 2's bad picks hit? Scenes of D whose adopted pick (Tf0) fails the collision or the distance check; the road user nearest to the car's outline at the step where the check fails;
where that road user stood at the moment of the decision, as a bearing from the car. Boxes are labels, read here only. Also: road users within 30 m by bearing, all scenes. Processor, reading only."""
import os, sys, json
import numpy as np
R = "/home/nvidia/hact/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
import hact_read as R1
P = np.load(R + "work2/pack2_d.npz"); z = np.load(R + "work2/infer/Tf0_d.npz"); k = np.asarray(R1.pick(P["key"], z["res"])); n = np.arange(len(k)); Y = P["terms"][n, k].astype(float); sc = 100 * Y[:, 0] * Y[:, 1] * (5 * Y[:, 4] + 5 * Y[:, 2] + 2 * Y[:, 3]) / 12
TB = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]); TT = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6]); box, ok, tf = P["box"].astype(float), P["box_ok"], P["t_fail"][n, k].astype(int)      # box: x, y, heading, and the rest; t_fail in tenths: DAC, NC, TTC, DDC
print("box columns, first car:", box[0, 0, 0], "| kinds", np.unique(P["kind"], return_counts=True))
fan = np.concatenate([np.zeros((len(k), 1, 2)), P["fan"][n, k]], 1).astype(float)
def bearing(xy): return np.degrees(np.arctan2(xy[..., 1], xy[..., 0]))
def group(b, r):
    a = abs(b); return np.select([a <= 60, a <= 90, a <= 125], ["front 120 (used now)", "60 to 90 to the side", "90 to 125 to the side"], "behind")
out = {}
for name, col, kind in (("collision", 0, 1), ("too close", 2, 2)):
    f = np.flatnonzero(Y[:, col] < 1); res = []
    for i in f:
        t = min(max(tf[i, kind], 1), 40) / 10; c = np.array([np.interp(t, TT, fan[i, :, q]) for q in (0, 1)]); j = np.abs(TB - t).argmin(); a = np.flatnonzero(ok[i, :, j] & ok[i, :, 0])
        if not len(a): res.append(("nobody in the list", 0, 0)); continue
        d = np.linalg.norm(box[i, a, j, :2] - c - [1.4, 0], axis=1); q = a[d.argmin()]; b0 = box[i, q, 0, :2] - [1.4, 0]; res.append((str(group(bearing(b0), 0)), float(d.min()), float(np.hypot(*b0))))
    g = np.array([r[0] for r in res]); lost = (100 - sc[f]); print(f"\n{name}: {len(f)} of {len(k)} scenes, {lost.sum() / len(k):.2f} points of the mean")
    for u in np.unique(g): m = g == u; print(f"   {u:24s} {m.sum():4d} scenes, {lost[m].sum() / len(k):.2f} points; at the failure {np.median([r[1] for r, w in zip(res, m) if w]):.1f} m away, at the decision {np.median([r[2] for r, w in zip(res, m) if w]):.1f} m"); out[f"{name}, {u}"] = [int(m.sum()), round(float(lost[m].sum() / len(k)), 3)]
b0 = box[:, :, 0, :2] - [1.4, 0]; near = ok[:, :, 0] & (np.hypot(b0[..., 0], b0[..., 1]) < 30); g = group(bearing(b0), 0); print("\nroad users within 30 m now, share by where they are:", {str(u): round(float((g[near] == u).mean()), 3) for u in np.unique(g)})
print("points lost by the picks in all: %.2f" % (100 - sc.mean())); json.dump(out, open(R + "p/ego/cam_need.json", "w"), indent=1); print("ZZCAMNEED done")
