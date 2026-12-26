"""pastpose.py : how far off is the car's place 0.5, 1.0 and 1.5 s ago when it is worked out from the measured speed, acceleration and turning of now? Truth: the recorded places, chained from scene to scene. Reading only."""
import json, sys, numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0]
from tanitad.models import hact2 as M
def comp(a, b): c, s = np.cos(a[2]), np.sin(a[2]); return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])
for pk, dr in (("d", "p1"), ("x", "px")):
    z = np.load(f"{H}/work2/pack2_{pk}.npz"); keys = json.load(open(f"{H}/work2/{dr}/keys.json"))["keys"]; fr, pose, ok = z["frames"], z["pose"], z["pose_ok"]
    at = {tuple(keys[fr[i, 1]]): i for i in range(len(fr))}; ego = torch.tensor(np.stack([z["v0"] / 10, z["a0"] / 3, z["yr"] / .3], -1)).float(); e = {.5: [], 1.: [], 1.5: []}; v = {.5: [], 1.: [], 1.5: []}
    P = {t: M.past_pose(ego, t).numpy() for t in e}
    for (l, p), i in at.items():
        cur, j = np.zeros(3), i
        for n, t in enumerate(e):
            if j is None or not ok[j, 0]: break
            cur = comp(cur, pose[j, 0]); d = P[t][i] - cur; e[t].append([abs(d[0]), abs(d[1]), abs(np.degrees(d[2]))]); v[t].append(z["v0"][i]); j = at.get((l, p - 1 - n))
    for t in e: q = np.array(e[t]); f = np.array(v[t]) > 5; print(pk, t, "s back, scenes", len(q), "| off ahead m: middle %.2f, 90 %% %.2f | sideways %.2f, %.2f | turn deg %.2f, %.2f | over 5 m/s ahead 90 %% %.2f" % (*np.percentile(q[:, 0], (50, 90)), *np.percentile(q[:, 1], (50, 90)), *np.percentile(q[:, 2], (50, 90)), np.percentile(q[f, 0], 90)))
