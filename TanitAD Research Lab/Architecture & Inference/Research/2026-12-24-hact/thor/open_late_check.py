import glob, os, pickle, numpy as np
R = "/home/nvidia/hact/"; NTR = os.environ["NTR"]
z = np.load(R + "open/keep/cam_127.pack.npz"); xy, ok, tok, log = z["log_xy"], z["log_ok"], z["token"].tolist(), z["log"].tolist()
D = {}
for g in set(log):
    fr = pickle.load(open(f"{NTR}/navsim_logs/trainval/{g}.pkl", "rb")); D[g] = ({f["token"]: i for i, f in enumerate(fr)}, fr)
e, n = [], 0
for i, (t, g) in enumerate(zip(tok, log)):
    at, fr = D[g]; j = at[t]; p0 = np.array(fr[j]["ego2global_translation"][:2]); q = fr[j]["ego2global_rotation"]; w, x, y, s = (q.w, q.x, q.y, q.z) if hasattr(q, "w") else q; a = np.arctan2(2 * (w * s + x * y), 1 - 2 * (y * y + s * s)); c = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    for k in range(16):
        if j + k + 1 < len(fr) and ok[i, k] and fr[j + k + 1]["timestamp"] - fr[j]["timestamp"] < (k + 1) * .5e6 + 2e5: e.append((k, np.linalg.norm(c @ (np.array(fr[j + k + 1]["ego2global_translation"][:2]) - p0) - xy[i, k])))
e = np.array(e); print("own path against the recording's poses, m, median and 99 % per step of 0.5 s:", [(int(k + 1), int((e[:, 0] == k).sum()), round(float(np.median(e[e[:, 0] == k, 1])), 3), round(float(np.quantile(e[e[:, 0] == k, 1], .99)), 3)) for k in range(16)])
def bend(xy, v):  # change of the step between neighbours, moving cars only: 0 = constant speed on a straight line
    m = v > 2; d = np.diff(np.concatenate([np.zeros((len(xy), 1, 2), xy.dtype), xy], 1), axis=1); return np.median(np.linalg.norm(np.diff(d, axis=1), axis=-1)[m], 0).round(4).tolist(), int(m.sum())
print("cam_127", bend(xy, z["v0"])); s = np.load(R + "work2/pack2_e.npz"); print("simulated", bend(s["log_xy"], s["v0"])); t = np.load(R + "work2/pack2_r1s0.npz"); print("R1", bend(t["log_xy"], t["v0"]))
b, bo = z["box"].astype(float), z["box_ok"]; dd = lambda b, bo: [round(float(np.median(np.linalg.norm(b[:, :, h + 1, :2] - b[:, :, h, :2], axis=-1)[bo[:, :, h + 1] & bo[:, :, h] & (np.linalg.norm(b[:, :, 1, :2] - b[:, :, 0, :2], axis=-1) > .5)])), 3) for h in range(10)]
print("T_BOX moves cam", dd(b, bo)); import sys; sys.path[:0] = [R + "tree_8f1e751356fe/stack", R + "tree_8f1e751356fe/stack/scripts", os.environ["SC"]]
import hact2_data as H; print("T_BOX", H.T_BOX)
