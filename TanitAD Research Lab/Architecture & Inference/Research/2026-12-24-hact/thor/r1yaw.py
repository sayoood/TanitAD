"""Absolute time of R1's images from the car's own turning. In the cylindrical image a turn by a shifts the far scene by F*a columns. Which logged half second does the shift between two images match?"""
import json, os, sys, gzip, numpy as np
S = "/home/nvidia/hact/tree_35faff5189f7/stack/scripts"; sys.path[:0] = [os.path.dirname(S), S]
import hact_data as D
it = json.load(gzip.open(D.NTR + "inputs/navtrain_sample_inputs.json.gz"))["tokens"]
P = dict(np.load("/home/nvidia/hact/work/pack_r1s0.npz")); bank = json.load(open(D.NTR + "frame_bank/index.json"))["tokens"]
q = it[str(P["token"][0])]; print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in q.items()}); print("ego_statuses", str(q["ego_statuses"])[:900]); print("timestamps", q["timestamps_us"], "t0", P["t_us"][0])
H = np.array([[np.array(e["ego_pose"], float)[:3] for e in it[t]["ego_statuses"]] for t in P["token"].astype(str)]); print("history of one scene (x, y, heading)", H[0].round(2).tolist())
yaw = np.concatenate([H[:, :, 2], P["log_yaw"][:, :3]], 1); d = np.diff(np.unwrap(yaw, axis=1), axis=1)     # turn in [-1.5,-1] [-1,-.5] [-.5,0] [0,.5] [.5,1] [1,1.5]
use = np.flatnonzero((np.abs(d).max(1) > 0.06) & P["log_ok"][:, :3].all(1)); use = use[np.linspace(0, len(use) - 1, min(160, len(use))).astype(int)]
F = 488.92398517830253; arr = {}; M = []
def g(t, j):
    r = bank[t]
    if r["file"] not in arr: arr[r["file"]] = np.load(D.NTR + "frame_bank/" + r["file"], mmap_mode="r")
    x = np.array(arr[r["file"]][r["rows"][j]][110:200]).astype(np.float32).mean(-1); x = x - x.mean(1, keepdims=True); return x[:, 64:-64] * np.hanning(896)
for i in use:
    t = str(P["token"][i]); I = [np.fft.rfft(g(t, j), 1792, axis=1) for j in range(4)]; m = []
    for j in range(3):
        c = I[j + 1] * np.conj(I[j]); c = np.fft.irfft((c / (np.abs(c) + 1e-3)).sum(0), 1792); s = int(np.argmax(np.concatenate([c[:260], c[-260:]]))); m.append((s if s < 260 else s - 520) / F)
    M.append(m)
M = np.array(M); d = d[use]; med = lambda x: float(np.median(np.abs(x)))
print("scenes", len(use)); names = ["-1.5..-1", "-1..-0.5", "-0.5..0", "0..0.5", "0.5..1", "1..1.5"]
for j in range(3): print(f"images {j}->{j + 1}: median |shift - logged turn| in rad per logged half second", {n: round(med(M[:, j] - d[:, k]), 4) for k, n in enumerate(names)})
