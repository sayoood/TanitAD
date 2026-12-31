"""EXPLORATORY, post hoc. Full-detail features (26 x 64 patches) of the PRESENT frame for a random part of the scenes, reduced to 96 principal directions. Frozen encoder, inference only.
Pooling to 8 x 20 or 4 x 10 commutes with the reduction, so the three views can be compared exactly. usage: diag6_extract.py OUT_DIR"""
import json, os, sys, time
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, torch
import hact_data as HD
W, OUT, N = "/home/nvidia/hact/work", sys.argv[1], {"train": 5600, "r2": 3000}
os.makedirs(OUT, exist_ok=True)
P = {s: {k: v for k, v in np.load(f"{W}/pack_{s}.npz").items() if k in ("token", "log")} for s in N}
r = np.random.default_rng(20261224); L = sorted(set(P["train"]["log"].astype(str))); val = set(r.permutation(L)[:30])         # 30 training logs the probe never fits
lg = P["train"]["log"].astype(str); iv = np.flatnonzero(np.isin(lg[:6000], list(val))); it = np.flatnonzero(~np.isin(lg, list(val))); it = np.sort(r.choice(it, N["train"] - 600, replace=False))
iv = np.sort(r.choice(iv, min(600, len(iv)), replace=False)); i2 = np.sort(r.choice(len(P["r2"]["token"]), N["r2"], replace=False))
sets = {"fit": ("train", it), "val": ("train", iv), "r2": ("r2", i2)}
m = HD.dinov3_l("/home/nvidia/tanit-astra-research/models/dinov3_l").cuda().to(torch.bfloat16)
mean, std = torch.tensor(HD.MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(HD.STD).view(1, 3, 1, 1).cuda()
def patches(im):
    y = m.forward_features(((im.permute(0, 3, 1, 2).cuda().float() / 255 - mean) / std).to(torch.bfloat16)); return y[:, y.shape[1] - 26 * 64:].float()
def loader(s, idx):
    it = [(("", 0), ("v2ep", str(t), 0)) for t in P[s]["token"][idx]]
    return torch.utils.data.DataLoader(HD.Frames(it), batch_size=16, num_workers=8, prefetch_factor=4)
with torch.inference_mode():
    X = torch.cat([patches(im)[:, torch.randperm(1664)[:200]].reshape(-1, 1024) for _, im, _ in loader("train", it[:: len(it) // 400])]); mu = X.mean(0); X = X - mu
    ev, V = torch.linalg.eigh((X.T @ X / len(X)).double()); ev, V = ev.flip(0), V.flip(1); B = V[:, :96].float(); sd = ev[:96].sqrt().float()
    print("patches", len(X), "share of variance in 96 directions", round(float(ev[:96].sum() / ev.sum()), 4), flush=True)
    for n, (s, idx) in sets.items():
        a, k, t0 = np.zeros((len(idx), 1664, 96), np.float16), 0, time.time()
        for _, im, _ in loader(s, idx): y = (((patches(im) - mu) @ B) / sd).cpu().numpy(); a[k:k + len(y)] = y; k += len(y)
        assert k == len(idx) and np.isfinite(a).all(); np.save(f"{OUT}/{n}.npy", a); np.save(f"{OUT}/{n}_rows.npy", idx); print(n, a.shape, "logs", len(set(P[s]["log"][idx])), round(time.time() - t0), "s", flush=True)
print("ZZDIAG6_EXTRACT_DONE", flush=True)
