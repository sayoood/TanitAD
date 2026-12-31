"""Does any column that knows the future reach HAct's choice? The navtest pack is rewritten with every such column scrambled between scenes (true scores, driven path, human plan, lead track, boxes);
the residuals must stay what they were. Second arm: the same with the present speed scrambled, which IS an input, so the probe must see a change. usage: blind.py (GPU, 960 scenes)"""
import os, subprocess, sys, numpy as np
H = "/home/nvidia/hact/"; N = H + "work_nt/"; T = open(H + "TREE_NT").read().strip(); D = N + "blind/"; os.makedirs(D, exist_ok=True)
z = dict(np.load(N + "pack_nts0.npz")); n = len(z["token"]); s = np.sort(np.random.default_rng(1).choice(n, 960, replace=False)); q = {k: v[s] for k, v in z.items()}; p = np.random.default_rng(2).permutation(960)
future = [k for k in q if k not in ("token", "log", "fan", "key", "pick", "v0", "a0", "yr", "cmd", "frames")]; print("scrambled:", future)
A = {**q, **{k: q[k][p] for k in future}}; A["terms"] = np.random.default_rng(3).uniform(size=q["terms"].shape).astype(np.float32); B = {**A, "v0": q["v0"][p]}
ps = []
for name, k in (("plain", q), ("future_scrambled", A), ("speed_scrambled", B)):
    np.savez(D + name + ".npz", **k)
    ps.append(subprocess.Popen([sys.executable, T + "/stack/scripts/hact_read.py", "infer", "--ckpt", H + "runs/PL0/final.pt", "--pack", D + name + ".npz", "--feats", N + "p26x64/feats.npy", "--pfeats", N + "p26x64/pfeats.npy", "--out", D + "res_" + name + ".npz", "--device", "cuda"], env=dict(os.environ, PYTHONPATH=T + "/stack"), stdout=subprocess.DEVNULL))
assert not any(p.wait() for p in ps)
full = np.load(N + "infer/PL0_nts0.npz")["res"][s]; R = {k: np.load(D + f"res_{k}.npz")["res"] for k in ("plain", "future_scrambled", "speed_scrambled")}; ok = np.isfinite(q["key"])
from importlib import util
std = lambda key: (lambda x, m: np.where(m, (x - (x * m).sum(1, keepdims=True) / m.sum(1, keepdims=True)), -np.inf))(np.where(np.isfinite(key), key, 0), np.isfinite(key))
sd = np.array([q["key"][i][ok[i]].std(ddof=1) for i in range(960)])[:, None]; pick = lambda r: (std(q["key"]) / sd + r.astype(float).sum(-1)).argmax(1)
for k, r in R.items(): print(f"{k:18s} largest change of a residual against the full run {np.abs(np.where(ok[..., None], r - full, 0)).max():.5f} | picks changed {100 * (pick(r) != pick(full)).mean():.2f} %")
