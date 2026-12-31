"""gapfeat.py : how far simulated pictures lie from recorded ones in the numbers the arm Xf0 reads (encoder as published, 26 x 64 patches x 96), and what a fixed correction does. CPU. EXPLORATORY.
Classifier 'simulated or recorded' on one picture (mean and spread of its patches per image third), fitted on one half of the drives, read on the other. Control: recorded training drives against recorded D drives must read about 0.5 to 0.7 (other places), and a shuffled label 0.5."""
import json, sys, time
import numpy as np, torch
torch.set_num_threads(4); W = "/home/nvidia/hact/work2/"; rng = np.random.default_rng(0); t0 = time.time()
dv = lambda L: np.array(["_".join(x.split("_")[:2]) for x in L.astype(str)])
def get(d, s, n, keep=None):
    z = np.load(W + f"pack2_{s}.npz"); g = dv(z["log"]); i = np.arange(len(g)) if keep is None else np.flatnonzero(np.isin(g, keep)); i = np.sort(rng.permutation(i)[:n]); f = z["frames"][i, 0]; o = np.argsort(f); c = np.load(W + d + "/cells.npy", mmap_mode="r"); a = np.empty((len(i), 1664, 96), np.float32)
    for q in np.array_split(o, 40): a[q] = c[f[q]]
    return a, g[i], z["t_us"][i]
S, gs, ts = get("pheldx_c", "heldx", 1200); T, gt, tt = get("p1", "train", 1200, np.unique(gs)); D, gd, td = get("p1", "d", 1200); print("read %.0f s" % (time.time() - t0), S.shape, T.shape, D.shape, "drives", len(set(gs)), len(set(gt)), len(set(gd)))
def pool(a): b = a.reshape(len(a), 26, 64, 96); p = [b[:, i:j] for i, j in ((0, 9), (9, 17), (17, 26))]; return np.concatenate([x.mean((1, 2)) for x in p] + [x.std((1, 2)) for x in p], 1)
def auc(y, p): r = np.argsort(np.argsort(p)) + 1.; a, b = y.sum(), (1 - y).sum(); return (r[y > 0].sum() - a * (a + 1) / 2) / (a * b)
def told(A, ga, B, gb, shuffle=False):
    X = np.concatenate([pool(A), pool(B)]); y = np.r_[np.ones(len(A)), np.zeros(len(B))]; g = np.r_[ga, gb]; u = np.unique(g); h = np.isin(g, rng.permutation(u)[:len(u) // 2]); y = rng.permutation(y) if shuffle else y; r = []
    for tr in (h, ~h):
        m, s = X[tr].mean(0), X[tr].std(0) + 1e-6; q = (X - m) / s; q = np.c_[q, np.ones(len(q))]; w = np.linalg.solve(q[tr].T @ q[tr] + 50. * np.eye(q.shape[1]), q[tr].T @ (2 * y[tr] - 1)); r.append(auc(y[~tr], q[~tr] @ w))
    return np.mean(r)
print("told apart, picture by picture (area under the curve)"); print("  simulated against recorded, same drives %.3f" % told(S, gs, T, gt)); print("  simulated against D                     %.3f" % told(S, gs, D, gd)); print("  recorded training against D (control)   %.3f" % told(T, gt, D, gd)); print("  shuffled labels (control)               %.3f" % told(S, gs, T, gt, True))
m = lambda a: a.reshape(-1, 96).mean(0); sd = lambda a: a.reshape(-1, 96).std(0)
def shift(A, B): z = (m(A) - m(B)) / sd(B); r = sd(A) / sd(B); return "mean shift in spreads: middle %.3f, 90 %% %.3f, largest %.3f | spread ratio: middle %.3f, lowest %.3f, highest %.3f" % (np.median(abs(z)), np.percentile(abs(z), 90), abs(z).max(), np.median(r), r.min(), r.max())
print("numbers: simulated to recorded, same drives:", shift(S, T)); print("numbers: recorded training to D (control):  ", shift(T, D))
rows = lambda a: a.reshape(-1, 26, 64, 96); zr = (rows(S).mean((0, 2)) - rows(T).mean((0, 2))) / sd(T); zc = (rows(T).mean((0, 2)) - rows(D).mean((0, 2))) / sd(T); print("mean shift by image row, top to bottom (mean over the 96 numbers):", np.round(abs(zr).mean(1), 2).tolist()); print("   control:", np.round(abs(zc).mean(1), 2).tolist())
zc_ = (rows(S).mean((0, 1)) - rows(T).mean((0, 1))) / sd(T); print("by column, left to right:", np.round(abs(zc_).mean(1), 2)[::4].tolist())
# fixed corrections, fitted on one half of the drives (simulated and recorded), read on the other
u = np.unique(gs); h = rng.permutation(u)[:len(u) // 2]; a, b = np.isin(gs, h), np.isin(gt, h); eps = 1e-6
def per(ax): f = lambda x: (rows(x).mean(ax, keepdims=True), rows(x).std(ax, keepdims=True) + eps); (ms, ss), (mt, st) = f(S[a]), f(T[b]); return lambda x: ((rows(x) - ms) / ss * st + mt).reshape(x.shape).astype(np.float32)
def coral():
    x, y = S[a].reshape(-1, 96)[::7].astype(np.float64), T[b].reshape(-1, 96)[::7].astype(np.float64); r = lambda C, p: (lambda w, v: (v * np.maximum(w, 1e-6) ** p) @ v.T)(*np.linalg.eigh(C)); M = (r(np.cov(x.T), -.5) @ r(np.cov(y.T), .5)).astype(np.float32); ms, mt = x.mean(0).astype(np.float32), y.mean(0).astype(np.float32); return lambda z: (z - ms) @ M + mt
print("after a fixed correction (fitted on the other half of the drives), simulated against recorded, told apart / change made to a patch in spreads")
for n, f in (("none", lambda x: x), ("per number", per((0, 1, 2))), ("per number and image row", per((0, 2))), ("per number and patch", per((0,))), ("all numbers together (CORAL)", coral())):
    Y = f(S[~a]); print("  %-30s %.3f   %.2f" % (n, told(Y, gs[~a], T[~b], gt[~b]), np.abs((Y - S[~a]) / sd(T)).mean()))
print("%.0f s" % (time.time() - t0))
