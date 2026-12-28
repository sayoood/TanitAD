"""alike.py : can one picture, in the numbers an arm reads, still be told simulated or recorded once the encoder has learned on both kinds (Zf0)? Beside it the encoder that never saw a simulated picture (Tf0; its numbers for D were cleared, so only its simulated ones) and the published one. Linear classifier, fitted on one half of the drives, read on the other. Processor only."""
import os, sys
import numpy as np, torch
R = "/home/nvidia/hact/"; W = R + "work2/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; torch.set_num_threads(3)
import hact2_train as TR


def feats(pack, cells, n, seed=0):
    P = np.load(pack); i = np.sort(np.random.default_rng(seed).permutation(len(P["log"]))[:n]); d = TR.Scenes(pack, cells, "cpu"); X = []
    with torch.inference_mode():
        for j in range(0, len(i), 32): c = TR.score_inputs(d.batch(torch.as_tensor(i[j:j + 32]), None, 2))["cells"][:, 1].float(); X.append(torch.cat([c.mean((2, 3)), c.std((2, 3)), c.reshape(len(c), 96, 2, 13, 4, 16).mean((3, 5)).flatten(1)], 1).numpy())
    return np.concatenate(X), np.array(["_".join(x.split("_")[:2]) for x in P["log"][i].astype(str)])


def auc(y, p): r = np.argsort(np.argsort(p)) + 1.0; a, b = y.sum(), (1 - y).sum(); return float((r[y > 0].sum() - a * (a + 1) / 2) / (a * b))


def told(A, B, shuffle=False):
    X = np.concatenate([A[0], B[0]]); y = np.r_[np.ones(len(A[0])), np.zeros(len(B[0]))]; g = np.r_[A[1], B[1]]; rng = np.random.default_rng(1); y = rng.permutation(y) if shuffle else y; u = np.unique(g); h = rng.permutation(len(u)) % 2; f = h[np.searchsorted(u, g)]; p = np.zeros(len(y))
    for k in (0, 1):
        m = f != k; mu, sd = X[m].mean(0), X[m].std(0) + 1e-6; x = torch.tensor((X - mu) / sd, dtype=torch.float32); t = torch.tensor(y, dtype=torch.float32); w = torch.zeros(x.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); o = torch.optim.LBFGS([w, b], max_iter=60)
        def c(): o.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(x[m] @ w + b, t[m]) + 0.02 * (w ** 2).sum(); l.backward(); return l
        o.step(c); p[~m] = (x[~m] @ w + b).detach().numpy()
    return round(np.mean([auc(y[f == k], p[f == k]) for k in (0, 1)]), 4)


D = feats(W + "pack2_d.npz", W + "p1_Zf0/cells.npy", 1800); S = feats(W + "pack2_held.npz", W + "pheld_Zf0/cells.npy", 914); D0 = feats(W + "pack2_d.npz", W + "p1/cells.npy", 1800); S0 = feats(W + "pack2_held.npz", W + "pheld_c/cells.npy", 914); half = lambda A, k: tuple(q[np.unique(A[1], return_inverse=True)[1] % 2 == k] for q in A)
print("published encoder, simulated or recorded, AUC", told(S0, D0)); print("Zf0, whose encoder learned on both, AUC", told(S, D)); print("controls: shuffled labels", told(S, D, True), "| recorded against other recorded drives", told(half(D, 0), half(D, 1)))
c = lambda A, B: float(np.linalg.norm(A[0][:, :96].mean(0) - B[0][:, :96].mean(0)) / np.sqrt((A[0][:, :96].var(0) + B[0][:, :96].var(0)).sum() / 2)); print("distance of the two means in spreads: published", round(c(S0, D0), 3), "Zf0", round(c(S, D), 3)); print("ZZALIKE_DONE")
