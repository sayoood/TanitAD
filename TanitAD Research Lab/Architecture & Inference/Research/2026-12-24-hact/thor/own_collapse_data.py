"""a small set of real scenes for the CPU check: 720 to learn from, 64 of other drives to look at"""
import sys
H = "/home/nvidia/hact"; T = H + "/q/tree/stack"; sys.path[:0] = [T + "/scripts", T]
import numpy as np, torch
import hact2_train as TR
W = H + "/work2"; d = TR.Scenes(W + "/pack2_train.npz", W + "/p1/cells.npy", "cpu", limit=4000)
log = d.log.astype(str); names = sorted(set(log)); test = set(names[::8]); g = np.random.default_rng(1)
te = np.array([i for i in range(d.n) if log[i] in test]); tr = np.array([i for i in range(d.n) if log[i] not in test])
out = {}
for n, r in (("tr", g.permutation(tr)[:720]), ("te", g.permutation(te)[:64])):
    r = torch.as_tensor(r); parts = [d.batch(r[i:i + 40], d.choose(r[i:i + 40], 8, 8, torch.Generator().manual_seed(i)), 6) for i in range(0, len(r), 40)]
    out[n] = {k: torch.cat([q[k] for q in parts]) for k in parts[0] if torch.is_tensor(parts[0][k])}
    out[n]["cells"] = out[n]["cells"].half()
torch.save(out, H + "/q/small.pt"); print("ZZMK", {k: tuple(v.shape) for k, v in out["tr"].items()})
