"""rmap_fit.py PASSES THREADS: a small network reads the fine road map from the encoder's stored numbers of the present picture (26 x 64 patches, 96 each), learned on training drives, written for all of D. No model of ours is trained or changed. CPU."""
import sys, glob, time
import numpy as np, torch
import torch.nn.functional as F
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
from tanitad.models import hact2 as M
E, TH = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(TH); torch.manual_seed(0); X, Y = torch.arange(2, 45, 2.), torch.arange(-60, 61) * .25; P = torch.stack(torch.meshgrid(X, Y, indexing="ij"), -1).reshape(-1, 2); HZ = (0.0, 0.15)
def load(s): q = [np.load(f) for f in sorted(glob.glob(f"{H}/sim/phys/rm_{s}_?.npz"))]; return [np.concatenate([x[k] for x in q]) for k in ("rows", "frame", "road")]
rig = torch.from_numpy(np.load(f"{H}/work2/p1/rig.npy").astype(np.float32)); cells = np.load(f"{H}/work2/p1/cells.npy", mmap_mode="r"); rt, ft, yt = load("train"); rd, fd, yd = load("d"); yt, yd = torch.from_numpy(yt), torch.from_numpy(yd)
ct = torch.from_numpy(np.stack([cells[i] for i in ft])); mu, sd = ct[::7].float().mean((0, 1)), ct[::7].float().std((0, 1)); print("scenes", len(ft), len(fd), flush=True)
def see(c, r):
    n = len(c); x = ((c.float() - mu) / sd).transpose(1, 2).reshape(n, 96, 26, 64); o = []
    for h in HZ:
        g, ok = M.project(P[None].expand(n, -1, -1), torch.full((len(P),), h), r); o += [F.grid_sample(x, g[:, None], mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0] * ok[:, None], ok[:, None].float()]
        if h == 0: a, b = (g[..., 0] + 1) * 32 * 2 * np.pi, (g[..., 1] + 1) * 13 * 2 * np.pi; o.append(torch.stack([a.sin(), a.cos(), b.sin(), b.cos()], 1))
    return torch.cat(o + [(P.T / 20)[None].expand(n, -1, -1)], 1).reshape(n, -1, 22, 121)
class Net(torch.nn.Module):
    def __init__(s, d=64): super().__init__(); s.a = torch.nn.Conv2d(96 * 2 + 2 + 4 + 2, d, 1); s.b = torch.nn.ModuleList(torch.nn.Conv2d(d, d, (3, 7), padding=(1, 3 * q), dilation=(1, q)) for q in (1, 3, 6)); s.o = torch.nn.Conv2d(d, 1, 1); s.pos = torch.nn.Parameter(torch.zeros(1, d, 22, 121))
    def forward(s, x):
        h = F.gelu(s.a(x)) + s.pos
        for b in s.b: h = h + F.gelu(b(h))
        return s.o(h)[:, 0]
m = Net(); B = 8; o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); T = E * (len(ft) // B); s = 0; t0 = time.time()
for ep in range(E):
    L = []
    for j in torch.randperm(len(ft))[:len(ft) // B * B].view(-1, B):
        for g in o.param_groups: g["lr"] = 2e-3 * min(1, s / 100) * (1 - s / T)
        l = F.binary_cross_entropy_with_logits(m(see(ct[j], rig[ft[j]])), yt[j].float()); o.zero_grad(); l.backward(); o.step(); s += 1; L.append(l.item())
    print("pass", ep, "loss %.4f" % np.mean(L[-200:]), "%.0f s" % (time.time() - t0), flush=True)
m.eval(); q = np.zeros((8424, 22, 121), np.float16); there = np.zeros(8424, bool); truth = np.zeros((8424, 22, 121), bool)
with torch.no_grad():
    for i in range(0, len(fd), 32): f = fd[i:i + 32]; q[rd[i:i + 32]] = m(see(torch.from_numpy(np.stack([cells[k] for k in f])), rig[f])).numpy()
there[rd] = True; truth[rd] = yd.numpy(); np.savez(f"{H}/sim/phys/rmap_d.npz", logit=q, there=there, road=truth); p = q[rd] > 0; w = yd.numpy()
print("D: right %.4f of the places, %.4f of those within 20 m ahead and 8 m across" % ((p == w).mean(), (p == w)[:, :10, 28:93].mean())); torch.save(m.state_dict(), f"{H}/sim/phys/rmap.pt"); print("RMAP_DONE")
