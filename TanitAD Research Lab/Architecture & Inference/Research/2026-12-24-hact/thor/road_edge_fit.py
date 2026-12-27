"""edge_fit.py: how finely the encoder's stored numbers (26 x 64 patches, 96 each) hold the road's edge. Along the line across the road at a distance ahead, every 0.2 m the numbers found there in the picture; a small network says in which 0.2 m the road ends.
Learned on training drives, read on D. Controls: the numbers of another scene (must be as bad as the constant), and the true line blurred to 1 m (must be near 0). CPU, exploratory."""
import sys, glob, time
import numpy as np, torch
import torch.nn.functional as F
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
from tanitad.models import hact2 as M
torch.set_num_threads(int(sys.argv[2])); torch.manual_seed(0); mode = sys.argv[1]; X = torch.tensor([6, 9, 12, 16, 20, 25, 30, 40.]); STEP = .2; Y = torch.arange(0, 60) * STEP + STEP / 2; G = torch.arange(-8, 60 + 8) * STEP + STEP / 2                       # a little beyond both ends
def load(s):
    q = [np.load(f) for f in sorted(glob.glob(f"{H}/sim/phys/lab_{s}_?.npz"))]; return np.concatenate([x["frame"] for x in q]), np.concatenate([x["y"] for x in q])
rig = torch.from_numpy(np.load(f"{H}/work2/p1/rig.npy").astype(np.float32)); cells = np.load(f"{H}/work2/p1/cells.npy", mmap_mode="r")
def take(s):
    f, y = load(s); c = torch.from_numpy(np.stack([cells[i] for i in f]).astype(np.float32)).half(); return c, rig[f], torch.from_numpy(y)
tr, te = take("train"), take("d"); print("scenes", len(tr[0]), len(te[0]), flush=True); mu, sd = tr[0][::7].float().mean((0, 1)), tr[0][::7].float().std((0, 1))
side = torch.tensor([1., -1.]); P = torch.stack([X[:, None, None].expand(8, 2, len(G)), (side[:, None] * G).expand(8, 2, -1)], -1).reshape(-1, 2)      # [8 * 2 * L, 2]
HZ = (0.0, 0.15, 0.6)                                                        # the ground, a kerb, what stands behind it
def see(c, r, y):
    n = len(c); x = ((c.float() - mu) / sd).transpose(1, 2).reshape(n, 96, 26, 64); o = []
    for h in HZ:
        g, ok = M.project(P[None].expand(n, -1, -1), torch.full((len(P),), h), r); s = F.grid_sample(x, g[:, None], mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]; o += [s * ok[:, None], ok[:, None].float()]
        if h == 0: a = (g[..., 0] + 1) * 32; b = (g[..., 1] + 1) * 13; o += [torch.stack([torch.sin(2 * np.pi * a), torch.cos(2 * np.pi * a), torch.sin(2 * np.pi * b), torch.cos(2 * np.pi * b)], 1)]
    d = P[:, 0][None].expand(n, -1)[:, None] / 20; w = (P[:, 1].abs()[None].expand(n, -1)[:, None]) / 6; q = torch.cat(o + [d, w, side.repeat_interleave(len(G)).repeat(8)[None].expand(n, -1)[:, None]], 1)
    return q.reshape(n, -1, 16, len(G)).transpose(1, 2).reshape(n * 16, -1, len(G))
def blur(y):                                                                 # control: the true line, one value per metre
    e = y.reshape(-1, 1); m = (G[None] < e).float().nan_to_num(0); k = torch.div(torch.arange(len(G)), 5, rounding_mode="floor"); z = torch.zeros(len(m), int(k.max()) + 1).index_add_(1, k, m) / 5; return z[:, k][:, None]
C = 96 * 3 + 3 + 4 + 3; IN = C if mode != "blur" else 1 + 1
class Net(torch.nn.Module):
    def __init__(s): super().__init__(); s.a = torch.nn.Conv1d(IN, 96, 1); s.b = torch.nn.ModuleList(torch.nn.Conv1d(96, 96, 7, padding=3 * d, dilation=d) for d in (1, 2, 4)); s.o = torch.nn.Conv1d(96, 1, 1); s.far = torch.nn.Linear(96, 1); s.pos = torch.nn.Parameter(torch.zeros(1, 96, len(G)))
    def forward(s, x):
        h = F.gelu(s.a(x)) + s.pos
        for b in s.b: h = h + F.gelu(b(h))
        return torch.cat([s.o(h)[:, 0, 8:-8], s.far(h.mean(-1))], 1)          # 60 places of 0.2 m, or further than 12 m
def inp(d, j, g=None):
    c, r, y = (v[j] for v in d)
    if mode == "blur": b = blur(y); return torch.cat([b, (G / 6).expand(len(b), 1, -1)], 1)
    if mode == "other": k = torch.randperm(len(d[0]), generator=g)[:len(j)]; c = d[0][k]
    return see(c, r, y)
m = Net(); E, B = int(sys.argv[3]), 16; o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); T = E * (len(tr[0]) // B); s = 0; t0 = time.time()
lab = lambda y: torch.where(y >= 11.99, torch.tensor(60.), (y / STEP).floor().clamp(0, 59)).nan_to_num(-1).long().reshape(-1)
for ep in range(E):
    for j in torch.randperm(len(tr[0]))[:len(tr[0]) // B * B].view(-1, B):
        for g in o.param_groups: g["lr"] = 2e-3 * min(1, s / 100) * (1 - s / T)
        t = lab(tr[2][j]); w = t >= 0; l = F.cross_entropy(m(inp(tr, j))[w], t[w]); o.zero_grad(); l.backward(); o.step(); s += 1
    print(mode, "pass", ep, "last loss %.3f" % l.item(), "%.0f s" % (time.time() - t0), flush=True)
m.eval(); q = []; gg = torch.Generator().manual_seed(5)
with torch.no_grad():
    for i in range(0, len(te[0]), 32): q.append(m(inp(te, torch.arange(i, min(i + 32, len(te[0]))), gg)).softmax(-1))
q = torch.cat(q); y = te[2].reshape(-1); near = q[:, :60]; cdf = near.cumsum(1) / near.sum(1, keepdim=True).clamp_min(1e-9); med = Y[(cdf < .5).sum(1).clamp_max(59)]; base = tr[2].reshape(-1, 8, 2); D = X.repeat_interleave(2).repeat(len(te[0]))
for lo, hi in ((6, 9), (12, 16), (20, 25), (30, 40)):
    w = (y < 11.99) & (D >= lo) & (D <= hi); er = (med[w] - y[w]).abs(); k = [i for i, v in enumerate(X.tolist()) if lo <= v <= hi]; b0 = base[:, k].reshape(-1); b0 = b0[torch.isfinite(b0) & (b0 < 11.99)].median(); e0 = (b0 - y[w]).abs(); dn = w & (y < 5); en = (med[dn] - y[dn]).abs()
    print("%-6s %2d-%2d m ahead: %5d edges | error median %.2f m, mean %.2f, within 0.25 m %.0f %%, within 0.5 m %.0f %% | edges under 5 m from the car's line: median %.2f, within 0.25 m %.0f %% | a constant: median %.2f" % (mode, lo, hi, w.sum(), er.median(), er.mean(), 100 * (er < .25).float().mean(), 100 * (er < .5).float().mean(), en.median(), 100 * (en < .25).float().mean(), e0.median()))
torch.save(dict(m=m.state_dict(), q=q.half()), f"{H}/sim/phys/edge_{mode}.pt"); print("FIT_DONE", mode)
