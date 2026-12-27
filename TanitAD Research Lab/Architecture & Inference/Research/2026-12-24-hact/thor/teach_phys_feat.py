"""phys_feat.py I N: metres from every plan of D to the road users, (a) carried on at constant speed from what a teacher is told (boxes now and 0.5 s later), (b) as they really drove. CPU, reading only."""
import sys
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
from tanitad.models import hact as H1, hact2 as M
torch.set_num_threads(1); I, N = int(sys.argv[1]), int(sys.argv[2])
f = np.load(f"{H}/work2/pack2_d.npz"); z = {k: f[k] for k in ("box", "box_ok", "fan")}; T = torch.tensor(M.T_BOX, dtype=torch.float32); CAP = 6.0
SIZE = torch.tensor([(M.FRONT - M.REAR) / 2, M.HALF]); MID = (M.FRONT + M.REAR) / 2
def poses(fan):
    c = H1.resample_knots(torch.from_numpy(fan.astype(np.float32))); d = torch.diff(c, dim=-2, prepend=torch.zeros_like(c[..., :1, :]))
    return torch.cat([c, M._heading(d)[..., None], (d.norm(dim=-1) / .5)[..., None]], -1)[:, :, :8]
def near(p, box, ok):                                                           # [K, S, 4], [A, 11, 5], [A, 11] -> car itself / carried on 0.3-0.9 s; anyone / only ahead; [K, S, 4]
    e = torch.stack([p[..., 2].cos(), p[..., 2].sin()], -1); out = torch.full((*p.shape[:2], 4), CAP); st = (torch.arange(8) + 1) * .5
    if not len(box): return out
    for q in (0., .3, .6, .9):
        t = st + q; hi = torch.searchsorted(T, t - 1e-4).clamp(1, len(T) - 1); w = ((t - T[hi - 1]) / (T[hi] - T[hi - 1])).expand(len(box), -1)
        a, b, oa, ob = box[:, hi - 1], box[:, hi], ok[:, hi - 1], ok[:, hi]; w = torch.where(oa & ob, w, ob.float())
        xy = (1 - w[..., None]) * a[..., :2] + w[..., None] * b[..., :2]; n = torch.where((w > .5)[..., None], b, a); c = p[..., :2] + e * (MID + p[..., 3] * q)[..., None]
        d = M.rect_gap(c[:, None], p[:, None, :, 2], SIZE, xy[None], n[None, ..., 2], n[None, ..., 3:5] / 2).masked_fill(~(oa | ob)[None], CAP).clamp_max(CAP)          # [K, A, S]
        ahead = ((xy[None] - p[:, None, :, :2]) * e[:, None]).sum(-1) > MID
        j = 0 if q == 0 else 2
        out[..., j] = torch.minimum(out[..., j], d.amin(1)); out[..., j + 1] = torch.minimum(out[..., j + 1], d.masked_fill(~ahead, CAP).amin(1))
    return out
R = np.arange(I, len(z["fan"]), N); F = np.zeros((len(R), 2, 149, 2, 4), np.float32); V = np.zeros((len(R), 149, 8), np.float32); used = 0
for u, r in enumerate(R):
    P = poses(z["fan"][r:r + 1])[0]; b, ok = torch.from_numpy(z["box"][r].astype(np.float32)), torch.from_numpy(z["box_ok"][r].astype(bool)); V[u] = P[..., 3]
    cv = b[:, :1].repeat(1, len(T), 1); v = (b[:, 1, :2] - b[:, 0, :2]) / .5 * (ok[:, 0] & ok[:, 1])[:, None]; cv[..., :2] += v[:, None] * T[None, :, None]; okc = ok[:, :1].expand(-1, len(T))
    path = P[..., :2].reshape(-1, 2)[::3]
    for k, (bb, oo) in enumerate(((cv, okc), (b, ok))):
        far = torch.where(oo.any(1), torch.cdist(bb[..., :2].reshape(-1, 2), path).reshape(len(bb), -1, len(path)).masked_fill(~oo[..., None], 1e4).amin((1, 2)) - bb[:, 0, 3] / 2, 1e4)
        g = far < 20; used += int(g.sum()); s = near(P, bb[g], oo[g]); F[u, k] = torch.stack([s[:, :4].amin(1), s[:, 4:].amin(1)], 1)
np.savez(f"{H}/sim/phys/f{I}.npz", rows=R, F=F, V=V); print(I, len(R), "scenes, road users near a plan", round(used / 2 / len(R), 1))
