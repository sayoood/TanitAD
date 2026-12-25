"""Does the distance to the nearest road user, of the car carried straight on for 0-0.9 s, explain the TTC verdict? D, all plans of 700 scenes, true boxes; and the picks of an arm. Reading only."""
import sys
import numpy as np, torch
T0 = "/home/nvidia/hact/tree_30ab37c822fc/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
from tanitad.models import hact as H1, hact2 as M
import hact_read as R1
torch.set_num_threads(4); H = "/home/nvidia/hact"; f = np.load(f"{H}/work2/pack2_d.npz"); z = {k: f[k] for k in ("box", "box_ok", "box_t", "kind", "fan", "t_fail", "terms", "key")}
BACK = -1.13; L, W = (M.FRONT - BACK) / 2, M.HALF; GRID = torch.tensor([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6.])
def rect_gap(ca, ha, sa, cb, hb, sb):
    """distance between rectangles: centres [..., 2], headings [...], half sizes [..., 2]; 0 when they touch"""
    unit = torch.tensor([[1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1], [0, 1.]])
    def one(c1, h1, s1, c2, h2, s2):
        p = unit * s1[..., None, :]; dc = c1 - c2; c, s = torch.cos(h1 - h2)[..., None], torch.sin(h1 - h2)[..., None]; c0, s0 = torch.cos(h2), torch.sin(h2)
        x = (c0 * dc[..., 0] + s0 * dc[..., 1])[..., None] + c * p[..., 0] - s * p[..., 1]; y = (-s0 * dc[..., 0] + c0 * dc[..., 1])[..., None] + s * p[..., 0] + c * p[..., 1]
        return torch.stack([(x.abs() - s2[..., 0:1]).clamp_min(0), (y.abs() - s2[..., 1:2]).clamp_min(0)], -1).norm(dim=-1).amin(-1)
    return torch.minimum(one(ca, ha, sa, cb, hb, sb), one(cb, hb, sb, ca, ha, sa))
def near(pose, box, ok, sweep=(0., .3, .6, .9), cap=3.):
    g = torch.full(pose.shape[:3], cap); st = (torch.arange(pose.shape[2]) + 1) * .5
    for s in sweep:
        t = st + s; hi = torch.searchsorted(GRID, t - 1e-6).clamp(1, 10); lo = hi - 1; w = ((t - GRID[lo]) / (GRID[hi] - GRID[lo]))
        a, b, oa, ob = box[:, :, lo].float(), box[:, :, hi].float(), ok[:, :, lo], ok[:, :, hi]
        w = torch.where(oa & ob, w, torch.where(ob, 1., 0.)); xy = (1 - w[..., None]) * a[..., :2] + w[..., None] * b[..., :2]; q = torch.where((w > .5)[..., None], b, a); o = oa | ob          # [B, A, S]
        e = torch.stack([torch.cos(pose[..., 2]), torch.sin(pose[..., 2])], -1); c = pose[..., :2] + e * ((M.FRONT + BACK) / 2 + pose[..., 3] * s)[..., None]
        d = rect_gap(c[:, :, None], pose[..., 2][:, :, None], torch.tensor([L, W]).expand(1, 1, 1, 1, 2), xy[:, None], q[..., 2][:, None], q[..., 3:5][:, None] / 2)
        g = torch.minimum(g, d.masked_fill(~o[:, None], cap).amin(2))
    return g
def poses(fan):
    cand = H1.resample_knots(torch.from_numpy(fan.astype(np.float32))); d = torch.diff(cand, dim=-2, prepend=torch.zeros_like(cand[..., :1, :])); return torch.cat([cand, M._heading(d)[..., None], (d.norm(dim=-1) / .5)[..., None]], -1)[:, :, :8]
r = np.random.default_rng(0); I = np.sort(r.choice(len(z["key"]), 700, False)); G, G0, T = [], [], []
for j in np.array_split(I, 70):
    P = poses(z["fan"][j]); b, o = torch.from_numpy(z["box"][j].astype(np.float32)), torch.from_numpy(z["box_ok"][j].astype(bool)); G.append(near(P, b, o).amin(-1)); G0.append(near(P, b, o, (0.,)).amin(-1)); T.append(z["terms"][j][..., 2] >= 1)
G, G0, T = torch.cat(G).numpy().ravel(), torch.cat(G0).numpy().ravel(), np.concatenate(T).ravel(); fin = np.isfinite(z["key"][I]).ravel(); G, G0, T = G[fin], G0[fin], T[fin]
print("half width %.2f front %.2f" % (W, M.FRONT), "plans", len(T), "too close %.3f" % (1 - T.mean()))
for nm, g in (("car carried on 0-0.9 s", G), ("the car itself", G0)):
    print("%-24s share too close by gap: " % nm + ", ".join("%s %.2f (%.2f of plans)" % (n, 1 - T[m].mean(), m.mean()) for n, m in (("touch", g <= 1e-3), ("to 0.25", (g > 1e-3) & (g <= .25)), ("to 0.5", (g > .25) & (g <= .5)), ("to 1", (g > .5) & (g <= 1)), ("to 2", (g > 1) & (g <= 2)), ("over 2", g > 2))))
