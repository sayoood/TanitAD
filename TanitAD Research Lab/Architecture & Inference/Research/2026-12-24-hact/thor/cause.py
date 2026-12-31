"""cause.py ARM[+ARM][c] ... : exploratory, reading only. Why do the picked plans come too close? For every pick that fails the distance check, the road user met first (true boxes), and what would have been needed to know it at t0. D and R1.
unseen = no box at t0, or outside the camera's angle. shallow = the plan passes if our car were 0.25 m slimmer and shorter on every side. 'straight on' = the road user carried on with its speed and heading of t0 (from its box half a second later) would have shown the conflict."""
import sys, collections
import numpy as np, torch
H = "/home/nvidia/hact"; sys.argv, ARMS = sys.argv[:1], sys.argv[1:]
src = open(f"{H}/gapfit.py", encoding="utf-8").read().split("r = np.random.default_rng(0)")[0]; exec(src.replace('f = np.load(f"{H}/work2/pack2_d.npz"); z = {k: f[k] for k in ("box", "box_ok", "box_t", "kind", "fan", "t_fail", "terms", "key")}', ""))
from tanitad.models.hact import F_REF, IMG_W, IMG_H
FOV = (IMG_W - 1) / 2 / F_REF; print("camera half angle %.1f degrees" % np.degrees(FOV), "image", IMG_W, IMG_H, "degrees per patch %.2f" % np.degrees(16 / F_REF))
def gap_each(pose, box, ok, shrink=0., sweep=(0., .3, .6, .9), cap=9.):
    """pose [N, 8, 4], box [N, A, 11, 5], ok [N, A, 11] -> smallest gap per road user [N, A, 8]"""
    g = torch.full((pose.shape[0], box.shape[1], 8), cap); st = (torch.arange(8) + 1) * .5
    for s in sweep:
        t = st + s; hi = torch.searchsorted(GRID, t - 1e-6).clamp(1, 10); lo = hi - 1; w = (t - GRID[lo]) / (GRID[hi] - GRID[lo]); a, b, oa, ob = box[:, :, lo], box[:, :, hi], ok[:, :, lo], ok[:, :, hi]
        w = torch.where(oa & ob, w, torch.where(ob, 1., 0.)); xy = (1 - w[..., None]) * a[..., :2] + w[..., None] * b[..., :2]; q = torch.where((w > .5)[..., None], b, a); o = oa | ob
        e = torch.stack([torch.cos(pose[..., 2]), torch.sin(pose[..., 2])], -1); c = pose[..., :2] + e * ((M.FRONT + BACK) / 2 + pose[..., 3] * s)[..., None]
        d = rect_gap(c[:, None], pose[:, None, :, 2], torch.tensor([L - shrink, W - shrink]).expand(1, 1, 1, 2), xy, q[..., 2], q[..., 3:5] / 2); g = torch.minimum(g, d.masked_fill(~o, cap))
    return g
for s in ("d", "r1s0"):
    f = np.load(f"{H}/work2/pack2_{s}.npz"); z = {k: f[k] for k in ("box", "box_ok", "kind", "fan", "terms", "key", "t_fail", "v0")}; n = np.arange(len(z["key"]))
    for A in ARMS:
        p = R1.pick(z["key"], np.load(f"{H}/work2/infer/{A}_{s}.npz")["res"]); bad = np.flatnonzero(z["terms"][n, p, 2] < 1); P = poses(z["fan"][bad, p[bad]][:, None])[:, 0]; B, O = torch.from_numpy(z["box"][bad].astype(np.float32)), torch.from_numpy(z["box_ok"][bad].astype(bool))
        tf = z["t_fail"][bad, p[bad], 2] * .1; upto = torch.from_numpy((np.arange(8) + 1) * .5 <= (np.ceil(np.maximum(tf, .1) / .5) * .5)[:, None]); G = gap_each(P, B, O).masked_fill(~upto[:, None], 9.); G25 = gap_each(P, B, O, .25).masked_fill(~upto[:, None], 9.); G50 = gap_each(P, B, O, .5).masked_fill(~upto[:, None], 9.)
        j = G.amin(-1).argmin(1); i = torch.arange(len(bad)); hit = G.amin(-1)[i, j] <= .05
        X = B[i, j]; ok = O[i, j]; there = ok[:, 0]; first = ok.float().argmax(1); x0 = X[i, first]; az = torch.atan2(x0[:, 1], x0[:, 0] - 1.5).abs(); rng = x0[:, :2].norm(dim=-1); inside = az < FOV
        v = torch.where((ok[:, 0] & ok[:, 1])[:, None], (X[:, 1, :2] - X[:, 0, :2]) / .5, torch.zeros(1)); still = v.norm(dim=-1) < .5
        C = X[:, None].clone(); C[:, 0, :, :2] = X[:, :1, :2] + v[:, None] * GRID[None, :, None]; C[:, 0, :, 2:] = X[:, :1, 2:]; gc = gap_each(P, C, there[:, None, None].expand(-1, 1, 11)).amin(-1)[:, 0]; warned = gc <= .05
        shallow = G25[i, j].amin(-1) > 1e-3; mid = ~shallow & (G50[i, j].amin(-1) > 1e-3); r = 100 / len(n)
        lab = np.where(~hit.numpy(), "no conflict found with true boxes", np.where(~there.numpy(), "not there at t0", np.where(~inside.numpy(), "outside the camera", np.where(still.numpy() & warned.numpy(), "standing, in view", np.where(warned.numpy(), "moving, straight on would show it", "moves differently from straight on"))))); dep = np.where(shallow, "shallow", np.where(mid, "to 0.5 m", "deeper"))
        print("\n== %s %s too close %.2f %% (%d)" % (s, A, len(bad) * r, len(bad)))
        for k, m in collections.Counter(lab.tolist()).most_common():
            w = lab == k; print("   %-38s %.2f %% | " % (k, m * r) + ", ".join("%s %.0f %%" % (d, 100 * (dep[w] == d).mean()) for d in ("shallow", "to 0.5 m", "deeper")) + " | place at t0: %.0f m away (median), %.0f degrees aside | own speed %.1f m/s | meets at %.1f s" % (rng[w].median(), np.degrees(az[w].median()), np.median(z["v0"][bad][w]), np.median(tf[w])))
