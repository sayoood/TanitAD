"""seeing.py ARM[+ARM...] : is it seeing or forecasting that the picks lack? The arm's belief in 'no collision' and 'distance kept' is joined with the gap to the recorded road users along each plan, in five versions:
 A  recorded future of all; Av  recorded future of those inside the camera's 120 degrees and 60 m now; B  boxes of now, carried on straight at their present speed; Bv  the same, in view only; C  boxes of now, frozen, all.
Joined by a logistic fit on one half of D's logs and read on the other half, both ways round. M = the same fit without any gap (control). Speed of now = first half second of the recording. Every third scene of D. Reading only."""
import sys, time
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_{open(H + '/COMMIT').read()[:12]}/stack"; sys.path[:0] = [T0, T0 + "/scripts", H]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact as H1, hact2 as M2
torch.set_num_threads(5); f = np.load(f"{H}/work2/pack2_d.npz"); sel = np.arange(0, len(f["key"]), 3); ks = ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok"); P = {k: f[k][sel] for k in ks}
box, ok, kind = (f[k][sel] for k in ("box", "box_ok", "kind")); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); n = np.arange(len(sel)); log = P["log"].astype(str)
BACK = -1.13; L, W = (M2.FRONT - BACK) / 2, M2.HALF; GRID = torch.tensor([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6.])
def near(pose, b, o, sweep=(0., .3, .6, .9), cap=3.):
    g = torch.full(pose.shape[:3], cap); h = torch.full(pose.shape[:3], cap); st = (torch.arange(pose.shape[2]) + 1) * .5
    for s in sweep:
        t = st + s; hi = torch.searchsorted(GRID, t - 1e-6).clamp(1, 10); lo = hi - 1; w = ((t - GRID[lo]) / (GRID[hi] - GRID[lo])); a, c1, oa, ob = b[:, :, lo], b[:, :, hi], o[:, :, lo], o[:, :, hi]
        w = torch.where(oa & ob, w, torch.where(ob, 1., 0.)); xy = (1 - w[..., None]) * a[..., :2] + w[..., None] * c1[..., :2]; q = torch.where((w > .5)[..., None], c1, a); oo = oa | ob
        e = torch.stack([torch.cos(pose[..., 2]), torch.sin(pose[..., 2])], -1); c = pose[..., :2] + e * ((M2.FRONT + BACK) / 2 + pose[..., 3] * s)[..., None]
        d = M2.rect_gap(c[:, :, None], pose[..., 2][:, :, None], torch.tensor([L, W]).expand(1, 1, 1, 1, 2), xy[:, None], q[..., 2][:, None], q[..., 3:5][:, None] / 2).masked_fill(~oo[:, None], cap).amin(2)
        g = torch.minimum(g, d); h = d if s == 0 else h
    return torch.minimum(g, torch.tensor(cap)).amin(-1), torch.minimum(h, torch.tensor(cap)).amin(-1)
def poses(fan):
    c = H1.resample_knots(torch.from_numpy(fan.astype(np.float32))); d = torch.diff(c, dim=-2, prepend=torch.zeros_like(c[..., :1, :])); return torch.cat([c, M2._heading(d)[..., None], (d.norm(dim=-1) / .5)[..., None]], -1)[:, :, :8]
b0 = box.astype(np.float32); o0 = ok.astype(bool); v = np.where((o0[:, :, 0] & o0[:, :, 1])[..., None], (b0[:, :, 1, :2] - b0[:, :, 0, :2]) / .5, 0); x, y = b0[:, :, 0, 0], b0[:, :, 0, 1]; seen = o0[:, :, 0] & (np.abs(np.arctan2(y, x - 1.6)) < np.pi / 3) & (np.hypot(x, y) < 60)
cv = np.repeat(b0[:, :, :1], 11, 2).copy(); fr = cv.copy(); cv[..., :2] += v[:, :, None] * GRID.numpy()[None, None, :, None]; on = np.repeat(o0[:, :, :1], 11, 2); vis = seen[..., None]
V = {"A": (b0, o0), "Av": (b0, o0 & vis), "B": (cv, on), "Bv": (cv, on & vis), "C": (fr, on)}; G = {}; t = time.time()
for nm, (b, o) in V.items():
    r = []
    for j in np.array_split(n, max(1, len(n) // 8)):
        k = np.flatnonzero(o[j].any((0, 2))); k = k if len(k) else np.array([0]); r.append(torch.stack(near(poses(P["fan"][j]), torch.from_numpy(b[j][:, k]), torch.from_numpy(o[j][:, k])), -1).numpy())
    G[nm] = np.concatenate(r); print(nm, "%.0f s" % (time.time() - t), flush=True)
np.savez(f"{H}/work2/s6r/seeing_gaps.npz", sel=sel, **G)
E = np.array([1e-3, .15, .3, .5, .75, 1, 1.5, 2.2, 2.99]); hot = lambda g: np.eye(len(E) + 1, dtype=np.float32)[np.searchsorted(E, g)]
def fit(X, y):
    X, y = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)); w = torch.zeros(X.shape[1], requires_grad=True); op = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")
    def cl(): op.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, y) + 1e-4 * (w ** 2).sum(); l.backward(); return l
    op.step(cl); return w.detach().numpy()
logs = np.unique(log); half = np.isin(log, np.random.default_rng(0).permutation(logs)[::2]); T = P["terms"].astype(np.float64)
for c in sys.argv[1:]:
    u = np.mean([np.load(f"{H}/work2/infer/{a}_d.npz")["sub"][sel].astype(np.float64) for a in c.split("+")], 0); lg = lambda q: np.clip(np.log(np.clip(q, 1e-5, 1) / np.clip(1 - q, 1e-5, 1)), -9, 9)
    pick = lambda u: np.where(fin, u[..., 1] * u[..., 0] * (5 * u[..., 2] + 5 * u[..., 4] + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - u[..., 3]) + .05 * k0, -1e9).argmax(1)
    v0 = R2.values(P, pick(u)); print("%s as it is: PDMS %.2f NC %.2f TTC %.2f EP %.2f on %d scenes" % (c, *(v0[k].mean() for k in ("PDMS", "NC", "TTC", "EP")), len(n)))
    for own in (1, 0):
        for nm in (["M"] if own else []) + list(G):
            q = u.copy(); ll = []
            for ct, cs in ((0, 1), (2, 2)):
                X = np.concatenate(([lg(u[..., cs])[..., None], lg(u[..., 1])[..., None], lg(u[..., 2])[..., None]] if own else []) + ([hot(G[nm][..., 0]), hot(G[nm][..., 1])] if nm != "M" else []) + [np.ones((*u.shape[:2], 1))], -1).astype(np.float32); y = T[..., ct] >= 1
                for tr in (half, ~half):
                    m = fin & tr[:, None]; w = fit(X[m], y[m]); te = ~tr; q[te, :, cs] = 1 / (1 + np.exp(-(X[te] @ w)))
                r = np.clip(q[..., cs][fin], 1e-6, 1 - 1e-6); ll.append(-(y[fin] * np.log(r) + (1 - y[fin]) * np.log(1 - r)).mean())
            v = R2.values(P, pick(q)); s = lambda k: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(v[k] - v0[k], log))
            print("  %s %-2s PDMS %.2f %s | NC %s | TTC %.2f %s | EP %.2f | log loss NC %.3f TTC %.3f" % ("arm's belief +" if own else "gap alone     ", nm, v["PDMS"].mean(), s("PDMS"), s("NC"), v["TTC"].mean(), s("TTC"), v["EP"].mean(), *ll), flush=True)
