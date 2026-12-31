"""know.py: how far the official reference gets (the progress limit) is a function of route, road and cars now. A small net learns it on the training drives from (a) own motion and turn command, (b) + the route line,
(c) + the cars standing on that line now and their speed, (d) b + c. Then D: how sharp, and how many points when put together with Bf0's own belief (weights of the two fitted on the other four fifths of the drives). CPU, exploratory."""
import sys, json
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact2 as M
torch.set_num_threads(6); BM, NB = M.BIN_M, M.BINS
def feats(p):
    z = np.load(p); line, box, ok = z["line"].astype(np.float32), z["box"][:, :, :2].astype(np.float32), z["box_ok"][:, :, :2]; n = len(line); on = np.zeros((n, 3, 4), np.float32)
    for i in range(0, n, 2000):
        l, b, o = line[i:i + 2000], box[i:i + 2000], ok[i:i + 2000]; a, d = l[:, :-1], np.diff(l, axis=1); L = np.maximum(np.linalg.norm(d, axis=-1), 1e-3); e = d / L[..., None]; s0 = np.concatenate([np.zeros((len(l), 1)), L.cumsum(1)[:, :-1]], 1)
        r = b[:, :, 0, None, :2] - a[:, None]; al = np.clip((r * e[:, None]).sum(-1), 0, L[:, None]); off = np.linalg.norm(r - al[..., None] * e[:, None], axis=-1); k = off.argmin(-1); g = lambda x: np.take_along_axis(x, k[..., None], -1)[..., 0]
        dist, s, ek = g(off), g(al + s0[:, None]), e[np.arange(len(l))[:, None], k]; v = ((b[:, :, 1, :2] - b[:, :, 0, :2]) / .5 * ek).sum(-1) * (o[:, :, 0] & o[:, :, 1]); s = s - b[:, :, 0, 3] / 2 - M.FRONT
        s = np.where(o[:, :, 0] & (dist < 1.0 + b[:, :, 0, 4] / 2) & (s > -2), s, 1e3); q = np.argsort(s, 1)[:, :3]; t = lambda x: np.take_along_axis(x, q, 1); S = t(s); f = S < 100
        on[i:i + 2000] = np.stack([np.where(f, S, 100) / 20, np.where(f, t(v), 0) / 10, np.where(f, t(dist), 3), f], -1)
    own = np.concatenate([z["v0"][:, None] / 10, z["a0"][:, None] / 3, z["yr"][:, None] / .3, np.eye(4)[z["cmd"]]], 1).astype(np.float32); return own, line.reshape(n, -1) / 30, on.reshape(n, -1), z["ref"].astype(np.float32), z["log"].astype(str)
tr = [np.concatenate(x) for x in zip(*(feats(f"{H}/work2/pack2_{p}.npz") for p in ("train", "x")))]; te = feats(f"{H}/work2/pack2_d.npz"); assert not np.isin(np.unique(te[4]), np.unique(tr[4])).any()
bins = lambda r: torch.from_numpy(np.clip(r / BM, 0, NB - 1).astype(np.int64)); mid = (np.arange(NB) + .5) * BM
def learn(use):
    X, E = (torch.from_numpy(np.concatenate([q[i] for i in use], 1)) for q in (tr, te)); mu, sd = X.mean(0), X.std(0).clamp_min(1e-3); X, E, y = (X - mu) / sd, (E - mu) / sd, bins(tr[3]); torch.manual_seed(0); m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 384), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(384, 384), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(384, NB))
    o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); N, B, EP = len(X), 1024, 14; T = EP * (N // B); s = 0
    for _ in range(EP):
        p = torch.randperm(N)
        for i in range(N // B):
            for g in o.param_groups: g["lr"] = 1e-3 * min(1, s / 100) * (1 - s / T)
            j = p[i * B:(i + 1) * B]; l = torch.nn.functional.cross_entropy(m(X[j]), y[j], label_smoothing=.02); o.zero_grad(); l.backward(); o.step(); s += 1
    m.eval()
    with torch.no_grad(): return m(E).softmax(-1).numpy()
z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}; log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); q = np.load(f"{H}/work2/infer/Bf0_d.npz"); u0 = q["sub"].astype(np.float64); yb = bins(te[3])
ep = lambda p: M.ref_belief_ep(torch.from_numpy(p.astype(np.float32)), torch.from_numpy(q["prog"])).numpy().astype(np.float64)
def rule(u): dac, nc, ttc, ddc, e = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * e + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
def val(e): u = u0.copy(); u[..., 4] = e; return R2.values(P, rule(u).argmax(1))
b = val(u0[..., 4]); say = lambda n, p, w: print("%-44s error of the limit %.2f m, surprise %.3f | PDMS %.2f, %+.2f [%+.2f, %+.2f] | EP %+.2f [%+.2f, %+.2f] | TTC %+.2f [%+.2f, %+.2f] NC %+.2f [%+.2f, %+.2f]" % (n, np.abs(p @ mid - te[3]).mean(), -np.log(np.clip(p[np.arange(len(p)), yb], 1e-6, 1)).mean(), w["PDMS"].mean(), *R2.boot(w["PDMS"] - b["PDMS"], log), *R2.boot(w["EP"] - b["EP"], log), *R2.boot(w["TTC"] - b["TTC"], log), *R2.boot(w["NC"] - b["NC"], log)), flush=True)
own = q["p_ref"].astype(np.float64); print("check: the arm's own belief gives its own progress back, largest difference", float(np.abs(ep(own) - u0[..., 4]).max())); say("Bf0's own belief", own, val(ep(own)))
U = np.unique(log); fold = dict(zip(U, np.random.default_rng(0).permutation(len(U)) % 5)); fold = np.array([fold[x] for x in log]); lg = lambda p: torch.from_numpy(np.log(np.clip(p, 1e-5, 1)))
def pool(ps):
    out = np.zeros_like(own); w = []
    for k in range(5):
        a = torch.full((len(ps),), 1 / len(ps), dtype=torch.float64, requires_grad=True); L = torch.stack([lg(p) for p in ps]); j = torch.from_numpy(np.flatnonzero(fold != k)); o = torch.optim.LBFGS([a], max_iter=40)
        def f(): o.zero_grad(); l = torch.nn.functional.cross_entropy((a[:, None, None] * L[:, j]).sum(0), yb[j]); l.backward(); return l
        o.step(f); t = np.flatnonzero(fold == k); out[t] = (a.detach()[:, None, None] * L[:, t]).sum(0).softmax(-1).numpy(); w.append(a.detach().numpy())
    return out, np.mean(w, 0).round(2).tolist()
p, w = pool([own]); say("own, sharpness fitted (control) %s" % w, p, val(ep(p)))
for n, use in (("own motion, command", (0,)), ("+ route line", (0, 1)), ("+ cars on the line", (0, 2)), ("+ route line + cars on it", (0, 1, 2))):
    f = learn(use); say("   net alone: " + n, f, val(ep(f))); p, w = pool([own, f]); say("Bf0 with: " + n + " %s" % w, p, val(ep(p)))
t = np.eye(NB)[yb]; say("the true limit (to a bin)", t, val(ep(t)))
