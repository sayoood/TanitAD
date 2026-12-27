"""prog3.py ARM: exploratory, D only, stored picks. What would knowing road users better bring: where they are now (carried on at constant speed), or what they really do next?
The metres each plan leaves to the nearest road user under three futures (as they really moved; as they stand now, speed kept; as they stand now, not moving) are added to the arm's own beliefs by a small network,
fitted on four fifths of the logs and read on the fifth left out. "nothing" is the same network without the metres: what refitting alone brings. NOT an input a car has: a measuring stick."""
import sys, time, numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_1b5ed2857ee7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact2 as M
torch.set_num_threads(8); torch.manual_seed(0); a = sys.argv[1]; t00 = time.time()
z = np.load(f"{H}/work2/pack2_d.npz"); P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
log = P["log"].astype(str); fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); t = P["terms"].astype(np.float64); n = np.arange(len(t)); v0 = z["v0"]
fan = torch.tensor(z["fan"][:, :, :8]).float(); box, ok = torch.tensor(z["box"]).float(), torch.tensor(z["box_ok"]); B, K, S, _ = fan.shape
from tanitad.models import hact as H1
c12 = H1.resample_knots(torch.from_numpy(z['fan'].astype(np.float32))).float(); from tanitad.models.vehicle import driven
with torch.no_grad(): pose = torch.cat([driven(c12[i:i + 512], torch.tensor(z["v0"][i:i + 512]).float(), torch.tensor(z["a0"][i:i + 512]).float())[:, :, :8] for i in range(0, B, 512)]).float()
tb = torch.tensor(M.T_BOX); v = (box[:, :, 1, :2] - box[:, :, 0, :2]) / .5 * (ok[:, :, 0] & ok[:, :, 1])[..., None]
cv = box[:, :, :1].repeat(1, 1, 11, 1); cv[..., :2] += v[:, :, None] * tb[None, None, :, None]; okn = ok[:, :, :1].repeat(1, 1, 11); st = box[:, :, :1].repeat(1, 1, 11, 1)
near = torch.stack([torch.where(o[..., None], (b[..., :2]), torch.full_like(b[..., :2], 1e3)).norm(dim=-1).amin(-1) for b, o in ((box, ok), (cv, okn))]).amin(0); top = near.topk(24, 1, largest=False).indices
G = lambda x: torch.gather(x, 1, top.reshape(B, 24, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))
feat = {}
for name, b, o in (("as they moved", box, ok), ("now, speed kept", cv, okn), ("now, standing", st, okn)):
    r = torch.cat([M.room(pose[i:i + 64], G(b)[i:i + 64], G(o)[i:i + 64]) for i in range(0, B, 64)]); feat[name] = torch.stack([r[:, :, :4].amin(-1), r[:, :, 4:6].amin(-1), r[:, :, 6:].amin(-1), r.amin(-1), (r < .05).float().mean(-1), (r < .5).float().mean(-1)], -1); print(name, f"{time.time() - t00:.0f} s", flush=True)
q = np.load(f"{H}/work2/infer/{a}_d.npz"); u = q["sub"].astype(np.float64); lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / np.clip(1 - x, 1e-4, 1))
own = torch.tensor(np.concatenate([lg(u), (q["prog"] / 20)[..., None], np.broadcast_to(v0[:, None, None] / 10, (B, K, 1))], -1)).float(); y = torch.tensor(np.stack([t[..., 0], t[..., 2]], -1)).float(); F = torch.tensor(fin)
def rule(u):
    dac, nc, ttc, ddc, ep = np.moveaxis(u, -1, 0); return np.where(fin, nc * dac * (5 * ttc + 5 * ep + 2) / 12 - .05 * P["off_cmd"] - .05 * (1 - ddc) + .05 * k0, -1e9)
ul = np.unique(log); rng = np.random.default_rng(0); fold = dict(zip(rng.permutation(ul), np.arange(len(ul)) % 5)); g = torch.tensor([fold[x] for x in log]); base = R2.values(P, rule(u).argmax(1)); f = lambda d: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(d, log))
print(f"== {a} {base['PDMS'].mean():.2f} EP {base['EP'].mean():.2f} TTC {base['TTC'].mean():.2f} NC {base['NC'].mean():.2f}"); ref0 = None
for name in ("nothing", "now, standing", "now, speed kept", "as they moved"):
    x = own if name == "nothing" else torch.cat([own, feat[name]], -1); out = torch.zeros(B, K, 2)
    for k in range(5):
        tr, te = g != k, g == k; X, Y = x[tr][F[tr]], y[tr][F[tr]]; m, s = X.mean(0), X.std(0) + 1e-6; net = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 2)); opt = torch.optim.AdamW(net.parameters(), 3e-3); N = 2 * len(X) // 8192
        for j in range(N):
            for h in opt.param_groups: h["lr"] = 3e-3 * (1 - j / N)
            i = torch.randint(len(X), (8192,)); loss = torch.nn.functional.binary_cross_entropy_with_logits(net((X[i] - m) / s), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): out[te] = torch.sigmoid(net((x[te] - m) / s))
    w = u.copy(); w[..., 1] = out[..., 0].numpy(); w[..., 2] = out[..., 1].numpy(); r = R2.values(P, rule(w).argmax(1)); ref0 = r if ref0 is None else ref0; o = out[F].clamp(1e-4, 1 - 1e-4); yy = y[F]; ll = -(yy * o.log() + (1 - yy) * (1 - o).log()).mean(0)
    print(f"   + {name}: PDMS {r['PDMS'].mean():.2f} {f(r['PDMS'] - base['PDMS'])}, against refitting alone {f(r['PDMS'] - ref0['PDMS'])} | EP {r['EP'].mean():.2f} TTC {r['TTC'].mean():.2f} NC {r['NC'].mean():.2f} | log loss collision {ll[0]:.4f} distance {ll[1]:.4f} | {time.time() - t00:.0f} s", flush=True)
