"""Encoder size probe, step 2 (GPU, minutes): the same small path reader on four sources of image cells. It learns, on 10,000 HAct training scenes, a correction of the planner's key from the true scores (the selection
loss of HAct) and is read on the D scenes, which nothing was trained on. Points of PDMS gained over the planner's own pick, two seeds. enc_fit.py SRC[,SRC] SEEDS"""
import sys, json, glob, time, numpy as np, torch, torch.nn.functional as F
from torch import nn
T = open("/home/nvidia/hact/TREE_NT").read().strip(); sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
from tanitad.models import hact as H; import hact_data as D
E = "/home/nvidia/hact/enc/"; J = json.load(open(E + "tokens.json")); toks, nt = J["tokens"], J["n_train"]; row = {t: i for i, t in enumerate(toks)}; rig = torch.from_numpy(np.load(E + "rig.npy")).cuda()
P = np.load("/home/nvidia/hact/work/pack_train.npz"); fd = D.read_fans("/home/nvidia/hact/work2/", "d")[0] if glob.glob("/home/nvidia/hact/work2/d.done") else None
if fd is None:
    z = [np.load(p) for p in sorted(glob.glob("/home/nvidia/hact/work2/fan_sh/d.*/part_*.npz"))]; fd = {k: np.concatenate([q[k] for q in z]) for k in ("token", "log", "fan", "key", "terms")}
ptr = np.array([i for i, t in enumerate(P["token"]) if str(t) in row]); IN = json.load(__import__("gzip").open("/home/nvidia/r8ns/nt/inputs/a1_inputs.json.gz", "rt"))["tokens"]
def ego(t):
    s = IN[str(t)]["ego_statuses"]; e = s[-1]; dy = e["ego_pose"][2] - s[-2]["ego_pose"][2]; dt = (IN[str(t)]["timestamps_us"][-1] - IN[str(t)]["timestamps_us"][-2]) / 1e6; return [np.hypot(*e["ego_velocity"][:2]) / 10, e["ego_acceleration"][0] / 3, np.arctan2(np.sin(dy), np.cos(dy)) / dt / .3]
def pack(tok, log, fan, key, terms):
    k = torch.from_numpy(key.astype(np.float64)); ok = torch.isfinite(k); t = torch.from_numpy(terms.astype(np.float32)).cuda()
    return dict(r=torch.tensor([row[str(q)] for q in tok]).cuda(), log=log.astype(str), xy=H.resample_knots(torch.from_numpy(fan.astype(np.float32))).cuda(), z=H.HAct.standardise(k, ok).float().cuda(), ok=ok.cuda(), y=(t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12), t=t,
                ego=torch.tensor(np.array([ego(q) for q in tok]), dtype=torch.float32).cuda(), key=key)
tr = pack(*(P[k][ptr] for k in ("token", "log", "fan", "key", "terms"))); fd = fd if len(sys.argv) < 4 else {k: v[:300] for k, v in fd.items()}; ev = pack(*(fd[k] for k in ("token", "log", "fan", "key", "terms"))); n = len(tr["r"]); print("train", n, "D", len(ev["r"]), "logs", len(set(ev["log"])), flush=True)
C = H.HActConfig(path=(26, 64))
class Net(nn.Module):
    def __init__(s): super().__init__(); s.p = nn.ModuleList(H.PathRead(C, q) for q in H.PATH_STEPS); s.g = nn.Linear(27, 256); s.o = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256), nn.GELU(), nn.Linear(256, 6))
    def forward(s, c, r, xy, e):
        b, k = xy.shape[:2]; h = torch.cat([q(c, r, xy, e) for q in s.p] + [s.g(torch.cat([(xy / 20).reshape(b, k, 24), e[:, None].expand(b, k, 3)], -1))], -1); o = s.o(h); return 3 * torch.tanh(o[..., 0]), o[..., 1:]
def ci(d, l):
    u, i = np.unique(l, return_inverse=True); S = np.bincount(i, d); K = np.bincount(i); r = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); x = S[r].sum(1) / K[r].sum(1); return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(x, [2.5, 97.5]))
out = {}
for src in sys.argv[1].split(","):
    f = torch.from_numpy(np.load(E + src + ".npy")).cuda(); get = lambda r: f[r].float().transpose(1, 2).reshape(len(r), 96, 26, 64)
    for seed in range(int(sys.argv[2])):
        torch.manual_seed(seed); m = Net().cuda(); BS, EP = 64, (10 if len(sys.argv) < 4 else 1); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.02, fused=True); steps = EP * (n // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps); g = torch.Generator(device="cuda").manual_seed(seed); t0 = time.time(); st = 0
        for ep in range(EP):
            o = torch.randperm(n, device="cuda", generator=g)
            for a in range(n // BS):
                q = o[a * BS:(a + 1) * BS]; ok = tr["ok"][q]; c = torch.rand(ok.shape, device="cuda", generator=g).masked_fill(~ok, -1).topk(32, -1).indices; tk = lambda x: x[q].gather(1, c.view(*c.shape, *[1] * (x.dim() - 2)).expand(*c.shape, *x.shape[2:]))
                with torch.autocast("cuda", torch.bfloat16): res, sub = m(get(tr["r"][q]), rig[tr["r"][q]], tk(tr["xy"]), tr["ego"][q])
                y = tk(tr["y"]); pi = torch.softmax((tk(tr["z"]) + res.float()) / .25, -1); l = (y.amax(-1) - (pi * y).sum(-1)).mean() + .2 * F.binary_cross_entropy_with_logits(sub.float(), tk(tr["t"])); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
        m.eval(); res = []
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for a in range(0, len(ev["r"]), 32): q = torch.arange(a, min(a + 32, len(ev["r"]))).cuda(); res.append(m(get(ev["r"][q]), rig[ev["r"][q]], ev["xy"][q], ev["ego"][q])[0].float())
        s = (ev["z"].double() + torch.cat(res).double()).masked_fill(~ev["ok"], -1e9).argmax(1); b = torch.from_numpy(ev["key"].argmax(1)).cuda(); j = torch.arange(len(s)).cuda(); d = 100 * (ev["y"][j, s] - ev["y"][j, b]).cpu().numpy(); out.setdefault(src, []).append(d); print("ZZENCFIT", src, "seed", seed, "minus planner", ci(d, ev["log"]), "planner", round(float(100 * ev["y"][j, b].mean()), 2), round(time.time() - t0), "s", flush=True)
    del f; torch.cuda.empty_cache()
len(sys.argv) < 4 and np.savez(E + "fit_" + sys.argv[1].replace(",", "_") + ".npz", log=ev["log"], **{k: np.stack(v) for k, v in out.items()})
