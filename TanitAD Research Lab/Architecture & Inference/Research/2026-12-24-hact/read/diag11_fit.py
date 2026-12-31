"""EXPLORATORY, post hoc, CPU. Diagnosis 11: code_* = as state_*, but the plan enters as the finished HAct plan code; hs_ = HAct's draw of plans. Diagnosis 10: state_V0 / state_V1 = the pooled reader on the finished HAct state. Diagnosis 8: diag6_fit.py plus two arms: pool* = one plan query over all cells (as HAct reads), n1250_ / n2500_ = fewer scenes. A small reader (about 60,000 weights) that looks at the frozen features at the places where a plan's front edge will be, and says whether the plan leaves the
road, hits something or gets too close. Same reader, five inputs: no image | 4 x 10 | 8 x 20 | 26 x 64 cells | 26 x 64 of a foreign scene. usage: diag6_fit.py DIR ARM SEED"""
import json, sys, time
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, torch, torch.nn.functional as F
from torch import nn
from tanitad.models import hact as H
torch.set_num_threads(3)
D, ARM, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); W = "/home/nvidia/hact/work"; FULL = ARM; HS = ARM.startswith("hs_"); ARM = ARM[3:] if HS else ARM; CO = ARM.startswith("code_"); ARM = ARM.replace("code_", "state_"); NS = int(ARM[1:5]) if ARM[0] == "n" else 0; ARM = ARM[6:] if NS else ARM; ST = ARM[6:] if ARM.startswith("state_") else ""; POOL = ARM.startswith("pool") or bool(ST); ARM = ARM.replace("pool", "c"); torch.manual_seed(SEED); rg = np.random.default_rng([20261224, SEED])
RIG = json.load(open("/home/nvidia/r8ns/nt/RIGS_A1.json")); KEY = {}
for l in open("/home/nvidia/r8ns/nt/MANIFEST_A1.jsonl"):
    r = json.loads(l); KEY[r["token"]] = r["rig_key"]
ROAD, FRONT, HALF, FREF = -0.31, 4.05, 1.15, 488.92398517830253
def load(n, s):
    idx = np.load(f"{D}/{n}_rows.npy"); P = np.load(f"{W}/pack_{s}.npz"); d = {k: P[k][idx] for k in ("token", "log", "key", "terms", "fan", "v0", "a0", "yr", "pick")}
    f = torch.from_numpy(np.load(f"{D}/state_{ST}_{n}.npy")).float().transpose(1, 2).reshape(len(idx), 256, 8, 20) if ST else torch.from_numpy(np.load(f"{D}/{n}.npy")).float().transpose(1, 2).reshape(len(idx), 96, 26, 64)
    if ARM == "geom": f = f[:, :, :1, :1] * 0
    if ARM in ("c4x10", "c8x20"): g = (4, 10) if ARM == "c4x10" else (8, 20); f = torch.cat([F.adaptive_avg_pool2d(f[a:a + 256], g) for a in range(0, len(f), 256)])
    if ARM == "foreign":
        lg = d["log"].astype(str); p = np.random.default_rng(7).permutation(len(idx))
        for _ in range(200):
            b = np.flatnonzero(lg[p] == lg)
            if not len(b): break
            o = np.random.default_rng(len(b) + _).choice(len(idx), len(b)); p[b], p[o] = p[o], p[b]
        assert (lg[p] != lg).all(); f = f[torch.from_numpy(p)]
    xy = H.resample_knots(torch.from_numpy(d["fan"].astype(np.float32))); psi = H._heading(torch.diff(xy, dim=-2, prepend=torch.zeros_like(xy[..., :1, :])))
    c, sn = psi.cos(), psi.sin(); pts = torch.stack([torch.stack([xy[..., 0] + FRONT * c - w * sn, xy[..., 1] + FRONT * sn + w * c], -1) for w in (HALF, 0.0, -HALF)], -2)     # [n, 149, 12, 3, 2]
    R = torch.tensor(np.array([RIG[KEY[str(t)]]["virtual_R_cam_to_lidar"] for t in d["token"]]), dtype=torch.float32); t = torch.tensor(np.array([RIG[KEY[str(q)]]["f0_sensor2lidar_translation"] for q in d["token"]]), dtype=torch.float32)
    q = torch.cat([pts, torch.full_like(pts[..., :1], ROAD)], -1) - t[:, None, None, None]; pc = torch.einsum("nkhsi,nij->nkhsj", q, R)
    rho = pc[..., [0, 2]].norm(dim=-1).clamp_min(1e-3); u = 511.5 + FREF * torch.atan2(pc[..., 0], pc[..., 2]); v = 207.5 + FREF * pc[..., 1] / rho
    ok = (pc[..., 2] > 0) & (u >= 0) & (u <= 1023) & (v >= 0) & (v <= 415); g = torch.stack([(u + .5) / 1024 * 2 - 1, (v + .5) / 416 * 2 - 1], -1).clamp(-1, 1)
    d.update(f=f, pts=pts, g=g, vis=ok.float(), ego=torch.tensor(np.stack([d["v0"] / 10, d["a0"] / 3, d["yr"] / .3], -1), dtype=torch.float32), kept=np.isfinite(d["key"]), xy=torch.from_numpy(np.load(f"{D}/code_{ST}_{n}.npy")).float() if CO else xy)
    d["y"] = torch.tensor((d["terms"][..., [0, 1, 2]] < 0.999).astype(np.float32)); return d
class Reader(nn.Module):
    def __init__(self):
        super().__init__(); self.p = nn.Sequential(nn.Linear(96 + 2 + 1 + 3 + 1 + 3, 128), nn.GELU(), nn.Linear(128, 96), nn.GELU()); self.g = nn.Sequential(nn.Linear(27, 96), nn.GELU()); self.o = nn.Sequential(nn.Linear(96 * 3, 96), nn.GELU(), nn.Linear(96, 3))
    def forward(self, f, pts, g, vis, ego, xy):                             # f [B,96,h,w], pts/g [B,K,12,3,2]
        b, k = pts.shape[:2]; s = F.grid_sample(f, g.reshape(b, k, 36, 2), mode="bilinear", padding_mode="border", align_corners=False).permute(0, 2, 3, 1) * vis.reshape(b, k, 36, 1)
        t = (torch.arange(12.) / 6).view(1, 1, 12, 1, 1).expand(b, k, 12, 3, 1); e = torch.eye(3).view(1, 1, 1, 3, 3).expand(b, k, 12, 3, 3)
        h = self.p(torch.cat([s, (pts / 20).reshape(b, k, 36, 2), t.reshape(b, k, 36, 1), e.reshape(b, k, 36, 3), vis.reshape(b, k, 36, 1), ego[:, None, None].expand(b, k, 36, 3)], -1))
        return self.o(torch.cat([h.amax(2), h.mean(2), self.g(torch.cat([(xy / 20).reshape(b, k, 24), ego[:, None].expand(b, k, 3)], -1))], -1))
class Pooled(nn.Module):
    def __init__(self, rows, cols, d=96):
        super().__init__(); self.i = nn.Linear(256 if ST else 96, d); self.w = nn.Parameter(H.grid_code(rows, cols, d)); self.g = nn.Sequential(nn.Linear(259 if CO else 27, 96), nn.GELU(), nn.Linear(96, d)); self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d); self.n = nn.LayerNorm(d); self.o = nn.Sequential(nn.Linear(3 * d, 96), nn.GELU(), nn.Linear(96, 3))
    def forward(self, f, pts, g, vis, ego, xy):
        b, k = pts.shape[:2]; x = self.n(self.i(f.flatten(2).transpose(1, 2)) + self.w); p = self.g(torch.cat([xy if CO else (xy / 20).reshape(b, k, 24), ego[:, None].expand(b, k, 3)], -1)); mh = lambda t: t.reshape(b, -1, 4, t.shape[-1] // 4).transpose(1, 2)
        y = F.scaled_dot_product_attention(mh(self.q(p)), mh(self.k(x)), mh(self.v(x))).transpose(1, 2).reshape(b, k, -1); return self.o(torch.cat([p, y, p * y], -1))
def pick(d, rows, cols):
    r, c = torch.as_tensor(rows)[:, None], torch.as_tensor(cols); return d["f"][torch.as_tensor(rows)], d["pts"][r, c], d["g"][r, c], d["vis"][r, c], d["ego"][torch.as_tensor(rows)], d["xy"][r, c]
tr = load("fit", "train")
if NS:
    sel = np.sort(np.random.default_rng(5).choice(len(tr["token"]), NS, replace=False)); tr = {k: v[torch.from_numpy(sel)] if torch.is_tensor(v) else v[sel] for k, v in tr.items()}
n = len(tr["token"]); m = Pooled(*tr["f"].shape[-2:]) if POOL else Reader(); BS, K = 32, (32 if HS else 24); EP = round(12 * 5000 / n); opt = torch.optim.AdamW(m.parameters(), 1.5e-3, weight_decay=0.02); steps = EP * (n // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps, pct_start=.1)
bad = (tr["y"].numpy().max(-1) > 0) & tr["kept"]; good = ~(tr["y"].numpy().max(-1) > 0) & tr["kept"]; t0 = time.time()
for ep in range(EP):
    o, tot = rg.permutation(n), 0.
    for a in range(n // BS):
        rows = o[a * BS:(a + 1) * BS]; cols = np.zeros((BS, K), int)
        for q, i in enumerate(rows):
            if HS:
                kk = np.where(tr["kept"][i], tr["key"][i], -np.inf); top = np.argsort(-kk, kind="stable")[:16]; rest = np.setdiff1d(np.flatnonzero(tr["kept"][i]), top); cols[q] = np.concatenate([top, rg.choice(rest, 16, replace=len(rest) < 16) if len(rest) else top]); continue
            x, y = np.flatnonzero(bad[i]), np.flatnonzero(good[i]); nx = min(len(x), K // 2) if len(y) else K; nx = K if not len(y) else (nx if len(x) else 0)
            cols[q] = np.concatenate([rg.choice(x, nx, replace=len(x) < nx) if nx else x[:0], rg.choice(y, K - nx, replace=len(y) < K - nx) if K - nx else y[:0]])
        l = F.binary_cross_entropy_with_logits(m(*pick(tr, rows, cols)), tr["y"][torch.as_tensor(rows)[:, None], torch.as_tensor(cols)]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step(); tot += float(l)
    print(FULL, SEED, "epoch", ep, "loss", round(tot / (n // BS), 4), round(time.time() - t0), "s", flush=True)
del tr; m.eval(); out = {}
with torch.inference_mode():
    for nme, s in (("val", "train"), ("r2", "r2")):
        d = load(nme, s); out[nme] = np.concatenate([torch.sigmoid(m(*pick(d, np.arange(a, min(a + 8, len(d["token"]))), np.tile(np.arange(149), (min(8, len(d["token"]) - a), 1))))).numpy() for a in range(0, len(d["token"]), 8)]); out[nme + "_vis"] = d["vis"].mean((0, 1)).numpy()
np.savez(f"{D}/pred_{FULL}_{SEED}.npz", **out); print("ZZDIAG6_FIT_DONE", FULL, SEED, "weights", sum(p.numel() for p in m.parameters()), flush=True)
