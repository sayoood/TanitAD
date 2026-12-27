"""CPU check before the card is sealed: does a level that predicts in its own space collapse, and what do the spread and the road-user tie do? World part only, stored numbers per patch, from the parent's weights.
space.py ARM STEPS THREADS"""
import json, os, sys, time
H = "/home/nvidia/hact"; T = H + "/q/tree/stack"
sys.path[:0] = [T + "/scripts", T]
import numpy as np, torch
import hact2_train as TR
from tanitad.models import hact2 as M
arm, steps, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th)
ARMS = {"shared": (0.0, 0.0), "bare": (0.0005, 0.0), "tied": (0.0005, 1.0), "tied4": (0.002, 1.0), "loose": (0.0, 1.0)}
ws, tie = ARMS[arm]
D = torch.load(H + "/q/small.pt", mmap=True, weights_only=True); tr, te = np.arange(len(D["tr"]["ego"])), np.arange(len(D["te"]["ego"]))
k = torch.load(H + "/runs2/young_Mf0_7779.pt", map_location="cpu", weights_only=False)
cfg = {**k["hact2"], "w_spread": ws or (1e-9 if arm == "loose" else 0.0)}
torch.manual_seed(0)
m = M.HAct2(M.HAct2Config(**cfg)); r = m.load_state_dict(k["ema"], strict=False)
print("ZZSPACE", arm, "scenes", len(tr), len(te), "new", sorted({n.split(".")[0] for n in r.missing_keys}), "gone", r.unexpected_keys, flush=True)
for n, p in m.named_parameters():
    if ws and n.startswith("see."): p.requires_grad_(False)
c = m.cfg
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.02)

def batch(rows, frames=None, of="tr"):
    b = {k: v[torch.as_tensor(rows)] for k, v in D[of].items()}
    b["cells"] = b["cells"].float()
    if frames is not None:
        b["has"][:, 2:] &= frames
    return b

def total(lo):
    s = c.w_goal * sum(lo["goal_" + q] for q in "OTS") + c.w_occ * (lo["occ_now"] + lo["occ_O"] + lo["occ_T"]) + c.w_jepa * sum(lo["see_" + q] for q in "OTS") + c.w_sig * lo["sig"] + c.w_idm * lo["idm"]
    return s + (sum(ws * lo["spread_" + q] + tie * c.w_occ * lo["keep_" + q] for q in "OTS") if c.w_spread else 0)

def rank(x):
    e = torch.linalg.eigvalsh(torch.cov(x.double().T)).clamp_min(0); p = e / e.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))

@torch.no_grad()
def look(n=64):
    m.eval(); acc = {}; toks = {q: [] for q in "OTS"}
    if c.w_spread:
        hk = [m.space[i].register_forward_hook(lambda mod, x, o, q=q: toks[q].append(o.permute(0, 2, 3, 1).flatten(0, 2)[::37].float())) for i, q in enumerate("OTS")]
    rows = te[:n]
    for i in range(0, n, 16):
        torch.manual_seed(i)
        lo = m.world_loss(batch(rows[i:i + 16], of="te"))
        for a, v in lo.items(): acc.setdefault(a, []).append(float(v))
    out = {a: round(float(np.mean(v)), 4) for a, v in acc.items()}
    if c.w_spread:
        for h in hk: h.remove()
        for q in "OTS": out["rank_" + q] = round(rank(torch.cat(toks[q][0::3])), 1)     # the later pictures' side (called first)
    m.train(); return out

if os.environ.get("SHARE"):                                                    # how hard each term pulls on the layers all levels share, against the hazard term that plans are chosen by
    b = batch(tr[:8])
    lo = m.loss(b); P = [p for p in m.enc.parameters()]
    G = {}
    for n, x in {"haz": c.w_haz * lo["haz"], "occ": c.w_occ * (lo["occ_now"] + lo["occ_O"] + lo["occ_T"]), "see": c.w_jepa * sum(lo["see_" + q] for q in "OTS"), "goal": c.w_goal * sum(lo["goal_" + q] for q in "OTS"),
                 **({"spread@.0005": 0.0005 * sum(lo["spread_" + q] for q in "OTS"), "keep": c.w_occ * sum(lo["keep_" + q] for q in "OTS")} if c.w_spread else {})}.items():
        g = torch.autograd.grad(x, P, retain_graph=True, allow_unused=True)
        G[n] = round(float(torch.sqrt(sum((q ** 2).sum() for q in g if q is not None))), 5)
    print("ZZSHARE", arm, json.dumps(G), flush=True)
print("ZZEVAL", arm, 0, json.dumps(look()), flush=True)
t0 = time.time(); rg = np.random.default_rng(0)
for s in range(steps):
    fr = torch.zeros(8, 4, dtype=torch.bool); fr.scatter_(1, torch.rand(8, 4, generator=torch.Generator().manual_seed(s)).argsort(1)[:, :2], True)
    torch.manual_seed(s)
    lo = m.world_loss(batch(rg.choice(tr, 8, replace=False), fr))
    opt.zero_grad(); total(lo).backward()
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0); opt.step()
    if s % 10 == 9: print(arm, s + 1, round((time.time() - t0) / (s + 1), 2), "s/step", {a: round(float(v), 3) for a, v in lo.items() if a.startswith(("see", "spread", "keep", "m_change", "occ_T"))}, flush=True)
    if s % 60 == 59 or s == steps - 1: print("ZZEVAL", arm, s + 1, json.dumps(look()), flush=True)
print("ZZSPACE_DONE", arm, flush=True)
