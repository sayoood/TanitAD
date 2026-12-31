"""HAct PL (both training seeds) on the D scenes, picture by picture, nothing stored but its residuals: the baseline for choosing the next design. GPU.
pl_on_d.py [LIMIT] [SET]: with SET = r2 the first LIMIT scenes are compared with the residuals stored by the first version's own reader."""
import sys, json, time, os, numpy as np, torch
T = open("/home/nvidia/hact/TREE_NT").read().strip(); sys.path[:0] = [T + "/stack", T + "/stack/scripts"]
import hact_data as D, hact_train as TR
from tanitad.models import hact as H
torch.set_num_threads(3); W = "/home/nvidia/hact/work2/"; os.makedirs(W + "infer", exist_ok=True); S = sys.argv[2] if len(sys.argv) > 2 else "d"; P = np.load(W + f"pack2_{S}.npz"); n = len(P["token"]); ix = D.token_index(); own = {(r["log"], r["pos"]): t for t, r in ix.items()}; prev = []
for t in P["token"].astype(str): k = (ix[t]["log"], ix[t]["pos"] - 1); q = own.get(k); prev.append(q if q and os.path.exists(D.v2ep(q)) else None)
hp = P["pose_ok"][:, 0] & np.array([q is not None for q in prev]); items = []
for i, t in enumerate(P["token"].astype(str)): items += [((t, 0), ("v2ep", t, 0)), ((t, -1), ("v2ep", prev[i] if hp[i] else t, 0))]
M = [TR.load_model(f"/home/nvidia/hact/runs/PL{q}/final.pt", "cuda")[0] for q in "01"]; B = np.load("/home/nvidia/hact/work/p26x64/basis.npz"); mu, v, sd = (torch.from_numpy(B[k]).cuda() for k in ("mu", "v", "sd"))
E = D.dinov3_l("/home/nvidia/tanit-astra-research/models/dinov3_l").cuda().to(torch.bfloat16); mean, std = torch.tensor(D.MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(D.STD).view(1, 3, 1, 1).cuda()
key = torch.from_numpy(P["key"]); ok = torch.isfinite(key); base = H.HAct.standardise(key, ok).float(); cand = H.resample_knots(torch.from_numpy(P["fan"])); ego = torch.tensor(np.stack([P["v0"] / 10, P["a0"] / 3, P["yr"] / .3], -1), dtype=torch.float32); nav = torch.eye(4)[torch.from_numpy(P["cmd"].astype(np.int64))]; rig = torch.from_numpy(D.rig_rows(items)[::2]).float()
R = np.zeros((2, n, 149, 3), np.float32); t0 = time.time(); lim = min(int(sys.argv[1]), n) if len(sys.argv) > 1 else n
dl = torch.utils.data.DataLoader(torch.utils.data.Subset(D.Frames(items), range(2 * lim)), batch_size=16, num_workers=5, prefetch_factor=4)
with torch.inference_mode():
    for i, im, _ in dl:
        r = i[::2] // 2; y = E.forward_features(((im.permute(0, 3, 1, 2).cuda().float() / 255 - mean) / std).to(torch.bfloat16))[:, -26 * 64:].float(); x = D.cells_of(y, (4, 10)); c = D.reduced(y[::2], mu, v, sd).transpose(1, 2).reshape(len(r), -1, 26, 64); h = torch.from_numpy(hp[r.numpy()]).cuda()
        for q, m in enumerate(M):
            with torch.autocast("cuda", torch.bfloat16): o = m.score(x[::2], x[1::2] * h[:, None, None], h, nav[r].cuda(), ego[r].cuda(), cand[r].cuda(), base[r].cuda(), cells=c, rig=rig[r].cuda())
            R[q, r.numpy()] = torch.stack([o["res"][l].float() for l in H.LEVELS], -1).cpu().numpy()
        if int(i[-1]) % 3200 < 16: print(int(i[-1]) // 2, n, round((time.time() - t0) / (int(i[-1]) + 1), 3), "s per picture", flush=True)
if S == "r2":
    for q in "01":
        O = np.load(f"/home/nvidia/hact/work/infer/PL{q}_r2.npz"); at = {t: i for i, t in enumerate(O["token"].astype(str))}; j = [at[t] for t in P["token"][:lim].astype(str)]; a, b = R[int(q), :lim].sum(-1), O["res"][j].sum(-1); w = np.isfinite(P["key"][:lim]); z = np.where(w, base[:lim].numpy(), -1e9)
        print("ZZPL_CHECK seed", q, lim, "scenes, largest difference of a residual", np.abs(a - b)[w].max().round(4), "median", np.median(np.abs(a - b)[w]).round(6), "same pick", ((z + a).argmax(1) == (z + b).argmax(1)).mean().round(4))
else:
    for q in (0, 1): np.savez(W + f"infer/PL{q}_d.npz", token=P["token"], res=R[q], has_prev=hp)
    print("ZZPL_ON_D_DONE", n, "with the earlier picture", hp.mean().round(3), round(time.time() - t0), "s", flush=True)
