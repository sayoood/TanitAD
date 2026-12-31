"""EXPLORATORY, post hoc, inference only: how much of the gain needs the image? The same trained scorer reads (a) its own scene, (b) the image of a scene from another log, (c) no earlier frame.
Everything else (plans, planner key, ego motion, command) stays the scene's own. usage: diag5_image.py OUT.txt"""
import json, sys
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, torch
import hact_train as TR
from tanitad.models import hact as H
src = open("/home/nvidia/hact/diag2_read.py").read().split("for s, tag in")[0]; exec(src)
F = "/home/nvidia/hact/work/v8x20/feats.npy"; out = open(sys.argv[1], "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.write(s + "\n"); out.flush()
for s in ("r2", "r1s0"):
    P = {k: v for k, v in np.load(f"{W}/pack_{s}.npz").items() if k in ("token", "key", "terms", "log", "pick")}
    D = TR.Scenes(f"{W}/pack_{s}.npz", F, "cuda"); n = D.n; log = P["log"].astype(str)
    r = np.random.default_rng(20261224); perm = r.permutation(n)
    for _ in range(100):                                                   # partner scenes from another log
        bad = np.flatnonzero(log[perm] == log)
        if not len(bad): break
        o = r.choice(n, len(bad)); perm[bad], perm[o] = perm[o], perm[bad]
    assert (log[perm] != log).all(); perm = torch.from_numpy(perm).cuda()
    b0, ok = std(P["key"]); pd = pdms(P["terms"]); i = np.arange(n); pk = P["pick"]
    gains = {}
    for run in ("V0", "V1"):
        m, _ = TR.load_model(f"/home/nvidia/hact/runs/{run}/final.pt", "cuda"); I = np.load(f"{W}/infer/{run}_{s}.npz")
        for mode in ("own", "foreign", "noprev"):
            res, sub = [], []
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                for a in range(0, n, 16):
                    rows = torch.arange(a, min(a + 16, n), device="cuda"); b = D.batch(rows); x, xok = b["x"], b["x_ok"]
                    if mode == "foreign": q = D.batch(perm[rows]); x, xok = q["x"], q["x_ok"]
                    hp = xok[:, 0].bool() if mode != "noprev" else torch.zeros(len(rows), dtype=torch.bool, device="cuda")
                    o = m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=m.states(x[:, 1], x[:, 0], hp))
                    res.append(torch.stack([m.cfg.lam[j] * o["res"][l].float() for j, l in enumerate(H.LEVELS)], -1).cpu().numpy())
                    sub.append(torch.stack([torch.sigmoid(o["sub"][t].float()) for t in TR.TERMS], -1).cpu().numpy())
            res, sub = np.concatenate(res), np.concatenate(sub)
            if mode == "own": say(s, run, "control: own image against the banked residuals, largest difference", float(np.abs(res - I["res"]).max()))
            p = np.where(ok, b0 + res.astype(np.float64).sum(-1), -np.inf).argmax(1); g = pd[i, p] - pd[i, pk]; gains.setdefault(mode, []).append(g)
            say(s, run, mode, "gain", boot(g, log), "| AUC NC DAC TTC", *(auc(sub[..., j], P["terms"][..., j], ok) for j in range(3)), "| EP rank corr", rho(sub[..., 4], P["terms"][..., 4], ok), "| picks changed", round(float((p != pk).mean()), 3))
    a = {k: np.mean(v, 0) for k, v in gains.items()}
    for k in ("own", "foreign", "noprev"): say(s, "both seeds", k, "gain", boot(a[k], log))
    say(s, "own minus foreign", boot(a["own"] - a["foreign"], log), "| own minus noprev", boot(a["own"] - a["noprev"], log))
    del D; torch.cuda.empty_cache()
say("ZZDIAG5_DONE")
