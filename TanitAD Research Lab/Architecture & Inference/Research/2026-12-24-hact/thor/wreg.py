"""Sets the one open value of PREREG_HACT_PATH.md before any training: how much smaller must the world-model terms be so that their pull on the layers every level shares equals the pull of planning?
Measured on the finished runs of arm B, on training scenes, CPU, no weight is changed. usage: wreg.py FEATS N_ROWS_DONE OUT.json"""
import json, sys, numpy as np, torch
T = "/home/nvidia/hact/tree_dev/stack"; sys.path[:0] = [T, T + "/scripts"]
import hact_train as TR
from tanitad.models import hact as H
torch.set_num_threads(5); W = "/home/nvidia/hact/work"; F, DONE, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
P = dict(np.load(f"{W}/pack_train.npz")); ok = np.flatnonzero((P["frames"] < DONE).all(1)); pick = np.sort(np.random.default_rng(20261224).choice(ok, 192, replace=False)); sub = OUT + ".npz"
np.savez(sub, **{k: v[pick] for k, v in P.items()}); print("scenes to choose from", len(ok), "logs in the sample", len(set(P["log"][pick])), flush=True)
TR.feats_grid = lambda f: "4x10"                                           # the file is still being written; only finished rows are read
D = TR.Scenes(sub, F, "cpu", limit=192); R = {}
for run in ("B0", "B1"):
    k = torch.load(f"/home/nvidia/hact/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False); c = TR.FitConfig.from_dict({**k["fit"], "path": "off", "w_reg": 1.0, "grid": k["fit"].get("grid", "4x10")})
    m = H.HAct(TR.model_config(c)); m.load_state_dict(k["model"]); m.train(); h = m.cfg; sh = [p for n, p in m.named_parameters() if n.startswith(("x_in", "no_prev", "enc."))]
    for b in range(6):
        rows = torch.arange(b * 32, b * 32 + 32); g = torch.Generator().manual_seed(b); torch.manual_seed(b); lo = m.loss(D.batch(rows, D.choose(rows, c.k_top, c.k_rand, g)))
        plan = h.w_sel * lo["sel"] + h.w_sub * lo["sub"]; reg = sum(h.gamma[i] * lo[f"idm_{n}"] + h.beta[i] * lo[f"sig_{n}"] + (h.act_sigreg * lo[f"asig_{n}"] if i else 0) for i, n in enumerate(H.LEVELS))
        nrm = lambda v: float(torch.cat([(q if q is not None else torch.zeros_like(p)).reshape(-1) for q, p in zip(torch.autograd.grad(v, sh, retain_graph=True, allow_unused=True), sh)]).norm())
        a, z = nrm(plan), nrm(reg); R.setdefault(run, []).append([a, z]); print(run, b, "planning", round(a, 4), "world-model terms", round(z, 2), "ratio", round(z / a, 1), flush=True)
v = np.array([x for r in R.values() for x in r]); r = float(np.exp(np.log(v[:, 1] / v[:, 0]).mean())); print("ZZWREG geometric mean ratio", round(r, 1), "-> weight", round(1 / r, 5))
json.dump({"ratio_geometric_mean": r, "weight": 1 / r, "per_batch_planning_and_reg": R, "scenes": 192, "frames_done": DONE}, open(OUT, "w"), indent=1)
