"""views.py ARM TREE [SET] : exploratory, reading only. One model judges every scene in several layouts of the same picture (as it is, mirrored, the ground map moved or turned a little); its beliefs are averaged. No training, no added weights. Writes infer/<ARM>v<name>_<set>.npz with the columns of the reader."""
import sys, numpy as np, torch
H = "/home/nvidia/hact"; arm, T0 = sys.argv[1], f"{H}/{sys.argv[2]}/stack"; S = sys.argv[3] if len(sys.argv) > 3 else "d"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact2_train as TR, hact2_read as R2, hact_read as R1
from tanitad.models import hact2 as M
P = np.load(f"{H}/work2/pack2_{S}.npz"); d = TR.Scenes(f"{H}/work2/pack2_{S}.npz", f"{H}/work2/{'p_r1' if S == 'r1s0' else 'p1'}/cells.npy", "cuda"); m, _ = TR.load_model(f"{H}/runs2/{arm}/final.pt", "cuda"); r = np.radians
V = {"o": (0, 0, 0, 0), "m": (1, 0, 0, 0), "a": (0, 1.5, 0.7, 0), "b": (0, -1.0, -0.7, 0), "l": (0, 0, 0, r(4)), "r": (0, 0, 0, -r(4)), "ma": (1, 1.5, 0.7, 0), "mb": (1, -1.0, -0.7, 0)}
B = {}
for n, (mi, *f) in V.items():
    ok, ep = [], []
    for i in range(0, d.n, 16):
        rows = torch.arange(i, min(i + 16, d.n), device="cuda"); b = d.batch(rows, None, 2)
        if mi: b = M.mirrored(b, torch.ones(len(rows), dtype=torch.bool, device="cuda"))
        g = torch.tensor([f], device="cuda").float().expand(len(rows), 3) if any(f) else None
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            pose = torch.stack([M.past_pose(b["ego"]), torch.zeros_like(b["ego"])], 1); e, _ = m.look(b["cells"].flatten(0, 1), b["rig"].flatten(0, 1), pose.flatten(0, 1), None if g is None else g.repeat_interleave(2, 0))
            o = m.score(**TR.score_inputs(b), _e=e.reshape(len(rows), 2, *e.shape[1:]), _f=g)
        ok.append(o["ok"].float().cpu()); ep.append(o["ep"].float().cpu())
    B[n] = np.concatenate([torch.cat(ok).numpy(), torch.cat(ep).numpy()[..., None]], -1).astype(np.float64)
fin = np.isfinite(P["key"]); k0 = np.where(fin, R1.std64(P["key"]), 0); log = P["log"].astype(str); Q = {k: P[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok")}
def rule(u, w=5, wd=.05): return np.where(fin, u[..., 1] * u[..., 0] * (w * u[..., 2] + 5 * u[..., 4] + 2) / (w + 7) - .05 * P["off_cmd"] - wd * (1 - u[..., 3]) + .05 * k0, -1e9).argmax(1)
base = R2.values(Q, rule(B["o"])); pl = [R2.values(Q, R1.pick(P["key"], np.load(f"{H}/work2/infer/PL{t}_{S}.npz")["res"])) for t in (0, 1)]; pl = (pl[0]["PDMS"] + pl[1]["PDMS"]) / 2
for name, c in (("as it is", "o"), ("mirrored alone", "m"), ("moved alone", "a"), ("turned alone", "l"), ("as it is + mirrored", "o m"), ("+ moved twice", "o a b"), ("+ turned twice", "o l r"), ("+ moved, turned", "o a b l r"), ("all eight", "o m a b l r ma mb"), ("as it is x2 + mirrored", "o o m")):
    u = np.mean([B[x] for x in c.split()], 0)
    for w, wd in ((5, .05), (15, .2)):
        v = R2.values(Q, rule(u, w, wd)); f = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(R2.boot(x, log)); print("%s %s %-24s %-8s" % (S, arm, name, "careful" if w > 5 else "built-in"), " ".join("%s %.2f" % (k, np.nanmean(v[k])) for k in ("PDMS", "NC", "DAC", "TTC", "EP", "direction", "command")), "| minus as it is", f(v["PDMS"] - base["PDMS"]), "TTC", f(v["TTC"] - base["TTC"]), "| minus PL", f(v["PDMS"] - pl), flush=True)
np.savez(f"{H}/work2/infer/VIEWS_{arm}_{S}.npz", **{k: v.astype(np.float32) for k, v in B.items()})
