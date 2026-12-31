"""aug_real.py ARM [N] : exploratory, reading only. An arm that never saw a mirrored or moved scene judges the plans of held-out scenes laid out in those ways. If the geometry is right it still picks well; planted faults (picture not mirrored; map turned the wrong way for the picture) must cost much more."""
import sys, numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_dev7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact2_train as TR
from tanitad.models import hact2 as M
arm, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1200
z = np.load(f"{H}/work2/pack2_d.npz"); w = np.sort(np.random.default_rng(1).choice(len(z["token"]), N, replace=False)); np.savez("/tmp/aug_d.npz", **{q: (z[q][w] if z[q].ndim and len(z[q]) == len(z["token"]) else z[q]) for q in z.files})
d = TR.Scenes("/tmp/aug_d.npz", f"{H}/work2/p1/cells.npy", "cuda"); m, _ = TR.load_model(f"{H}/runs2/{arm}/final.pt", "cuda"); T = d.pdms.double().cpu()
def run(mirror=False, f=None, bad=None):
    out = []
    for i in range(0, d.n, 16):
        rows = torch.arange(i, min(i + 16, d.n), device="cuda"); b = d.batch(rows, None, 2); o = b
        if mirror: b = M.mirrored(b, torch.ones(len(rows), dtype=torch.bool, device="cuda"))
        if bad == "picture": b["cells"] = o["cells"]
        g = None if f is None else torch.tensor([f], device="cuda").float().expand(len(rows), 3); h = g if bad != "turn" else -g
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            pose = torch.stack([M.past_pose(b["ego"]), torch.zeros_like(b["ego"])], 1); e, _ = m.look(b["cells"].flatten(0, 1), b["rig"].flatten(0, 1), pose.flatten(0, 1), None if h is None else h.repeat_interleave(2, 0)); e = e.reshape(len(rows), 2, *e.shape[1:])
            s = m.score(**TR.score_inputs(b), _e=e, _f=g)["score"]
        out.append(s.double().masked_fill(~d.ok[rows], -1e9).argmax(1).cpu())
    p = torch.cat(out); return p, 100 * T[torch.arange(d.n), p].mean().item()
p0, v0 = run(); print("scenes", d.n, "planner %.2f" % (100 * T[torch.arange(d.n), torch.where(d.ok, d.base, -99).argmax(1).cpu()].mean()), "| as it is %.2f" % v0)
r = np.radians
for n, k in (("mirrored", dict(mirror=True)), ("mirrored, picture left as it was (fault)", dict(mirror=True, bad="picture")), ("turned 5 degrees", dict(f=(0, 0, r(5)))), ("turned 10 degrees", dict(f=(0, 0, r(10)))), ("turned -10 degrees", dict(f=(0, 0, -r(10)))), ("turned 10 degrees, picture the wrong way (fault)", dict(f=(0, 0, r(10)), bad="turn")), ("moved 2 m ahead, 2 m left", dict(f=(2., 2., 0))), ("mirrored, turned 10, moved 2", dict(mirror=True, f=(2., -2., r(10))))):
    p, v = run(**k); print("%-50s %.2f | same pick %.0f %%" % (n, v, 100 * (p == p0).double().mean()))
