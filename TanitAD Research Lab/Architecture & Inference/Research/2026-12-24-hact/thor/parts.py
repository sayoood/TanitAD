"""parts.py ARM SET CELLS OUT: the parts of HAct 2's trained score per plan: say of each level's free correction, distance to its own goal at 4 s, price of the command, factors. Reading only."""
import sys
import numpy as np, torch
H0 = "/home/nvidia/hact"; T0 = f"{H0}/tree_beb3523bfc70/stack"
sys.path[:0] = [T0, T0 + "/scripts"]
import hact2_train as TR, torch.nn.functional as F
arm, s, cells, out = sys.argv[1:5]
m, _ = TR.load_model(f"{H0}/runs2/{arm}/final.pt", "cuda"); d = TR.Scenes(f"{H0}/work2/pack2_{s}.npz", cells, "cuda")
lv = []; hooks = [r.register_forward_hook(lambda mod, i, o: lv.append((torch.sigmoid(o.float()[..., 1]) * torch.tanh(o.float()[..., 0])))) for r in m.res]
P = {k: [] for k in ("res", "dist", "cmdw", "goal", "ok", "ep")}
with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
    for i in range(0, d.n, 16):
        rows = torch.arange(i, min(i + 16, d.n), device="cuda"); b = d.batch(rows, None, 2); lv.clear()
        o = m.score(**TR.score_inputs(b))
        P["res"].append(torch.stack(lv, -1).cpu()); P["dist"].append((b["cand"][:, :, 7].float() - o["goal"][1][:, None, :2].float()).norm(dim=-1).clamp_max(10).cpu())
        P["cmdw"].append(F.softplus(m.w_cmd(o["g"][2].float()).float())[:, 0].cpu()); P["goal"].append(torch.stack([g.float()[:, :3] for g in o["goal"]], 1).cpu())
        P["ok"].append(o["ok"].float().cpu()); P["ep"].append(o["ep"].float().cpu())
np.savez(out, token=d.token, mix=F.softplus(m.mix.float()).detach().cpu().numpy(), **{k: torch.cat(v).numpy() for k, v in P.items()}); print("ZZPARTS", arm, s, d.n)
