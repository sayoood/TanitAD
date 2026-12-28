"""training python, processor. y_hact.py in|swap K : HAct 2 (Tf0) alone, form P of free_nt.py: 298 own plans through its own goals and fixed shapes, price 1.2 on its own doubt, no planner, no ranking."""
import sys, time
import numpy as np, torch
from y_com import *
paths(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
import hact2_train as TR, hact2_data as D2
from tanitad.models import hact as H1, hact2 as M
from tanitad.eval import r10rl_families as RF
kind, k = sys.argv[1], int(sys.argv[2]); Q = H + "p/"
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(q[1:]) for q in F2.files if q[0] == "E")   # as in free_nt.py
src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]')
body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
E_ = {int(q[1:]): F2[q] for q in F2.files if q[0] == "E" and q[1:].isdigit()}
pk = W + f"{kind}_part{k}.npz"; P = np.load(pk); N = len(P["token"]); v, cmd = P["v0"].astype(float), P["cmd"]; grp = np.minimum((v // 2).astype(int), top)
m, _ = TR.load_model(RUN, "cpu"); assert m.cfg.say == "factors"; d = TR.Scenes(pk, W + f"cells{k}/cells.npy", "cpu"); TR.same_eyes(m, d.rec, RUN)
out, t0 = {}, time.time(); put = lambda q, y: out.setdefault(q, []).append(np.asarray(y))
with torch.inference_mode():
    for j in range(0, N, 16):
        r = torch.arange(j, min(j + 16, N)); x = TR.score_inputs(d.batch(r, None, 2)); assert not x["has_prev"].any()
        o0 = m.score(**{**x, "base": torch.zeros_like(x["base"])}); g = torch.stack(o0["goal"], 1).numpy()
        if j == 0:     # control: the goals do not depend on the plans handed in (no planner)
            rnd = torch.randn(len(r), 5, 12, 2, generator=torch.Generator().manual_seed(1)) * 5
            o9 = m.score(**{**x, "cand": rnd, "base": torch.zeros(len(r), 5), "off_cmd": torch.zeros(len(r), 5)}); dg = float((torch.stack(o9["goal"], 1) - torch.stack(o0["goal"], 1)).abs().max()); print("goals with other plans differ by", dg); assert dg < 1e-4
        i = r.numpy()
        F = np.concatenate([np.stack([fan(q.astype(float), s) for q, s in zip(g, v[i])]), np.stack([E_[q] for q in grp[i]])], 1).astype(np.float32); nF = F.shape[1]; assert nF == 298
        off = np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, cmd[i])])
        o1 = m.score(**{**x, "base": torch.zeros(len(i), nF), "cand": H1.resample_knots(torch.from_numpy(F)).to(x["cand"]), "off_cmd": torch.from_numpy(off).to(x["off_cmd"])})
        sc = o1["score"].float().numpy().astype(float); db = 1 - o1["ok"].float().numpy()[..., :3].astype(float).prod(-1); ar = (sc - M.SAY_SCALE * (1.2 * db)).argmax(1)
        assert np.isfinite(sc).all()
        put("plan", F[np.arange(len(i)), ar]); put("pick", ar); put("goal", g[..., :2]); put("doubt", db[np.arange(len(i)), ar])
        if j % 160 == 0:
            print(j, "of", N, round(time.time() - t0), "s", flush=True)
np.savez(W + f"plan_{kind}{k}.npz", token=P["token"], **{q: np.concatenate(v_) for q, v_ in out.items()}); print("ZZY_HACT done", kind, k, N, round(time.time() - t0), "s")
