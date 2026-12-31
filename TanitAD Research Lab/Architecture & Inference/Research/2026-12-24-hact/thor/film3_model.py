"""video3: what Tp0 (trained on its own plans, adopted on D, card H-HACT2-25) says at every moment of the eight recordings when it drives alone (form P): goals, its own 298 plans, dangers, imagined maps, the pick. Processor only."""
import os, sys, json, time, numpy as np, torch
R = "/home/nvidia/hact/"; T = R + "tree_8f1e751356fe/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; O = R + "video3/"; Q = R + "p/"; RUN = R + "runs2/Tp0/final.pt"; torch.set_num_threads(5)
import hact2_data as D2, hact2_train as TR
from tanitad.models import hact as H1, hact2 as M
from tanitad.eval import r10rl_families as RF
P = np.load(O + "pack.npz"); tok, v, cmd = P["token"].astype(str), P["v0"].astype(float), P["cmd"]; N = len(tok); C = 1.6
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(k[1:]) for k in F2.files if k[0] == "E")      # the 298 plans exactly as tp_nt.py makes them
src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]'); body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
E_ = {int(k[1:]): F2[k] for k in F2.files if k[0] == "E" and k[1:].isdigit()}; grp = np.minimum((v // 2).astype(int), top)
m, _ = TR.load_model(RUN, "cpu"); d = TR.Scenes(O + "pack.npz", O + "cells/cells.npy", "cpu"); TR.same_eyes(m, d.rec, RUN); out, t0 = {}, time.time(); put = lambda k, y: out.setdefault(k, []).append((y.float().numpy() if torch.is_tensor(y) else np.asarray(y)).astype(np.float32)); occ = lambda y: torch.sigmoid(m.occ(y).float())
with torch.inference_mode():
    for j in range(0, N, 16):
        i = np.arange(j, min(j + 16, N)); x = TR.score_inputs(d.batch(torch.as_tensor(i), None, 2)); o0 = m.score(**{**x, "base": torch.zeros_like(x["base"])}); g = torch.stack(o0["goal"], 1); gn = g[..., :3].numpy()
        F = np.concatenate([np.stack([fan(q.astype(float), s) for q, s in zip(gn if False else g.numpy(), v[i])]), np.stack([E_[q] for q in grp[i]])], 1).astype(np.float32); off = np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, cmd[i])])
        K = H1.resample_knots(torch.from_numpy(F)).to(x["cand"]); o = m.score(**{**x, "cand": K, "base": torch.zeros(len(i), F.shape[1]).to(x["base"]), "off_cmd": torch.from_numpy(off).to(x["off_cmd"])})
        ok = o["ok"].float(); s = o["score"].float() - M.SAY_SCALE * C * (1 - ok[..., :3].double().prod(-1)).float()
        put("occ_now", occ(o["z"][0])); put("occ_O", torch.stack([occ(o["fut"][0][:, q]) for q in range(4)], 1)); put("occ_T", torch.stack([occ(o["fut"][1][:, q]) for q in range(6)], 1)); put("goal", g); put("cand", K); put("fan8", F); put("raw", o["score"]); put("score", s); put("haz_O", torch.sigmoid(o["haz"][0])); put("haz_T", torch.sigmoid(o["haz"][1])); put("off", off)
        for k in ("ok", "ep", "prog", "p_ref"): put(k, o[k])
        if j % 64 == 0: print(j, "of", N, round(time.time() - t0), "s", flush=True)
out = {k: np.concatenate(q) for k, q in out.items()}; out["pick"] = out["score"].argmax(1); np.savez_compressed(O + "beliefs.npz", rows=P["rows"], token=tok, cells=m.cell_xy.numpy(), **{k: (q.astype(np.float16) if k.startswith("occ") else q) for k, q in out.items()}); print("ZZV3MODEL", N, {k: q.shape for k, q in out.items()}, "goal plans picked", int((out["pick"] < 100).sum()))
