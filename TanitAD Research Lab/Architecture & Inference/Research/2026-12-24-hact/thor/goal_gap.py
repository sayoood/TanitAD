"""goal_gap.py tr|d N: are the goals of the model that makes the training plans (young_Mf0_7779.pt, the start of Tf0's recipe; it reads the stored numbers per patch) better on scenes it has learned from than on scenes it has never seen?
Its goals at 2, 4, 6 s against the human's places, on N scenes of pack2_tr4k (training) or pack2_d (never trained on). Processor."""
import os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W = R + "work2/"; T = R + "tree_8feae46f70b4/stack"; sys.path[:0] = [T, T + "/scripts"]; torch.set_num_threads(3)
import hact2_train as TR
which, n = sys.argv[1], int(sys.argv[2]); z = np.load(W + {"tr": "pack2_tr4k.npz", "d": "pack2_d.npz"}[which]); N = len(z["token"]); mine = np.sort(np.random.default_rng(0).permutation(N)[:n]); sub = R + f"p/gg_{which}.npz"
np.savez(sub, **{k: (z[k][mine] if z[k].ndim and len(z[k]) == N else z[k]) for k in z.files}); m, k = TR.load_model(R + "runs2/young_Mf0_7779.pt", "cpu"); assert not m.cfg.eye_rank; d = TR.Scenes(sub, W + "p1/cells.npy", "cpu"); os.remove(sub); G, t0 = [], time.time()
with torch.inference_mode():
    for i in range(0, n, 16):
        x = TR.score_inputs(d.batch(torch.arange(i, min(i + 16, n)), None, 2)); x.update({q: x[q][:, :2] for q in ("cand", "base", "off_cmd")}); G.append(torch.stack(m.score(**x)["goal"], 1)[..., :4].float().numpy())
t = time.time() - t0; np.savez(R + f"p/goal_gap_{which}.npz", rows=mine, goals=np.concatenate(G), log=d.log.astype(str), human=d.log_xy[:, [3, 7, 11]].numpy(), ok=d.log_ok[:, [3, 7, 11]].numpy(), v0=d.ego[:, 0].numpy() * 10, cmd=d.nav.argmax(-1).numpy()); print("ZZGOALGAP", which, n, "scenes", round(t), "s,", round(t / n, 3), "s per scene")
