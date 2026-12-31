"""EXPLORATORY, post hoc, CPU, nothing of HAct is changed. Diagnosis 10: the operative-level state of the finished V runs (its input: frames at t0 - 0.5 s and t0, 8 x 20 cells) for the scenes of diagnosis 6. usage: diag10_state.py DIR"""
import sys
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, torch
import hact_train as TR
torch.set_num_threads(10); D, W = sys.argv[1], "/home/nvidia/hact/work"; F = np.load(f"{W}/v8x20/feats.npy", mmap_mode="r")
for r in ("V0", "V1"):
    m, _ = TR.load_model(f"/home/nvidia/hact/runs/{r}/final.pt", "cpu"); st = None
    for n, s in (("fit", "train"), ("val", "train"), ("r2", "r2")):
        rows = np.load(f"{D}/{n}_rows.npy"); fr = np.load(f"{W}/pack_{s}.npz")["frames"][rows][:, :2]; out = np.zeros((len(rows), 160, 256), np.float16)
        with torch.inference_mode():
            for a in range(0, len(rows), 64):
                q = fr[a:a + 64]; x = torch.from_numpy(np.stack([np.stack([np.array(F[i]) if i >= 0 else np.zeros(F.shape[1:], np.float16) for i in w]) for w in q])).float(); z = m.states(x[:, 1], x[:, 0], torch.from_numpy(q[:, 0] >= 0))[0]
                if st is None: st = (z.reshape(-1, 256).mean(0), z.reshape(-1, 256).std(0).clamp_min(1e-3))
                out[a:a + 64] = ((z - st[0]) / st[1]).numpy()
        assert (fr[:, 1] >= 0).all() and np.isfinite(out).all(); np.save(f"{D}/state_{r}_{n}.npy", out); print(r, n, out.shape, "no earlier frame", int((fr[:, 0] < 0).sum()), flush=True)
