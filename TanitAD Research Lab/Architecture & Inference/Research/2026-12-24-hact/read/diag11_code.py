"""EXPLORATORY, post hoc, CPU, nothing of HAct is changed. Diagnosis 11: the finished plan code of V0 and V1 for every plan of the scenes of diagnosis 6. usage: diag11_code.py DIR"""
import sys
T = "/home/nvidia/hact/tree_371d0f15361e/stack"; sys.path[:0] = [T, T + "/scripts"]
import numpy as np, torch
import hact_train as TR
from tanitad.models import hact as H
torch.set_num_threads(10); D, W = sys.argv[1], "/home/nvidia/hact/work"
for r in ("V0", "V1"):
    m, _ = TR.load_model(f"/home/nvidia/hact/runs/{r}/final.pt", "cpu"); st = None
    for n, s in (("fit", "train"), ("val", "train"), ("r2", "r2")):
        rows = np.load(f"{D}/{n}_rows.npy"); P = np.load(f"{W}/pack_{s}.npz"); fan, v0 = P["fan"][rows].astype(np.float32), P["v0"][rows].astype(np.float32); out = np.zeros((len(rows), 149, 256), np.float16)
        with torch.inference_mode():
            for a in range(0, len(rows), 32):
                c = H.resample_knots(torch.from_numpy(fan[a:a + 32])); b = len(c); e = m.act1(H.plan_actions(c.reshape(b * 149, 12, 2), torch.from_numpy(v0[a:a + 32])[:, None].expand(b, 149).reshape(-1))); p = m.plan_code(e).reshape(b, 149, 256)
                if st is None: st = (p.reshape(-1, 256).mean(0), p.reshape(-1, 256).std(0).clamp_min(1e-3))
                out[a:a + 32] = ((p - st[0]) / st[1]).clamp(-50, 50).numpy()
        assert np.isfinite(out).all(); np.save(f"{D}/code_{r}_{n}.npy", out); print(r, n, out.shape, flush=True)
