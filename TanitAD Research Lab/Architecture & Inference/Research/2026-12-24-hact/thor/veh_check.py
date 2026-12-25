"""veh_check.py : tanitad.models.vehicle against NAVSIM's own simulator (work2/drive/sample_d.npz, made by drive.py). Reading only."""
import sys, time, numpy as np, torch
sys.path.insert(0, sys.argv[1]); from tanitad.models import vehicle as V
H = "/home/nvidia/hact"; torch.set_num_threads(3); q = np.load(f"{H}/work2/drive/sample_d.npz"); f = np.load(f"{H}/work2/pack2_d.npz"); I = q["row"]; fan, v0, a0 = f["fan"][I], f["v0"][I], f["a0"][I]; n, k = fan.shape[:2]
t = time.time(); K = torch.from_numpy(fan).reshape(-1, 8, 2); P = V.plan_poses(K).reshape(n, k, 8, 3).numpy(); print("heading handed over: largest difference %.2e rad" % np.abs(np.angle(np.exp(1j * (P[..., 2] - q["yaw"])))).max())
for nm, vv in (("measured speed", v0), ("speed ahead", q["start"][:, 3])):
    D = V.drive(K, torch.from_numpy(np.repeat(vv, k)), torch.from_numpy(np.repeat(a0, k))).reshape(n, k, 8, 4).numpy(); e = np.abs(D - q["drive"]); e[..., 2] = np.abs(np.angle(np.exp(1j * (D[..., 2] - q["drive"][..., 2]))))
    print("%-15s place: largest %.2e m, 99.9 %% %.2e | heading: largest %.2e, 99.9 %% %.2e | speed: largest %.2e" % (nm, e[..., :2].max(), np.quantile(e[..., :2], .999), e[..., 2].max(), np.quantile(e[..., 2], .999), e[..., 3].max()), "| plans off by more than 1 cm:", int((e[..., :2].max((-1, -2)) > .01).sum()), "of", n * k, "| %.0f s" % (time.time() - t))
