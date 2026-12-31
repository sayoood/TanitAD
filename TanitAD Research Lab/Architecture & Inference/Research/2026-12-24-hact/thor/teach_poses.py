"""poses.py: every plan of D as the car really drives it (vehicle.py, the drive NAVSIM scores), every 0.2 s to 4 s: x, y, heading. CPU."""
import sys, numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; torch.set_num_threads(4)
from tanitad.models.vehicle import drive
z = np.load(f"{H}/work2/pack2_d.npz"); f = torch.from_numpy(z["fan"].astype(np.float32)); n, K = f.shape[:2]; v, a = (torch.from_numpy(z[k].astype(np.float32))[:, None].expand(-1, K).reshape(-1) for k in ("v0", "a0")); f = f.reshape(-1, 8, 2)
out = torch.cat([drive(f[i:i + 60000], v[i:i + 60000], a[i:i + 60000], 2)[..., :3] for i in range(0, len(f), 60000)]); np.save(f"{H}/sim/phys/poses_d.npy", out.reshape(n, K, 20, 3).numpy()); print("poses", tuple(out.shape))
