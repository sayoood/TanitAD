import numpy as np
H = "/home/nvidia/hact"; q = np.load(f"{H}/work2/drive/sample_d.npz"); f = np.load(f"{H}/work2/pack2_d.npz"); I = q["row"]; r = np.random.default_rng(3); fan, key = f["fan"][I], f["key"][I]
off = np.abs(np.linalg.norm(q["drive"][:, :, 7, :2] - fan[:, :, 5], axis=-1)).max(1); o = np.argsort(off); v = q["start"][:, 3]; S = np.unique(np.concatenate([o[-6:], r.choice(len(I), 12, False), np.argsort(v)[:3], np.argsort(v)[-3:]])); S = np.concatenate([S, np.setdiff1d(r.permutation(len(I)), S)[:24 - len(S)]])[:24]
C = np.stack([r.choice(149, 12, False) for _ in S]); g = lambda x: np.stack([x[s][c] for s, c in zip(S, C)])
np.savez_compressed("/home/nvidia/hact/dev6/vehicle_navsim.npz", knots=g(fan), v0=q["start"][S, 3], a0=q["start"][S, 5], drive=g(q["drive"]), yaw=g(q["yaw"])); print(len(S), v[S].round(1), off[S].round(1))
