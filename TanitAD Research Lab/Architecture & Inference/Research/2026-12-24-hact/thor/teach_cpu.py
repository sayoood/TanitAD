"""teach_cpu.py ARM PART PARTS: a teacher's picks on training scenes (pack2_tr4k), on the processor beside a running training. Same call as hact2_read.py infer."""
import sys, os
import numpy as np, torch
H = "/home/nvidia/hact"; T0 = f"{H}/tree_96356c468156/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; torch.set_num_threads(2)
import hact2_train as TR, hact_read as R1
a, i, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m, rec = TR.load_model(f"{H}/runs2/{a}/final.pt", "cpu"); z = np.load(f"{H}/work2/pack2_tr4k.npz"); n = len(z["token"]); I = np.arange(n)[i::k]
p = f"{H}/sim/phys/tr_{i}of{k}.npz"
if not os.path.exists(p): q = {f: (z[f][I] if z[f].shape[:1] == (n,) else z[f]) for f in z.files}; np.savez(p + f".{a}.npz", **q); os.replace(p + f".{a}.npz", p)
d = TR.Scenes(p, sys.argv[4], "cpu", truth=m.cfg.truth); o = TR.infer(m, d, precision="fp32"); key = R1.std64(z["key"][I]); ok = np.isfinite(o["score"]); res = np.zeros((*key.shape, 3)); res[..., 0][ok] = (o["score"] - np.where(np.isfinite(key), key, 0))[ok]
np.savez(f"{H}/sim/phys/{a}_tr_{i}of{k}.npz", token=d.token, rows=I, res=res, sub=np.concatenate([o["ok"], o["ep"][..., None]], -1), p_ref=o["p_ref"]); print("DONE", a, i, len(I))
