"""tp_nt_cells.py ARM : control of card H-HACT2-27, processor only: the picture numbers of 48 scenes of R1 (every 43rd, the ones `tp_nt.py score` reads with NT_TRY=r1) as the encoder of ARM gives them, into work2/p_r1_<ARM>nt.
The file has the full length, rows that were not made stay zero (sparse on the disk). The same calls as hact2_data.py feats --r1 --eyes, without the graphics card."""
import argparse, json, os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; T = R + "tree_8f1e751356fe/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; ARM = sys.argv[1]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
import hact2_data as D2, hact2_train as TR
O = R + f"work2/p_r1_{ARM}nt/"; os.makedirs(O, exist_ok=True); st = json.load(open(R + "work2/p_r1/state.json")); f = np.load(R + "work2/pack2_r1s0.npz")["frames"]; rows = np.arange(0, len(f), 43)[:48]; want = np.unique(f[rows][:, :2]); assert (want >= 0).all() and f.max() < st["n"]
a = argparse.Namespace(r1=True, site="", work="", back=2); items, site = D2.items_of(a); assert len(items) == st["n"] and [list(k) for k, _ in items] == json.load(open(R + "work2/p_r1/keys.json"))["keys"]
vit = D2.encoder("/home/nvidia/tanit-astra-research/models/dinov3_l", st["tap"]).eval().to(torch.bfloat16); eyes, es = TR.eyes_of(R + f"runs2/{ARM}/final.pt", "cpu"); bank = site["bank"] if site else D2.D.NTR + "frame_bank"
arr = np.lib.format.open_memmap(O + "cells.npy", mode="w+", dtype=np.float16, shape=(st["n"], 1664, 96)); t0 = time.time(); k = 0; old = np.load(R + "work2/p_r1/cells.npy", mmap_mode="r"); far = []
with torch.inference_mode():
    for i, im, t in torch.utils.data.DataLoader(torch.utils.data.Subset(D2.frames(items, bank), want.tolist()), batch_size=4, num_workers=0):
        y = TR.look(eyes, vit, im).float().numpy(); assert np.isfinite(y).all() and y.std() > .05 and not (t.numpy() == D2.D.NO_FRAME).any(); arr[i.numpy()] = y; far.append(float(np.abs(y - old[i.numpy()]).mean())); k += len(i); print(k, "of", len(want), round((time.time() - t0) / k, 2), "s per picture", flush=True)
np.savez(O + "basis.npz", mu=eyes.mu.cpu().numpy(), v=eyes.out.detach().cpu().numpy(), sd=eyes.sd.cpu().numpy()); np.save(O + "rig.npy", np.load(R + "work2/p_r1/rig.npy")); arr.flush(); json.dump({**st, "eyes": es}, open(O + "state.json", "w")); print("ZZTPNTCELLS done", len(want), "pictures, eyes", es, "mean distance to the published encoder's numbers", round(float(np.mean(far)), 3))
