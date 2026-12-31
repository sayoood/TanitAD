"""training python, processor. y_cells.py K : the encoder's numbers (Tf0's eyes) of the pictures of part K, into cells{K}/cells.npy."""
import hashlib, json, sys, time
import numpy as np, torch
from y_com import *
paths(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
import hact2_data as D2
import hact2_train as TR
k = int(sys.argv[1]); z = np.load(W + "in.npz"); scenes = z["scene"][k::NPART]; n = len(scenes); d = W + f"cells{k}/"
sha = hashlib.sha256(json.dumps(scenes.tolist()).encode()).hexdigest(); assert sha == str(np.load(W + f"in_part{k}.npz")["frames_sha"])
vit = D2.encoder(DINO, "14").eval().to(torch.bfloat16); eyes, es = TR.eyes_of(RUN, "cpu")
done = json.load(open(d + "done.json"))["done"] if os.path.exists(d + "done.json") else 0
arr = np.lib.format.open_memmap(d + "cells.npy", mode="r+" if done else "w+", dtype=np.float16, shape=(n, 1664, 96)); t0 = time.time()
with torch.inference_mode():
    for a in range(done, n, 2):
        im = np.concatenate([np.load(BANK + f"frames/{s}.npy") for s in scenes[a:a + 2]]); assert im.shape[1:] == (416, 1024, 3) and im.dtype == np.uint8
        x = TR.look(eyes, vit, torch.from_numpy(im)).float().numpy(); assert np.isfinite(x).all() and x.std() > 0.05
        arr[a:a + len(x)] = x
        if (a + 2) % 20 == 0 or a + 2 >= n:
            arr.flush(); json.dump({"done": min(a + 2, n)}, open(d + "done.json", "w"))
        if (a // 2) % 20 == 0:
            print(a, "of", n, round((time.time() - t0) / (a + len(x) - done), 2), "s per picture", flush=True)
arr.flush(); state(d, n, sha, es); print("ZZY_CELLS done", k, n, round(time.time() - t0), "s")
