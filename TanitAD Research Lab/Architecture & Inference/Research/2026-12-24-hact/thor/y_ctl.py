"""training python, processor. Control on navtest: 20 scenes, both pictures, made the way y_cells.py makes them; the adopted form (planner's plans and ranking) must pick what the stored graphics-card read picked.
Keeps the 40 pictures' numbers for the later comparison with the graphics card's (y_enc.py)."""
import hashlib, json, shutil, time
import numpy as np, torch
from y_com import *
paths(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 9)))
import hact2_data as D2, hact2_train as TR, hact_read as R1
C = Y + "ctl/"; os.makedirs(C + "cells", exist_ok=True)
z = np.load(WN + "in2_nts0.npz"); n = len(z["token"]); rows = np.arange(20) * (n // 20); fr = z["frames"][rows]; use = np.unique(fr[fr >= 0])
toks = json.load(open(WN + "tokens_nt.json"))["tokens"]; items = sorted((("nt:" + t, j - 3), ("bank", t, j)) for t in toks for j in (2, 3))
assert hashlib.sha256(json.dumps([[*k] for k, _ in items]).encode()).hexdigest() == str(z["frames_sha"])
B = "/home/nvidia/r8ns/navtest/frame_bank/"; ix = json.load(open(B + "index.json"))["tokens"]
vit = D2.encoder(DINO, "14").eval().to(torch.bfloat16); eyes, es = TR.eyes_of(RUN, "cpu"); out, t0 = np.zeros((len(use), 1664, 96), np.float16), time.time()
with torch.inference_mode():
    for a in range(0, len(use), 2):
        q = []
        for r in use[a:a + 2]:
            _, (_, t, j) = items[r]; e = ix[t]; q.append(np.load(B + os.path.basename(e["file"].replace("\\", "/")), mmap_mode="r")[e["rows"][j]])
        out[a:a + len(q)] = TR.look(eyes, vit, torch.from_numpy(np.stack(q))).float().numpy()
sha = hashlib.sha256(use.tobytes()).hexdigest()
np.save(C + "cells/cells.npy", out); np.save(C + "cells/rig.npy", np.load(WN + "p2_Tf0/rig.npy")[use]); shutil.copyfile(WN + "p2_Tf0/basis.npz", C + "cells/basis.npz"); state(C + "cells/", len(use), sha, es)
np.save(C + "use.npy", use)
q = {k: (z[k][rows] if z[k].shape[:1] == (n,) else z[k]) for k in z.files}; q["frames"], q["frames_sha"] = np.where(fr >= 0, np.searchsorted(use, fr), -1), sha; np.savez(C + "pack.npz", **q)
m, _ = TR.load_model(RUN, "cpu"); d = TR.Scenes(C + "pack.npz", C + "cells/cells.npy", "cpu"); TR.same_eyes(m, d.rec, RUN)
with torch.inference_mode():
    r = torch.arange(20); o = m.score(**TR.score_inputs(d.batch(r, None, 2))); mine = o["score"].float().masked_fill(~d.ok[r], float("-inf")).argmax(1).numpy()
s = np.load(WN + "infer/Tf0_nts0.npz"); assert np.array_equal(s["token"][rows], z["token"][rows]); stored = R1.pick(z["key"][rows], s["res"][rows])
dist = np.linalg.norm(z["fan"][rows, mine] - z["fan"][rows, stored], axis=-1)[:, 5]
res = {"scenes": 20, "pictures": len(use), "same pick as the stored graphics-card read": int((mine == stored).sum()), "largest distance of the two picks after 4 s, m": round(float(dist.max()), 3), "seconds": round(time.time() - t0)}
json.dump(res, open(C + "picks.json", "w")); print("ZZY_CTL", res)
