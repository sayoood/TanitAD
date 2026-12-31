"""video3: picture numbers of the 334 moments as Jf0's encoder gives them (the sister model that names manoeuvres and places up to 30 s). v3_feats.py I N | v3_feats.py say : its level outputs. Processor only."""
import hashlib, json, os, sys, time, numpy as np, torch
R = "/home/nvidia/hact/"; T = R + "tree_8f1e751356fe/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; O = R + "video3/"; J = O + "j/"; W = R + "work_nt/"; RUN = R + "runs2/Jf0/final.pt"; os.makedirs(J + "cells", exist_ok=True)
import hact2_data as D2, hact2_train as TR
P = np.load(O + "pack.npz"); z = np.load(W + "in2_nts0.npz"); fr = z["frames"][P["rows"]]; use = np.unique(fr[fr >= 0])
if sys.argv[1] != "say":
    i, n = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(3); u = use[i::n]; items = json.load(open(W + "p2_Tp0/keys.json"))["keys"] if os.path.exists(W + "p2_Tp0/keys.json") else None; B = "/home/nvidia/r8ns/navtest/frame_bank/"; ix = json.load(open(B + "index.json"))["tokens"]
    vit = D2.encoder("/home/nvidia/tanit-astra-research/models/dinov3_l", "14").eval().to(torch.bfloat16); eyes, sha = TR.eyes_of(RUN, "cpu"); out, t0 = np.zeros((len(u), 1664, 96), np.float16), time.time()
    with torch.inference_mode():
        for a in range(0, len(u), 4):
            q = []
            for r in u[a:a + 4]: t, j = items[r]; e = ix[t[3:]]; q.append(np.load(B + os.path.basename(e["file"].replace("\\", "/")), mmap_mode="r")[e["rows"][j + 3]])
            out[a:a + len(q)] = TR.look(eyes, vit, torch.from_numpy(np.stack(q))).float().numpy()
            if a % 20 == 0: print(a, len(u), round((time.time() - t0) / (a + len(q)), 2), "s per picture", flush=True)
    np.savez(J + f"feat{i}.npz", rows=u, x=out, eyes=sha); print("DONE", i)
else:
    F = [np.load(J + f"feat{i}.npz") for i in range(int(sys.argv[2]))]; r, x = np.concatenate([f["rows"] for f in F]), np.concatenate([f["x"] for f in F]); o = np.argsort(r); assert np.array_equal(r[o], use); np.save(J + "cells/cells.npy", x[o]); np.save(J + "cells/rig.npy", np.load(O + "cells/rig.npy")); st = json.load(open(O + "cells/state.json")); json.dump({**st, "eyes": str(F[0]["eyes"])}, open(J + "cells/state.json", "w"))
    m, _ = TR.load_model(RUN, "cpu"); e = m.eyes; np.savez(J + "cells/basis.npz", mu=e.mu.numpy(), v=e.out.detach().numpy(), sd=e.sd.numpy()); torch.set_num_threads(6)
    import inspect; kw = {"cams": True} if "cams" in inspect.signature(TR.Scenes.__init__).parameters else {}; d = TR.Scenes(O + "pack.npz", J + "cells/cells.npy", "cpu", **kw); TR.same_eyes(m, d.rec, RUN); out = {}
    with torch.inference_mode():
        for j in range(0, d.n, 16):
            q = m.score(**TR.score_inputs(d.batch(torch.arange(j, min(j + 16, d.n)), None, 2)))
            for k, v in {**q["levels"], "goal": torch.stack(q["goal"], 1)}.items(): out.setdefault(k, []).append(v.float().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}; np.savez(O + "levels.npz", rows=P["rows"], **out); print("ZZV3SAY", {k: v.shape for k, v in out.items()})
