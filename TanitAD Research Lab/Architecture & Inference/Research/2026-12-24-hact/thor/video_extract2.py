"""What Tf0 (the adopted scorer) believes at every moment of the six clips: goals, imagined maps, dangers per plan and step, progress. CPU only; the picks are compared with the stored run on the GPU.
extract.py feats I N | join N | model"""
import hashlib
import json
import os
import sys
import time

import numpy as np

H = "/home/nvidia/hact/"
T = H + "tree_96356c468156/stack"
sys.path[:0] = [T, T + "/scripts"]
O, W, RUN = os.environ.get("VID", H + "video/"), H + "work_nt/", H + "runs2/Tf0/final.pt"
import torch
import hact2_data as D2
import hact2_train as TR
import hact_data as D
import hact_read as R1

rows = np.array(sorted({r for c in json.load(open(O + "clips.json")) for r in c["rows"]}))
z = np.load(W + "in2_nts0.npz")
fr = z["frames"][rows]
use = np.unique(fr[fr >= 0])
c = sys.argv[1]
if c == "feats":
    i, n = int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(int(os.environ.get("TH", "3")))
    u = use[i::n]
    toks = json.load(open(W + "tokens_nt.json"))["tokens"]
    items = sorted((("nt:" + t, j - 3), ("bank", t, j)) for t in toks for j in (2, 3))
    assert hashlib.sha256(json.dumps([[*k] for k, _ in items]).encode()).hexdigest() == str(z["frames_sha"])
    B = "/home/nvidia/r8ns/navtest/frame_bank/"
    ix = json.load(open(B + "index.json"))["tokens"]
    m = D2.encoder("/home/nvidia/tanit-astra-research/models/dinov3_l", "14").eval().to(torch.bfloat16)
    eyes, sha = TR.eyes_of(RUN, "cpu")
    out, t0 = np.zeros((len(u), 1664, 96), np.float16), time.time()
    with torch.inference_mode():
        for a in range(0, len(u), 2):
            q = []
            for r in u[a:a + 2]:
                _, (_, t, j) = items[r]
                e = ix[t]
                q.append(np.load(B + os.path.basename(e["file"].replace("\\", "/")), mmap_mode="r")[e["rows"][j]])
            out[a:a + len(q)] = TR.look(eyes, m, torch.from_numpy(np.stack(q))).float().numpy()
            if a % 10 == 0:
                print(a, len(u), round((time.time() - t0) / (a + len(q)), 2), "s per picture", flush=True)
    np.savez(O + f"feat{i}.npz", rows=u, x=out, eyes=sha)
    print("DONE", i)
elif c == "join":
    F = [np.load(O + f"feat{i}.npz") for i in range(int(sys.argv[2]))]
    r, x = np.concatenate([f["rows"] for f in F]), np.concatenate([f["x"] for f in F])
    o = np.argsort(r)
    r, x = r[o], x[o]
    assert np.array_equal(r, use)
    os.makedirs(O + "cells", exist_ok=True)
    np.save(O + "cells/cells.npy", x)
    np.save(O + "cells/rig.npy", np.load(W + "p2_Tf0/rig.npy")[use])
    np.savez(O + "cells/basis.npz", **np.load(W + "p2_Tf0/basis.npz"))
    sha = hashlib.sha256(use.tobytes()).hexdigest()
    json.dump({"n": len(use), "done": len(use), "sha": sha, "tap": "14", "d": 96, "patch_grid": "26x64", "eyes": str(F[0]["eyes"])}, open(O + "cells/state.json", "w"))
    n = len(z["token"])
    q = {k: (z[k][rows] if z[k].shape[:1] == (n,) else z[k]) for k in z.files}
    q["frames"], q["frames_sha"] = np.where(fr >= 0, np.searchsorted(use, fr), -1), sha
    np.savez(O + "pack.npz", **q)
    print("DONE", len(rows), "scenes", len(use), "pictures")
else:
    torch.set_num_threads(8)
    m, _ = TR.load_model(RUN, "cpu")
    d = TR.Scenes(O + "pack.npz", O + "cells/cells.npy", "cpu")
    TR.same_eyes(m, d.rec, RUN)
    out = {}
    put = lambda k, v: out.setdefault(k, []).append(v.float().numpy().astype(np.float32))
    occ = lambda y: torch.sigmoid(m.occ(y).float())
    with torch.inference_mode():
        for i in range(0, d.n, 16):
            r = torch.arange(i, min(i + 16, d.n))
            x = TR.score_inputs(d.batch(r, None, 2))
            with torch.autocast("cpu", torch.bfloat16):
                o = m.score(**x)
                for lv in "OTS":
                    put("no_" + lv, m.score(**x, off=(lv,))["score"].masked_fill(~d.ok[r], -1e9))
                put("occ_now", occ(o["z"][0]))
                put("occ_O", torch.stack([occ(o["fut"][0][:, s]) for s in range(4)], 1))
                put("occ_T", torch.stack([occ(o["fut"][1][:, s]) for s in range(6)], 1))
            put("score", o["score"].masked_fill(~d.ok[r], -1e9))
            put("haz_O", torch.sigmoid(o["haz"][0]))
            put("haz_T", torch.sigmoid(o["haz"][1]))
            put("goal", torch.stack(o["goal"], 1))
            put("cand", x["cand"])
            for k in ("ok", "ep", "prog", "p_ref", "u"):
                put(k, o[k])
    out = {k: np.concatenate(v) for k, v in out.items()}
    s = np.load(W + "infer/Tf0_nts0.npz")
    assert np.array_equal(s["token"][rows], d.token)
    st, now = R1.pick(z["key"][rows], s["res"][rows]), out["score"].argmax(1)
    P, ii = D.pdms(np.load(W + "pack_nts0.npz")["terms"][rows]), np.arange(len(rows))
    far = np.linalg.norm(out["cand"][ii, st] - out["cand"][ii, now], axis=-1).max(1)
    df = np.abs(out["ok"] - s["sub"][rows][..., :4])
    print("ZZEXTRACT scenes", len(rows), "same pick as the stored run", int((st == now).sum()), "| largest distance between the two picks' plans", round(float(far.max()), 3), "m, over 0.5 m:", int((far > .5).sum()),
          "| score of the picks", round(P[ii, st].mean() * 100, 2), round(P[ii, now].mean() * 100, 2), "| beliefs, largest difference", round(float(np.nanmax(df)), 3), "mean", round(float(np.nanmean(df)), 5))
    np.savez_compressed(O + "beliefs.npz", rows=rows, token=d.token, pick=st, pick_cpu=now, cells=m.cell_xy.numpy(), **{k: v.astype(np.float16) if k.startswith("occ") else v for k, v in out.items()})
