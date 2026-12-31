"""chk_older.py : do the new packs say the same as the old ones, are R1's pictures the same after re-indexing, and do the older rows and places hold the gate's own clock check?"""
import json, sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_dev7/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; W = H + "/work2/"
import hact2_gate as G, hact_data as D
for s in ("tr4k", "train", "d", "x", "r1s0"):
    a, b = np.load(W + f"pack2_{s}.npz"), np.load(W + f"pack2_{s}_o.npz"); bad = [k for k in a.files if k not in ("frames", "frames_sha") and not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")]
    print(s, "columns that differ:", bad, "| new:", sorted(set(b.files) - set(a.files)), "| both older pictures in %d of %d" % ((b["older"] >= 0).all(1).sum(), len(b["older"])), "| frames same" if np.array_equal(a["frames"], b["frames"]) else "| frames re-indexed")
    if s != "r1s0":
        keys = [k for k, _ in json.load(open(W + ("px" if s == "x" else "p1") + "/frames.json"))["items"]]; ix = D.token_index(); P = dict(b); print("   clock:", G.check_older(P, keys, ix) or "right", "| exchanged:", G.check_older({**P, "older": P["older"][:, ::-1]}, keys, ix)[:1], G.check_older({**P, "older_pose": P["older_pose"][:, ::-1]}, keys, ix)[:1])
    else:
        x, y = np.load(W + "p_r1/cells.npy", mmap_mode="r"), np.load(W + "p_r1b/cells.npy", mmap_mode="r"); i = np.random.default_rng(0).choice(len(a["token"]), 60, replace=False); d = max(float(np.abs(x[a["frames"][j, h]].astype(np.float32) - y[b["frames"][j, h]].astype(np.float32)).max()) for j in i for h in (0, 1))
        k = json.load(open(W + "p_r1b/keys.json"))["keys"]; t = b["token"]; print("   largest change of a patch number after re-indexing %.4f" % d, "| keys right", all(k[b["older"][j, h]] == ["r1:" + str(t[j]), -2 - h] and k[b["frames"][j, 1]] == ["r1:" + str(t[j]), 0] for j in range(len(t)) for h in (0, 1)))
        e = [np.corrcoef(y[b["older"][j, h]].astype(np.float32).ravel(), y[b["frames"][j, 1]].astype(np.float32).ravel())[0, 1] for j in i[:30] for h in (0, 1)]; print("   likeness of the older pictures to the present one: 1.0 s %.2f, 1.5 s %.2f" % (np.mean(e[0::2]), np.mean(e[1::2])))
