"""y3_r1.py PART PARTS | y3_r1.py join : the picks of the full run after 3 passes (runs2/young_Mf0_7779.pt) on R1, which the card of H-HACT2-14 asks for and which was made for D only. On the processor, since the graphics card trains. Part 0 first repeats 128 scenes of D and compares with the picks made on the graphics card."""
import os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_96356c468156/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
import hact_read as R1, hact2_train as TR
Y = R + "runs2/young_Mf0_7779.pt"; K = ("score", "ok", "ep", "prog", "p_ref")


def go(pack, cells, rows):
    d = TR.Scenes(pack, cells, "cpu", older=m.cfg.older, truth=m.cfg.truth); assert d.rec["tap"] == k["cells"]["tap"]; TR.same_eyes(m, d.rec, Y); o = {q: [] for q in K}; t0 = time.time()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        for j in range(0, len(rows), 16):
            r = torch.as_tensor(rows[j:j + 16]); x = m.score(**TR.score_inputs(d.batch(r, None, 2)))
            for q in K: o[q].append((x[q].double().masked_fill(~d.ok[r], float("-inf")) if q == "score" else x[q].float()).numpy())
            if j % 160 == 0: print(j, "of", len(rows), round(time.time() - t0), "s", flush=True)
    return {q: np.concatenate(v) for q, v in o.items()}


def res(o, key):
    z = R1.std64(key); r = np.zeros((*z.shape, 3), np.float64); ok = np.isfinite(o["score"]); r[..., 0][ok] = (o["score"] - np.where(np.isfinite(z), z, 0))[ok]; return r


if sys.argv[1] != "join":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2))); p, n = int(sys.argv[1]), int(sys.argv[2]); m, k = TR.load_model(Y, "cpu"); assert not m.cfg.truth
    if p == 0:
        P = np.load(W + "pack2_d.npz"); s = np.sort(np.random.default_rng(3).permutation(len(P["log"]))[:128]); a, b = res(go(W + "pack2_d.npz", W + "p1/cells.npy", s), P["key"][s]), np.load(W + "infer/y3_d.npz")["res"][s]; print("ZZY3 control: same pick as on the graphics card", float((R1.pick(P["key"][s], a) == R1.pick(P["key"][s], b)).mean()), "largest change of a score", float(np.abs(a - b).max()), flush=True)
    N = len(np.load(W + "pack2_r1s0.npz")["log"]); rows = np.arange(p, N, n); np.savez(Q + f"y3_r1_{p}.npz", rows=rows, **go(W + "pack2_r1s0.npz", W + "p_r1/cells.npy", rows)); print("ZZY3 part done", flush=True)
else:
    f = [np.load(Q + f"y3_r1_{p}.npz") for p in range(int(sys.argv[2]))]; i = np.concatenate([x["rows"] for x in f]).argsort(); o = {q: np.concatenate([x[q] for x in f])[i] for q in K}; P = np.load(W + "pack2_r1s0.npz"); assert len(i) == len(P["log"])
    np.savez(W + "infer/y3_r1s0.npz", token=P["token"], res=res(o, P["key"]), sub=np.concatenate([o["ok"], o["ep"][..., None]], -1), prog=o["prog"], p_ref=o["p_ref"], views=np.array("o")); print("ZZY3 written", len(i))
