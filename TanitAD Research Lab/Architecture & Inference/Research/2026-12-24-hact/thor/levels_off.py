"""levels_off.py ARM CELLS score PART PARTS | levels_off.py ARM CELLS read : what each level of an arm is worth on D, processor only: the level is silent when the plans are judged, nothing else changes. The adopted form (planner's plans with its ranking); true scores from the pack."""
import glob, json, os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; ARM, CELLS, DO = sys.argv[1:4]
import hact_read as R1, hact2_train as TR
P = np.load(W + "pack2_d.npz"); N = len(P["log"]); OFF = {"all three": (), "without operative": ("O",), "without tactical": ("T",), "without strategic": ("S",)}
if DO == "score":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3))); p, n = int(sys.argv[4]), int(sys.argv[5]); m, _ = TR.load_model(R + f"runs2/{ARM}/final.pt", "cpu"); d = TR.Scenes(W + "pack2_d.npz", W + CELLS + "/cells.npy", "cpu"); TR.same_eyes(m, d.rec, R + f"runs2/{ARM}/final.pt"); mine, out, t0 = np.arange(p, N, n), {k: [] for k in OFF}, time.time()
    with torch.inference_mode():
        for j in range(0, len(mine), 16):
            r = torch.as_tensor(mine[j:j + 16]); x = TR.score_inputs(d.batch(r, None, 2))
            for k, off in OFF.items(): out[k].append(m.score(**x, off=off)["score"].float().masked_fill(~d.ok[r], float("-inf")).argmax(1).numpy())
            if j % 320 == 0: print(j, "of", len(mine), round(time.time() - t0), "s", flush=True)
    np.savez(Q + f"levoff_{ARM}_{p}.npz", rows=mine, **{k: np.concatenate(v) for k, v in out.items()}); print("ZZLEVOFF part done")
else:
    fs = [np.load(f) for f in sorted(glob.glob(Q + f"levoff_{ARM}_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N; S = {k: np.concatenate([f[k] for f in fs])[o] for k in OFF}; r = np.arange(N); t = P["terms"].astype(float); sc = 100 * R1.TR_pdms(t); log = P["log"].astype(str)
    same = float((R1.pick(P["key"], np.load(W + f"infer/{ARM}_d.npz")["res"]) == S["all three"]).mean()); _, g = np.unique(log, return_inverse=True); n = np.bincount(g); B = np.random.default_rng(0).integers(0, len(n), (2000, len(n))); ci = lambda x: [round(float(q), 2) for q in (x.mean(), *np.quantile(np.bincount(g, x)[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
    out = {"stored picks repeated": same, "score": ci(sc[r, S["all three"]])}; print(ARM, "stored picks repeated", round(same, 4), "score", out["score"])
    for k in list(OFF)[1:]: out[k] = {"score": ci(sc[r, S[k]] - sc[r, S["all three"]]), **{q: ci(100 * (t[r, S[k], j] - t[r, S["all three"], j])) for j, q in enumerate(("no collision", "on the road", "time to collision", "comfort", "progress"))}}; print(" ", k, out[k])
    json.dump(out, open(Q + f"levoff_{ARM}.json", "w"), indent=1); print("ZZLEVOFF_READ")
