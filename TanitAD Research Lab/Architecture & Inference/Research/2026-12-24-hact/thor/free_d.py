"""free_d.py score PART PARTS | read : card H-HACT2-18 (PREREG_HACT2S.md). HAct 2 (Bf0) on D from plans made without a planner, with the price on its own doubt that R1 chose. CPU."""
import glob, json, os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
P = np.load(W + "pack2_d.npz"); N, v, log = len(P["log"]), P["v0"].astype(float), P["log"].astype(str)
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(k[1:]) for k in F2.files if k[0] == "E")
src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]')
body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
E_ = {int(k[1:]): F2[k] for k in F2.files if k[0] == "E" and k[1:].isdigit()}; grp = np.minimum((v // 2).astype(int), top)
PRICES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
if sys.argv[1] == "score":
    import hact2_train as TR, hact2_data as D2
    from tanitad.models import hact as H1
    from tanitad.eval import r10rl_families as RF
    p, n = int(sys.argv[2]), int(sys.argv[3]); m, _ = TR.load_model(R + "runs2/Bf0/final.pt", "cpu"); d = TR.Scenes(W + "pack2_d.npz", W + "p1/cells.npy", "cpu"); mine, out, t0 = np.arange(p, N, n), {}, time.time()
    put = lambda k, y: out.setdefault(k, []).append(np.asarray(y))
    with torch.inference_mode():
        for j in range(0, len(mine), 16):
            i = mine[j:j + 16]; r = torch.as_tensor(i); x = TR.score_inputs(d.batch(r, None, 2)); o = m.score(**x); g = torch.stack(o["goal"], 1).numpy()
            put("rows", i); put("goals", g); put("adopted", o["score"].float().masked_fill(~d.ok[r], float("-inf")).numpy())
            F = np.concatenate([np.stack([fan(q.astype(float), s) for q, s in zip(g, v[i])]), np.stack([E_[q] for q in grp[i]])], 1).astype(np.float32)
            off = np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, P["cmd"][i])])
            for name, y in (("F", {**x, "base": torch.zeros(len(i), F.shape[1]).to(x["base"]), "cand": H1.resample_knots(torch.from_numpy(F)).to(x["cand"]), "off_cmd": torch.from_numpy(off).to(x["off_cmd"])}), ("PL", {**x, "base": torch.zeros_like(x["base"])})):
                o = m.score(**y); s = o["score"].float()
                put(name + "_score", (s.masked_fill(~d.ok[r], float("-inf")) if name == "PL" else s).numpy()); put(name + "_ok", o["ok"].float().numpy()); put(name + "_ep", o["ep"].float().numpy())
            put("plans", F)
            if j % 160 == 0: print(j, "of", len(mine), round(time.time() - t0), "s", flush=True)
    np.savez(Q + f"freed_{p}.npz", **{k: np.concatenate(q) for k, q in out.items()}); print("ZZFREER1SCORE done", round(time.time() - t0), "s")
else:
    from tanitad.refs import refcv10_labeller as RL
    from tanitad.models import hact2 as M
    fs = [np.load(f) for f in sorted(glob.glob(Q + "freed_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N
    S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}; r = np.arange(N); R1 = json.load(open(Q + "freer1_read.json")); old = np.load(Q + "free_read.npz"); on = [str(x) for x in old["names"]]
    doubt = lambda k: 1 - S[k + "_ok"][..., 0] * S[k + "_ok"][..., 1] * S[k + "_ok"][..., 2]; plan = {"adopted": P["fan"][r, S["adopted"].argmax(1)]}
    for k, pl in (("F", S["plans"]), ("PL", P["fan"])):
        for c in sorted({0.0, R1[f"price chosen for {k}"]}): plan[f"{k} {c:g}"] = pl[r, (S[k + "_score"].astype(float) - M.SAY_SCALE * c * doubt(k)).argmax(1)]
    same = [float(np.isclose(plan[a], old["plans"][:, on.index(b)], atol=1e-3).all((1, 2)).mean()) for a, b in (("adopted", "adopted"), ("F 0", "F"), ("PL 0", "PL, no ranking"))]; print("control, the picks of card H-HACT2-16 repeated", [round(x, 4) for x in same])
    names = list(plan); K = np.stack([plan[k] for k in names], 1); mc = os.environ["HACT_METRIC_CACHE"]
    lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=len(names), max_fail_frac=0.0, min_sets_for_fail_check=1)
    Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{mc}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in range(i, min(N, i + 400))], K[i:i + 400].astype(np.float64))[0] for i in range(0, N, 400)]); lab.close()
    sc = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; np.savez(Q + "freed_read.npz", names=np.array(names), plans=K, terms=Y)
    seen = np.zeros(N, bool)
    for f in ("pickplans.npz", "fixed.npz"): seen[np.load(Q + f)["idx"]] = True

    def ci(x, m):
        u, g = np.unique(log[m], return_inverse=True); n = np.bincount(g); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        return [round(float(q), 2) for q in (x[m].mean(), *np.quantile(np.bincount(g, x[m])[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
    out, T5 = {"scenes": int((~seen).sum()), "picks repeated": same}, {"no collision": 0, "on the road": 1, "time to collision": 2, "comfort": 3, "progress": 4}
    for q, k in enumerate(names):
        e = {"score itself": ci(sc[:, q], ~seen), "score": ci(sc[:, q] - sc[:, 0], ~seen), **{t: ci(100 * (Y[:, q, j] - Y[:, 0, j]), ~seen) for t, j in T5.items()}}
        for t, m in (("under 2 m/s", v < 2), ("2 to 6", (v >= 2) & (v < 6)), ("6 to 10", (v >= 6) & (v < 10)), ("over 10", v >= 10), ("left", P["cmd"] == 0), ("straight", P["cmd"] == 1), ("right", P["cmd"] == 2)): e["score, " + t] = ci(sc[:, q] - sc[:, 0], ~seen & m)
        out[k] = e; print("==", k, "minus adopted"); [print(f"   {t:20s} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]{' SEPARATED' if t != 'score itself' and (x[1] > 0 or x[2] < 0) else ''}") for t, x in e.items()]
    c = R1["price chosen for F"]; b = out[f"F {c:g}"]; care = b["no collision"][2] >= 0 and b["time to collision"][2] >= 0 and b["score"][1] >= -0.5; json.dump(out, open(Q + "freed_read.json", "w"), indent=1)
    print(f"ZZFREEDREAD controls {'fine' if min(same) >= 0.99 else 'FAILED'} | price {c:g} | CARE IS BACK: {'YES' if care and c > 0 else 'NO'} | BETTER THAN WITH THE PLANNER: {'YES' if b['score'][1] > 0 and c > 0 else 'NO'}")
