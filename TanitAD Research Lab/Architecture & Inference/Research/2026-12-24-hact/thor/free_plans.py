"""free.py score PART PARTS | read : card H-HACT2-16 (PREREG_HACT2Q.md). Bf0 on all scenes of D picks from plans made without a planner. CPU. The plan maker is ``fan`` of goalplans.py, the shapes are fixed2.npz's."""
import sys, os, json, glob, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
P = np.load(W + "pack2_d.npz"); N, v, log = len(P["log"]), P["v0"].astype(float), P["log"]; TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(k[1:]) for k in F2.files if k[0] == "E"); grp = np.minimum((v // 2).astype(int), top)
src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]'); body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
G_ = {k: F2[k] for k in F2.files if k[0] in "EG" and k[1:].isdigit()}
if sys.argv[1] == "score":
    import hact2_train as TR, hact2_data as D2
    from tanitad.models import hact as H1
    from tanitad.eval import r10rl_families as RF
    p, n = int(sys.argv[2]), int(sys.argv[3]); m, k = TR.load_model(R + "runs2/Bf0/final.pt", "cpu"); d = TR.Scenes(W + "pack2_d.npz", W + "p1/cells.npy", "cpu"); mine = np.arange(p, N, n); out, t0 = {}, time.time(); offs = {}
    off = lambda F, i: np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, P["cmd"][i])])
    with torch.inference_mode():
        for j in range(0, len(mine), 16):
            i = mine[j:j + 16]; r = torch.as_tensor(i); x = TR.score_inputs(d.batch(r, None, 2)); o = m.score(**x); g = torch.stack(o["goal"], 1).numpy(); h = np.stack([fan(q.astype(float), a) for q, a in zip(g, v[i])]); put = lambda n, y: out.setdefault(n, []).append(np.asarray(y))
            put("rows", i); put("goals", g); put("PL + rank", o["score"].float().masked_fill(~d.ok[r], float("-inf")).numpy())
            for name, F in (("PL", None), ("H2", h), ("E", np.stack([G_[f"E{q}"] for q in grp[i]])), ("G", np.stack([G_[f"G{q}"] for q in grp[i]]))):
                y = {**x, "base": torch.zeros(len(i), 149 if F is None else F.shape[1]).to(x["base"])}
                if F is not None: y.update(cand=H1.resample_knots(torch.from_numpy(F.astype(np.float32))).to(x["cand"]), off_cmd=torch.from_numpy(off(F, i)).to(x["off_cmd"]))
                s = m.score(**y)["score"].float(); put(name, (s.masked_fill(~d.ok[r], float("-inf")) if F is None else s).numpy())
            if j % 320 == 0: print(j, "of", len(mine), round(time.time() - t0), "s", flush=True)
    np.savez(Q + f"free_{p}.npz", **{k: np.concatenate(q) for k, q in out.items()}); print("ZZFREESCORE done", round(time.time() - t0), "s")
else:
    from tanitad.refs import refcv10_labeller as RL
    fs = [np.load(f) for f in sorted(glob.glob(Q + "free_[0-9]*.npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N; S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}; g = S["goals"].astype(float)
    r = np.arange(N); H = np.stack([fan(q, a) for q, a in zip(g, v)]).astype(np.float32); plan = {"PL": P["fan"], "H2": H, "E": np.stack([G_[f"E{q}"] for q in grp]), "G": np.stack([G_[f"G{q}"] for q in grp])}
    def pick(names): s = np.concatenate([S[k] for k in names], 1); return np.concatenate([plan[k.split(" ")[0]] for k in names], 1)[r, s.argmax(1)]
    hum = P["log_xy"][:, [0, 1, 2, 3, 5, 7, 9, 11]].astype(np.float32); hum = np.where(P["log_ok"][:, :12].all(1)[:, None, None], hum, P["fan"][r, P["pick"]]); sets = {"adopted": ["PL + rank"], "F": ["H2", "E"], "H2": ["H2"], "E": ["E"], "PL, no ranking": ["PL"], "F and PL": ["H2", "E", "PL"], "G": ["G"], "H2 and G": ["H2", "G"]}; X = {k: pick(q) for k, q in sets.items()}; X["planner alone"], X["driven path"] = P["fan"][r, P["pick"]], hum
    st = np.load(W + "infer/Bf0_d.npz")["res"][..., 0]; import hact_read as R1; key = P["key"]; z = np.where(np.isfinite(key), R1.std64(key), -np.inf); same = float(((np.where(np.isfinite(z), z + st, -np.inf)).argmax(1) == S["PL + rank"].argmax(1)).mean()); print("control, stored picks repeated:", round(same, 4))
    need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]; names = list(X); K = np.stack([X[k] for k in names], 1); lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=need[1], python=need[0], n_cand=len(names), max_fail_frac=0.0, min_sets_for_fail_check=1); Y = []
    for i in range(0, N, 400): Y.append(lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{need[2]}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in range(i, min(N, i + 400))], K[i:i + 400].astype(np.float64))[0])
    lab.close(); Y = np.concatenate(Y); sc = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; np.savez(Q + "free_read.npz", names=np.array(names), plans=K, terms=Y)
    seen = np.zeros(N, bool); seen[np.load(Q + "pickplans.npz")["idx"]] = True; seen[np.load(Q + "fixed.npz")["idx"]] = True; w = ~seen; u, inv = np.unique(log[w], return_inverse=True); n = np.bincount(inv); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); ci = lambda x: [round(float(a), 2) for a in (x.mean(), *np.percentile(np.bincount(inv, x)[B].sum(1) / n[B].sum(1), [2.5, 97.5]))]
    ad = names.index("adopted"); out = {"scenes": int(w.sum()), "recordings": len(u), "stored picks repeated": same}
    for q, k in enumerate(names): out[k] = {"score": ci(sc[w, q]), "minus adopted": ci(sc[w, q] - sc[w, ad]), "terms": [round(float(a), 4) for a in Y[w, q].mean(0)]}; print(f"  {k:16s}", out[k])
    for nm, m_ in (("left", P["cmd"] == 0), ("straight", P["cmd"] == 1), ("right", P["cmd"] == 2), ("under 2 m/s", v < 2), ("2 to 6", (v >= 2) & (v < 6)), ("6 to 10", (v >= 6) & (v < 10)), ("over 10", v >= 10)): e = w & m_; out["by " + nm] = [int(e.sum()), round(float(sc[e, ad].mean()), 2), round(float(sc[e, names.index("F")].mean()), 2)]; print("   by", nm, "n, adopted, F:", out["by " + nm])
    lo = out["F"]["minus adopted"][1]; dr = out["driven path"]["score"][0]; fine = same >= 0.99 and 90 <= dr <= 97; json.dump(out, open(Q + "free_read.json", "w"), indent=1)
    print(f"ZZFREEREAD {'controls fine' if fine else 'CONTROL FAILED'} | PLANNER NOT NEEDED: {'YES' if lo >= -0.5 else 'NO'} | BETTER WITHOUT IT: {'YES' if lo > 0 else 'NO'}")
