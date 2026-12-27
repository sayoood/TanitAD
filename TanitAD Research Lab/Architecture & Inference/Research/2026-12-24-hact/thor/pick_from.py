"""The eight points of a stored plan are at 0.5, 1, 1.5, 2, 3, 4, 5 and 6 s. A first version (2026-12-27 17:50Z) put them half a second apart; its numbers do not hold. Control: the driven path itself must score like a person (above 90).
pickfrom.py plans | score PART PARTS | read : can HAct 2 (Tf0, as it is) drive without the planner? It picks from plans built from its own goals, without anybody's ranking.
Scenes: every 35th of D (look_g.npz). Sets: PL = the planner's 149; H2 = 149 through the goals with 10 paces from -2.5 to +2 m/s2; E = 149 fixed shapes; H2+E. "+ rank" = with the planner's ranking as input, as adopted. Official scores (NAVSIM v1.1 PDMS terms), CPU."""
import sys, os, json, glob, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts"]; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); what = sys.argv[1]
LK = np.load(Q + "look_g.npz"); P = np.load(W + "pack2_d.npz"); at = {str(t): i for i, t in enumerate(P["token"])}; idx = np.array([at[str(t)] for t in LK["token"]]); N, log, v = len(idx), P["log"], P["v0"][idx].astype(float); TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5)
if what == "plans":
    src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]'); body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns)
    H2 = np.stack([ns["fan"](g, a) for g, a in zip(LK["one_goals"].astype(float), v)]); F2 = np.load(Q + "fixed2.npz"); b = np.minimum((v // 2).astype(int), max(int(k[1:]) for k in F2.files if k[0] == "E")); E = np.stack([F2[f"E{q}"] for q in b])
    from tanitad.refs import refcv10_labeller as RL
    need = [os.environ[k] for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]; lab = RL.OnlineLabeller(backend="pdm", workers=6, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
    meta = [{"log_name": str(log[i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{log[i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in idx]
    y, mk, _ = lab.label(meta, H2.astype(np.float64)); lab.close(); assert (mk > 0).all(); old = np.load(Q + "goalplans.npz"); assert (old["idx"] == idx).all()
    import hact2_data as D2
    sys.path.insert(0, os.environ["SC"]); from tanitad.eval import r10rl_families as RF
    off = lambda F: np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, P["cmd"][idx])]); same = (off(P["fan"][idx]) == P["off_cmd"][idx]).mean(); print("turn rule against the stored one", same); assert same == 1
    np.savez(Q + "pickplans.npz", idx=idx, H2=H2, E=E, Y_H2=y, Y_E=old["Y_E"], Y_PL=P["terms"][idx], off_H2=off(H2), off_E=off(E)); s = 100 * y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12; print("ZZPICKPLANS best of H2", s.max(1).mean().round(2), "mean plan", s.mean().round(1))
elif what == "score":
    import hact2_train as TR, hact2_read as RD, hact2_data as D2
    from tanitad.models import hact as H1
    p, n = int(sys.argv[2]), int(sys.argv[3]); Z = np.load(Q + "pickplans.npz"); m, k = TR.load_model(R + "runs2/Tf0/final.pt", "cpu"); ENC = "/home/nvidia/tanit-astra-research/models/dinov3_l"; d = TR.Scenes(W + "pack2_d.npz", W + "p1/cells.npy", "cpu", pictures=ENC, stored=False, cams=False)
    vit, fr = TR.encoder(ENC, k["fit"]["tap"], "cpu"), D2.frames(d.items); mine = np.arange(p, N, n); B = [mine[i:i + 4] for i in range(0, len(mine), 4)]; out = {}
    with torch.inference_mode():
        for i, im, wh in RD.decoded(lambda j: fr[j][1], d.where, [idx[q] for q in B]):
            r = torch.as_tensor(idx[B[i]]); b = TR.see(m, vit, d.batch(r, None, 2), im, wh, TR.FULL); x = TR.score_inputs(b); c = lambda F: torch.from_numpy(np.asarray(F)[B[i]]); h, e, oh, oe = H1.resample_knots(c(Z["H2"]).float()).to(x["cand"]), H1.resample_knots(c(Z["E"]).float()).to(x["cand"]), c(Z["off_H2"]).to(x["off_cmd"]), c(Z["off_E"]).to(x["off_cmd"]); z = lambda k: torch.zeros(len(r), k).to(x["base"])
            for name, y in (("PL + rank", {}), ("PL", dict(base=z(149))), ("H2", dict(cand=h, off_cmd=oh, base=z(149))), ("E", dict(cand=e, off_cmd=oe, base=z(149))), ("H2+E", dict(cand=torch.cat([h, e], 1), off_cmd=torch.cat([oh, oe], 1), base=z(298)))):
                s = m.score(**{**x, **y})["score"].float(); s = s.masked_fill(~d.ok[r], float("-inf")) if name[:2] == "PL" else s; out.setdefault(name, []).append(s.numpy())
            assert torch.equal(H1.resample_knots(torch.from_numpy(P["fan"][idx[B[i]]].astype(np.float32))).to(x["cand"]), x["cand"]); out.setdefault("rows", []).append(B[i]); print(i, "of", len(B), flush=True)
    np.savez(Q + f"pickscore_{p}.npz", **{k: np.concatenate(q) for k, q in out.items()}); print("ZZPICKSCORE done")
else:
    Z = np.load(Q + "pickplans.npz"); fs = [np.load(f) for f in sorted(glob.glob(Q + "pickscore_*.npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N; sc = lambda y: 100 * y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12
    Y = {"PL + rank": Z["Y_PL"], "PL": Z["Y_PL"], "H2": Z["Y_H2"], "E": Z["Y_E"], "H2+E": np.concatenate([Z["Y_H2"], Z["Y_E"]], 1)}; u, inv = np.unique(log[idx], return_inverse=True); n = np.bincount(inv); G = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
    ci = lambda x: [round(float(a), 2) for a in (x.mean(), *np.percentile(np.stack([np.bincount(inv, x)])[0][G].sum(1) / n[G].sum(1), [2.5, 97.5]))]; got, res = {}, {}
    own = np.load(W + "infer/Tf0_d.npz"); 
    for k, y in Y.items():
        s = np.concatenate([f[k] for f in fs])[o]; j = s.argmax(1); t = np.asarray(y, float)[np.arange(N), j]; got[k] = sc(t); res[k] = {"picked": ci(got[k]), "minus adopted": ci(got[k] - got["PL + rank"]), "best there": round(float(sc(np.asarray(y, float)).max(1).mean()), 2), "terms (crash, road, gap, comfort, progress)": [round(float(a), 3) for a in t.mean(0)]}; print("  ", k, res[k])
    res["planner alone"] = ci(sc(Z["Y_PL"].astype(float))[np.arange(N), P["pick"][idx]]); print("   planner alone", res["planner alone"]); json.dump(dict(res, n=N, recordings=len(u)), open(Q + "pickfrom.json", "w"), indent=1); print("ZZPICKREAD done")
