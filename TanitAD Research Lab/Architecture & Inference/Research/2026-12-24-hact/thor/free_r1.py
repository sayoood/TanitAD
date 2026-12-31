"""free_r1.py score PART PARTS | read : follow-up of card H-HACT2-16 on R1 (2,089 scenes, 30 recordings, the set with the lead vehicle's data), processor only.
HAct 2 (Bf0) picks from the set F = 149 plans through its own goals + 149 fixed shapes, without any ranking: (1) the four metric families against the adopted form and against the planner, (2) what a price on its own doubt gives.
The price is a rule of the pick: score - SAY_SCALE * price * (1 - chance of no collision * chance to keep the time to collision * chance to stay on the road). It is CHOSEN here and must be read elsewhere (D)."""
import glob, json, os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
P = np.load(W + "pack2_r1s0.npz"); N, v, log = len(P["log"]), P["v0"].astype(float), P["log"].astype(str)
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(k[1:]) for k in F2.files if k[0] == "E")
src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]')
body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
E_ = {int(k[1:]): F2[k] for k in F2.files if k[0] == "E" and k[1:].isdigit()}; grp = np.minimum((v // 2).astype(int), top)
PRICES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)
if sys.argv[1] == "score":
    import hact2_train as TR, hact2_data as D2
    from tanitad.models import hact as H1
    from tanitad.eval import r10rl_families as RF
    p, n = int(sys.argv[2]), int(sys.argv[3]); m, _ = TR.load_model(R + "runs2/Bf0/final.pt", "cpu"); d = TR.Scenes(W + "pack2_r1s0.npz", W + "p_r1/cells.npy", "cpu"); mine, out, t0 = np.arange(p, N, n), {}, time.time()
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
    np.savez(Q + f"freer1_{p}.npz", **{k: np.concatenate(q) for k, q in out.items()}); print("ZZFREER1SCORE done", round(time.time() - t0), "s")
else:
    from concurrent.futures import ProcessPoolExecutor
    from tanitad.refs import refcv10_labeller as RL
    import hact_read as R1, r10rl_read as RR
    from tanitad.models import hact2 as M
    fs = [np.load(f) for f in sorted(glob.glob(Q + "freer1_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N
    S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}; r = np.arange(N); X = dict(np.load(R + "work/pack_r1s0.npz")); assert np.array_equal(X["token"].astype(str), P["token"].astype(str))
    doubt = lambda k: 1 - S[k + "_ok"][..., 0] * S[k + "_ok"][..., 1] * S[k + "_ok"][..., 2]
    st = np.load(W + "infer/Bf0_r1s0.npz")["res"]; ad = S["adopted"].argmax(1); same = float((R1.pick(P["key"], st) == ad).mean())
    plan = {"adopted": P["fan"][r, ad], "planner": P["fan"][r, R1.pick(P["key"], None)]}
    for k, pl in (("F", S["plans"]), ("PL", P["fan"])):
        for c in PRICES: plan[f"{k} {c:g}"] = pl[r, (S[k + "_score"].astype(float) - M.SAY_SCALE * c * doubt(k)).argmax(1)]
    names = list(plan); K = np.stack([plan[k] for k in names], 1); mc = os.environ["HACT_METRIC_CACHE"]
    lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=len(names), max_fail_frac=0.0, min_sets_for_fail_check=1)
    Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{mc}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in range(i, min(N, i + 400))], K[i:i + 400].astype(np.float64))[0] for i in range(0, N, 400)]); lab.close()
    sc = 100 * Y[..., 0] * Y[..., 1] * (5 * Y[..., 4] + 5 * Y[..., 2] + 2 * Y[..., 3]) / 12; np.savez(Q + "freer1_read.npz", names=np.array(names), plans=K, terms=Y)
    u, g = np.unique(log, return_inverse=True); n = np.bincount(g); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
    ci = lambda x: [round(float(q), 2) for q in (x.mean(), *np.quantile(np.bincount(g, x)[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
    out = {"scenes": N, "recordings": len(u), "stored picks repeated": same, "largest price on the ladder": PRICES[-1]}; print("control, stored picks repeated", round(same, 4))
    for q, k in enumerate(names):
        out[k] = {"score": ci(sc[:, q]), "minus adopted": ci(sc[:, q] - sc[:, 0]), "terms": [round(float(x), 4) for x in Y[:, q].mean(0)]}; print(f"  {k:10s}", out[k])
    for k in ("F", "PL"): out[f"price chosen for {k}"] = max(PRICES, key=lambda c: sc[:, names.index(f"{k} {c:g}")].mean())
    best = f"F {out['price chosen for F']:g}"; print("chosen:", best, "and PL", out["price chosen for PL"])

    def dump(p):
        return {"feat_plan": p.reshape(N, -1), "gt_future": X["human"], "gt_future_present": np.isfinite(X["human"]).all((1, 2)), "drive_cmd": X["cmd"], "ego_speed0": X["v0"], "lead_grid": X["lead_grid"], "lead_len": X["lead_len"], "lead_n": X["lead_n"], "lead_truncated": X["lead_truncated"], "log_name": X["log"], "token": X["token"]}

    def one(c): return f"{c[1]} against {c[0]}", RR.families(dump(plan[c[0]]), dump(plan[c[1]]), log, RR.N_BOOT, os.environ["TREE_LAUNCH"] + "/taniteval")

    def walk(q, p=""):
        if isinstance(q, dict):
            if "delta" in q and "lo" in q: yield p, q
            else:
                for k, x in q.items(): yield from walk(x, p + "/" + str(k))
    globals().update(plan=plan, dump=dump, one=one)
    with ProcessPoolExecutor(3, mp_context=__import__("multiprocessing").get_context("fork")) as ex: fam = dict(ex.map(one, [("adopted", "F 0"), ("adopted", best), ("planner", "F 0")]))
    out["families"] = fam; json.dump(out, open(Q + "freer1_read.json", "w"), indent=1, default=float)
    for k, F in fam.items():
        rows = dict(walk(F)); print("==", k, "|", len(rows), "rows; status", {q: x.get("status") for q, x in F.items() if isinstance(x, dict)})
        for q, x in rows.items():
            t = "WORSE " if x.get("separated_worse") else "better" if x.get("separated_better") else "      "
            if x["delta"] is not None and (t.strip() or q.count("/metrics/")): print(f"  {t} {q} {x['delta']:+.4g} [{x['lo']:+.3g}, {x['hi']:+.3g}] n {x.get('n_units')}")
            elif x["delta"] is None: print("   none ", q, str(x.get("reason"))[:120])
    f0 = out["F 0"]["minus adopted"]; print(f"ZZFREER1READ controls {'fine' if same >= 0.99 else 'FAILED'} | F without a price {f0} | chosen {best}: {out[best]['minus adopted']}")
