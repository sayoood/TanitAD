"""pick_d.py d | r1 : card H-HACT2-19 (PREREG_HACT2T.md), from stored scores, processor only. d = the test on D, r1 = the four families on the set of the choice.
pick = highest score - SAY_SCALE * (c * doubt + e * mean distance to HAct 2's own goals at 2, 4, 6 s). F = plans without a planner, U = F and the planner's plans."""
import glob, json, os, sys
import numpy as np
R = "/home/nvidia/hact/"; W, Q = R + "work2/", R + "p/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
from tanitad.models import hact2 as M
D = sys.argv[1] == "d"; P = np.load(W + ("pack2_d.npz" if D else "pack2_r1s0.npz")); N, v, log, r = len(P["log"]), P["v0"].astype(float), P["log"].astype(str), np.arange(len(P["log"]))
fs = [np.load(f) for f in sorted(glob.glob(Q + ("freed_[0-9].npz" if D else "freer1_[0-9].npz")))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); assert len(o) == N; S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}
G = S["goals"][..., :2].astype(float); doubt = lambda k: 1 - S[k + "_ok"][..., 0] * S[k + "_ok"][..., 1] * S[k + "_ok"][..., 2]
plans = np.concatenate([S["plans"], P["fan"]], 1).astype(float); sco = np.concatenate([S["F_score"], S["PL_score"]], 1).astype(float); dou = np.concatenate([doubt("F"), doubt("PL")], 1).astype(float); nF = S["plans"].shape[1]
far = np.linalg.norm(plans[:, :, [3, 5, 7]] - G[:, None], axis=-1).mean(-1)
FORMS = {"H-HACT2-18": ("F", 1.2, 0.0), "N": ("F", 1.2, 0.012), "M": ("U", 1.2, 0.012), "B": ("U", 1.2, 0.006)}
at = {"adopted": nF + S["adopted"].argmax(1)}
for k, (s, c, e) in FORMS.items(): n = nF if s == "F" else plans.shape[1]; at[k] = (sco[:, :n] - M.SAY_SCALE * (c * dou[:, :n] + e * far[:, :n])).argmax(1)
names = list(at); K = np.stack([plans[r, at[k]] for k in names], 1)
if D:
    from tanitad.refs import refcv10_labeller as RL
    old = np.load(Q + "freed_read.npz"); on = [str(x) for x in old["names"]]; same = {a: float(np.isclose(K[:, names.index(a)], old["plans"][:, on.index(b)], atol=1e-3).all((1, 2)).mean()) for a, b in (("adopted", "adopted"), ("H-HACT2-18", "F 1.2"))}
    mc = os.environ["HACT_METRIC_CACHE"]; lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=len(names), max_fail_frac=0.0, min_sets_for_fail_check=1)
    Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{mc}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in range(i, min(N, i + 400))], K[i:i + 400].astype(np.float64))[0] for i in range(0, N, 400)]); lab.close()
    f = lambda y: 100 * y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12; sc = f(Y); gap = {a: float(np.abs(sc[:, names.index(a)] - f(old["terms"])[:, on.index(b)]).max()) for a, b in (("adopted", "adopted"), ("H-HACT2-18", "F 1.2"))}
    print("controls: picks repeated", same, "largest change of a score", gap); np.savez(Q + "pick_d.npz", names=np.array(names), plans=K, terms=Y)
    seen = np.zeros(N, bool)
    for q in ("pickplans.npz", "fixed.npz"): seen[np.load(Q + q)["idx"]] = True

    def ci(x, m, d=2):
        u, g = np.unique(log[m], return_inverse=True); n = np.bincount(g); B = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        return [round(float(q), d) for q in (x[m].mean(), *np.quantile(np.bincount(g, x[m])[B].sum(1) / n[B].sum(1), (0.025, 0.975)))]
    out = {"scenes": int((~seen).sum()), "picks repeated": same, "largest change of a score": gap}; T5 = {"no collision": 0, "on the road": 1, "time to collision": 2, "comfort": 3, "progress": 4}
    hum = {t: (np.linalg.norm(K[:, :, k] - P["log_xy"][:, None, j].astype(float), axis=-1), ~seen & P["log_ok"][:, :j + 1].all(1)) for t, k, j in ((2, 3, 3), (4, 5, 7), (6, 7, 11))}      # plans stand at 0.5 1 1.5 2 3 4 5 6 s, the recorded path every 0.5 s
    out["own goals off the human, m"] = {t: ci(np.linalg.norm(G[:, l] - P["log_xy"][:, j].astype(float), axis=-1), hum[t][1], 3) for l, (t, j) in enumerate(((2, 3), (4, 7), (6, 11)))}; print("own goals off the human", out["own goals off the human, m"])
    for q, k in enumerate(names):
        e = {"score itself": ci(sc[:, q], ~seen), "score": ci(sc[:, q] - sc[:, 0], ~seen), **{t: ci(100 * (Y[:, q, j] - Y[:, 0, j]), ~seen) for t, j in T5.items()}, "0-point scenes, %": ci(100.0 * ((sc[:, q] == 0).astype(float) - (sc[:, 0] == 0)), ~seen)}
        for t, m in (("under 2 m/s", v < 2), ("2 to 6", (v >= 2) & (v < 6)), ("6 to 10", (v >= 6) & (v < 10)), ("over 10", v >= 10), ("left", P["cmd"] == 0), ("straight", P["cmd"] == 1), ("right", P["cmd"] == 2)): e["score, " + t] = ci(sc[:, q] - sc[:, 0], ~seen & m)
        for t, (h, m) in hum.items(): e[f"off the human at {t} s itself, m"] = ci(h[:, q], m, 3); e[f"off the human at {t} s, m"] = ci(h[:, q] - h[:, 0], m, 3)
        out[k] = e; print("==", k, FORMS.get(k, ""), "minus adopted"); [print(f"   {t:30s} {x[0]:+.3g} [{x[1]:+.3g}, {x[2]:+.3g}]{' SEPARATED' if 'itself' not in t and (x[1] > 0 or x[2] < 0) else ''}") for t, x in e.items()]
    json.dump(out, open(Q + "pick_d.json", "w"), indent=1); near = lambda e: e["off the human at 4 s, m"][1] <= 0; n, m = out["N"], out["M"]
    N_ = n["score"][1] >= -0.5 and n["no collision"][2] >= 0 and n["time to collision"][2] >= 0 and near(n); M_ = m["score"][1] > 0 and all(m[t][2] >= 0 for t in ("no collision", "on the road", "time to collision")) and near(m)
    print(f"ZZPICKDREAD controls {'fine' if min(same.values()) >= 0.999 and max(gap.values()) < 0.01 else 'FAILED'} | N HOLDS: {'YES' if N_ else 'NO'} | M IS BETTER: {'YES' if M_ else 'NO'}")
else:
    from concurrent.futures import ProcessPoolExecutor
    import r10rl_read as RR
    X = dict(np.load(R + "work/pack_r1s0.npz")); assert np.array_equal(X["token"].astype(str), P["token"].astype(str))
    dump = lambda k: {"feat_plan": K[:, names.index(k)].reshape(N, -1).astype(np.float32), "gt_future": X["human"], "gt_future_present": np.isfinite(X["human"]).all((1, 2)), "drive_cmd": X["cmd"], "ego_speed0": X["v0"], "lead_grid": X["lead_grid"], "lead_len": X["lead_len"], "lead_n": X["lead_n"], "lead_truncated": X["lead_truncated"], "log_name": X["log"], "token": X["token"]}
    def one(k): return k + " against adopted", RR.families(dump("adopted"), dump(k), log, RR.N_BOOT, os.environ["TREE_LAUNCH"] + "/taniteval")

    def walk(q, p=""):
        if isinstance(q, dict):
            if "delta" in q and "lo" in q: yield p, q
            else:
                for k, x in q.items(): yield from walk(x, p + "/" + str(k))
    with ProcessPoolExecutor(3, mp_context=__import__("multiprocessing").get_context("fork")) as ex: fam = dict(ex.map(one, ["N", "M", "B"]))
    json.dump(fam, open(Q + "pick_r1_fam.json", "w"), indent=1, default=float)
    for k, F in fam.items():
        rows = dict(walk(F)); print("==", k, "|", len(rows), "rows; status", {q: x.get("status") for q, x in F.items() if isinstance(x, dict)})
        for q, x in rows.items():
            if x["delta"] is None: print("   none ", q, str(x.get("reason"))[:120])
            else: print(f"  {'WORSE ' if x.get('separated_worse') else 'better' if x.get('separated_better') else '      '} {q} {x['delta']:+.4g} [{x['lo']:+.3g}, {x['hi']:+.3g}] n {x.get('n_units')}")
    print("ZZPICKR1FAM_DONE")
