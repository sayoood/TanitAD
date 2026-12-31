"""tp_nt.py score ARM PART PARTS | seams ARM | read ARM : card H-HACT2-27 (PREREG_HACT2AB.md), the run trained on its own plans (Tp0) on navtest, processor only. free_nt.py of card H-HACT2-20 with the prices R1 gave this run and with
the older recipe in the SAME form as the reference: P = 298 plans without a planner, price 1.6 on its own doubt; B = those and the planner's 149 plans, the same price and 0.006 a metre from its own goals. The reference's paths and official rows are the stored ones of 2026-12-28.
NT_TRY=r1 : 48 scenes of R1, spread over its drives, through `score` with picture numbers made anew by tp_nt_cells.py; `same ARM` compares them with what the run's own reading gave (work2/free/look). NT_TRY=known : seams and read with the reference in place of P and B."""
import csv, glob, json, os, sys, time
import numpy as np
R = "/home/nvidia/hact/"; W, Q, WN = R + "work2/", R + "p/", R + "work_nt/"; T = R + "tree_8f1e751356fe/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
TRY, DO, ARM = os.environ.get("NT_TRY", ""), sys.argv[1], sys.argv[2]; SETS = ("nts0", "nts1"); FORMS = {"P": (1.6, 0.0), "B": (1.6, 0.006)}; O = R + "work_nt/official_free/"; os.makedirs(O, exist_ok=True); K246 = [3, 5, 7]
if DO == "score":
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    import hact2_train as TR, hact2_data as D2
    from tanitad.models import hact as H1, hact2 as M
    from tanitad.eval import r10rl_families as RF
    pk = [W + "pack2_r1s0.npz"] * 2 if TRY == "r1" else [WN + f"in2_{s}.npz" for s in SETS]; ce = W + f"p_r1_{ARM}nt/cells.npy" if TRY == "r1" else WN + f"p2_{ARM}/cells.npy"
    P = np.load(pk[0]); tok, v, cmd = P["token"].astype(str), P["v0"].astype(float), P["cmd"]; N = len(tok); assert np.array_equal(np.load(pk[1])["token"].astype(str), tok)
    TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); PACE = (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5); F2 = np.load(Q + "fixed2.npz"); top = max(int(k[1:]) for k in F2.files if k[0] == "E")      # the same 298 plans as in free_d.py
    src = open(Q + "goalplans.py", encoding="utf8").read(); a, b = src.index("def way("), src.index('g = LK["one_goals"]')
    body = src[a:b].replace("(0.0, 0.3, 0.6, 1.0, 1.4, 1.8, -0.3, -0.6, -1.0, -1.5)", str(PACE)); assert str(PACE) in body; ns = {"np": np, "T": TT}; exec(body, ns); fan = ns["fan"]
    E_ = {int(k[1:]): F2[k] for k in F2.files if k[0] == "E" and k[1:].isdigit()}; grp = np.minimum((v // 2).astype(int), top)
    m, _ = TR.load_model(R + f"runs2/{ARM}/final.pt", "cpu"); assert m.cfg.say == "factors"; d = [TR.Scenes(q, ce, "cpu") for q in pk]; TR.same_eyes(m, d[0].rec, R + f"runs2/{ARM}/final.pt")
    p, n = int(sys.argv[3]), int(sys.argv[4]); mine = np.arange(p, N, n)[:48 if TRY == "r1" else None]; assert TRY != "r1" or (p, n) == (0, 43); out, t0 = {}, time.time(); put = lambda k, y: out.setdefault(k, []).append(np.asarray(y))
    with torch.inference_mode():
        for j in range(0, len(mine), 16):
            i = mine[j:j + 16]; r = torch.as_tensor(i); x = [TR.score_inputs(q.batch(r, None, 2)) for q in d]; o0 = m.score(**{**x[0], "base": torch.zeros_like(x[0]["base"])}); g = torch.stack(o0["goal"], 1).numpy()
            F = np.concatenate([np.stack([fan(q.astype(float), s) for q, s in zip(g, v[i])]), np.stack([E_[q] for q in grp[i]])], 1).astype(np.float32); nF = F.shape[1]; off = np.stack([D2.off_command(RF, f, int(c)) for f, c in zip(F, cmd[i])])
            z = lambda q: torch.zeros_like(q["base"]); y = {"base": torch.cat([torch.zeros(len(i), nF).to(x[1]["base"]), z(x[1]), x[0]["base"], x[1]["base"]], 1), "cand": torch.cat([H1.resample_knots(torch.from_numpy(F)).to(x[1]["cand"]), x[1]["cand"], x[0]["cand"], x[1]["cand"]], 1), "off_cmd": torch.cat([torch.from_numpy(off).to(x[1]["off_cmd"]), x[1]["off_cmd"], x[0]["off_cmd"], x[1]["off_cmd"]], 1)}      # a plan's score does not depend on the plans beside it; the last two: the adopted form with its ranking, the control
            o1 = m.score(**{**x[1], **y}); at = [nF, nF + 149, nF + 298, nF + 447]; hide = lambda s, q: s.float().masked_fill(~q.ok[r], float("-inf")).numpy()
            for k, (s, ok, q, c) in {"PL0": (o0["score"], o0["ok"], 0, 1), "PL1": (o1["score"][:, at[0]:at[1]], o1["ok"][:, at[0]:at[1]], 1, 2)}.items(): put(k + "_score", hide(s, d[q])); put(k + "_ok", ok.float().numpy()[..., :3]); put(k + "_adopted", hide(o1["score"][:, at[c]:at[c + 1]], d[q]).argmax(1))
            put("F_score", o1["score"][:, :nF].float().numpy()); put("F_ok", o1["ok"][:, :nF].float().numpy()[..., :3]); put("rows", i); put("goals", g[..., :2]); put("plans", F); put("off", off)
            if j % 160 == 0: print(j, "of", len(mine), round(time.time() - t0), "s", flush=True)
    np.savez(Q + f"nt{TRY}_{ARM}_{p}.npz", **{k: np.concatenate(q) for k, q in out.items()}); print("ZZFREENTSCORE done", round(time.time() - t0), "s"); sys.exit()

if DO == "same":
    from tanitad.models import hact2 as M
    a, b, u = np.load(Q + f"ntr1_{ARM}_0.npz"), np.load(W + f"free/look/{ARM}_r1s0.npz"), np.load(W + "pack2_r1s0.npz"); i = a["rows"]; n = len(i); assert np.array_equal(b["token"], u["token"]) and n == 48; e = {"scenes": n, "drives": len(set(b["log"][i].tolist()))}; dbt = lambda k: 1 - k[..., :3].astype(float).prod(-1)
    def choose(F, ok, PL, okp, pl, g, off): # the two forms as in `picks`
        sc, db = np.concatenate([F, PL], 1).astype(float), np.concatenate([dbt(ok), dbt(okp)], 1); far = np.linalg.norm(np.concatenate([pl, u["fan"][i]], 1)[:, :, K246].astype(float) - g[:, None].astype(float), axis=-1).mean(-1)
        return {k: ((sc[:, :m] - M.SAY_SCALE * (c * db[:, :m] + w * far[:, :m])), m) for (k, (c, w)), m in zip(FORMS.items(), (298, 447))}
    x, y = choose(a["F_score"], a["F_ok"], a["PL0_score"], a["PL0_ok"], a["plans"], a["goals"], a["off"]), choose(b["F_score"][i], b["F_ok"][i], b["PL_score"][i], b["PL_ok"][i], b["plans"][i], b["goals"][i], b["F_off"][i])
    for k in FORMS: s, t = x[k][0], y[k][0]; p, q = s.argmax(1), t.argmax(1); j = np.arange(n); A, D = (np.concatenate([z, u["fan"][i]], 1) for z in (a["plans"], b["plans"][i])); w = np.linalg.norm(A[j, p] - D[j, q], axis=-1).max(-1); e[k] = {"same number": int((p == q).sum()), "same path (nowhere more than 0.5 m apart)": int((w <= .5).sum()), "farthest apart, m": round(float(w.max()), 3), "largest cost of another pick, points of the score": round(float((t[np.arange(n), q] - t[np.arange(n), p]).max()), 4)}
    w = np.isfinite(a["F_score"]) & np.isfinite(b["F_score"][i]); e.update({"goals, largest difference m": round(float(np.abs(a["goals"] - b["goals"][i]).max()), 4), "plans, largest difference m": round(float(np.abs(a["plans"] - b["plans"][i]).max()), 4), "score, largest and mean difference": [round(float(np.abs((a["F_score"] - b["F_score"][i])[w]).max()), 4), round(float(np.abs((a["F_score"] - b["F_score"][i])[w]).mean()), 5)], "spread of the score": round(float(b["F_score"][i][w].std()), 3), "leaves the command, same": float((a["off"] == b["F_off"][i]).mean())})
    e["fine"] = all(e[k]["same path (nowhere more than 0.5 m apart)"] >= 46 for k in FORMS) and e["leaves the command, same"] >= .999; json.dump(e, open(Q + f"ntr1_{ARM}_same.json", "w"), indent=1); print("ZZTPNTSAME", json.dumps(e)); sys.exit()

import hact_read as R1, hact2_read as R2, hact2_data as D2
from tanitad.eval import r10rl_families as RF
from tanitad.models import hact2 as M
PK = {s: {k: q[k] for k in ("token", "log", "key", "terms", "cmd", "fan", "log_xy", "log_ok", "human", "v0", "lead_grid", "lead_len", "lead_n", "lead_truncated")} for s in SETS for q in [np.load(WN + f"pack_{s}.npz")]}; IN = {s: np.load(WN + f"in2_{s}.npz")["off_cmd"] for s in SETS}
tok, log = PK["nts0"]["token"], PK["nts0"]["log"].astype(str); N = len(tok); r = np.arange(N); assert N == 12146 and np.array_equal(tok, PK["nts1"]["token"]); stored = {(a, s): R1.pick(PK[s]["key"], None if a == "planner" else np.load(WN + f"infer/{a}_{s}.npz")["res"]) for a in ("planner", "Tf0") for s in SETS}


def ref(k, s):
    """the older recipe Tf0 in the same form: its stored paths of 2026-12-28, in the order of the packs"""
    q = np.load(O + f"Tf0{k}_{'nts0' if k == 'P' else s}.seam.npz"); at = {t: i for i, t in enumerate(q["token"].tolist())}; p = q["knots"][[at[t] for t in tok.tolist()]].astype(float); return p, np.array([D2.off_command(RF, p[[i]].astype(np.float32), int(c))[0] for i, c in enumerate(PK[s]["cmd"])])


def picks():
    """name -> set -> (plans [N, 8, 2], leaves the command or not)"""
    if TRY == "known": return {k: {s: ref(k, s) for s in SETS} for k in "PB"}, {}
    fs = [np.load(f) for f in sorted(glob.glob(Q + f"nt_{ARM}_[0-9].npz"))]; o = np.concatenate([f["rows"] for f in fs]).argsort(); S = {k: np.concatenate([f[k] for f in fs])[o] for k in fs[0].files}; assert np.array_equal(np.concatenate([f["rows"] for f in fs])[o], r)
    same = {s: float((S[f"PL{q}_adopted"] == stored[ARM, s]).mean()) for q, s in enumerate(SETS)} if (ARM, "nts0") in stored else {}; out = {"P": {}, "B": {}}; dbt = lambda k: 1 - S[k + "_ok"].astype(float).prod(-1)
    for q, s in enumerate(SETS):
        pl = np.concatenate([S["plans"], PK[s]["fan"]], 1).astype(float); far = np.linalg.norm(pl[:, :, K246] - S["goals"][:, None].astype(float), axis=-1).mean(-1); sc = np.concatenate([S["F_score"], S[f"PL{q}_score"]], 1).astype(float); db = np.concatenate([dbt("F"), dbt(f"PL{q}")], 1); off = np.concatenate([S["off"], IN[s]], 1); nF = S["plans"].shape[1]
        for k, (c, e) in FORMS.items(): n = nF if k == "P" else pl.shape[1]; a = (sc[:, :n] - M.SAY_SCALE * (c * db[:, :n] + e * far[:, :n])).argmax(1); out[k][s] = (pl[r, a], off[r, a])
    assert np.array_equal(out["P"]["nts0"][0], out["P"]["nts1"][0]); return out, same


PICK, _ = picks(); names = {"P": ["nts0"], "B": list(SETS), "TfP": ["nts0"], "TfB": list(SETS)}; same = json.load(open(Q + f"ntr1_{ARM}_same.json")) if os.path.exists(Q + f"ntr1_{ARM}_same.json") else {"fine": False}
if DO == "seams":
    sys.path.insert(0, T + "/../taniteval"); from taniteval.bench.navsim.bridge import knots_to_navsim
    BR = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/bridge_navtest/seam_R8_LEGAL"; at = {t: i for i, t in enumerate(tok.tolist())}
    for k in "PB":
        for s in names[k]:
            L = np.load(BR + ("_s1.npz" if s == "nts1" else ".npz")); assert set(at) == set(L["token"].tolist()) and len(L["token"]) == N and set(L["source"].tolist()) == {"precomputed"}
            kn = PICK[k][s][0][[at[t] for t in L["token"].tolist()]].astype(np.float32); po = np.stack([knots_to_navsim(np.asarray(q, np.float64)) for q in kn]).astype(np.float32)
            if TRY == "known": q = np.load(O + f"Tf0{k}_{s}.seam.npz"); print("poses as in the earlier read", float(np.abs(q["poses"] - po).max()), np.array_equal(q["token"], L["token"])); continue
            np.savez(O + f"{ARM}{k}_{s}.seam.npz", token=L["token"], fingerprint=L["fingerprint"], source=L["source"], poses=po, knots=kn, sampling=L["sampling"], arm=np.asarray(f"HACT_{ARM}{k}_{s}")); print("ZZFREENTSEAM", ARM + k, s)
    sys.exit()
import r10rl_read as RR
PICK.update({"Tf" + k: {s: ref(k, s) for s in SETS} for k in "PB"})
from concurrent.futures import ProcessPoolExecutor
BANK = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/scores_navtest/"; near = np.load(WN + "near2.npz"); assert np.array_equal(near["token"], tok); v0, cmd = PK["nts0"]["v0"].astype(float), PK["nts0"]["cmd"]


def rows(a, s):
    if a == "planner": n = "r8nt_rrv_R8_LEGAL" + ("_s1" if s == "nts1" else ""); return f"{BANK}{n}/{n}.csv"
    return WN + f"official2/{a}_{s}.csv" if a in ("Tf0", "Mf0") else O + f"Tf0{a[-1]}_{s}.csv" if TRY == "known" or a in ("TfP", "TfB") else O + f"{ARM}{a}_{s}.csv"


def value(a, s):
    f = rows(a, s); y = R1.official(f, tok); d = {q["token"]: 100 * float(q["driving_direction_compliance"]) for q in csv.DictReader(open(f, encoding="utf-8")) if q["token"] != "average"}; p, off = PICK[a][s] if a in PICK else (PK[s]["fan"][r, stored[a, s]].astype(float), IN[s][r, stored[a, s]])
    e = {f"off the human at {t} s, m": np.where(PK[s]["log_ok"][:, :j + 1].all(1), np.linalg.norm(p[:, k] - PK[s]["log_xy"][:, j], axis=-1), np.nan) for t, k, j in ((2, 3, 3), (4, 5, 7), (6, 7, 11))}
    return {**{c: y[:, q] for q, c in enumerate(R1.SCORES)}, "0-point scenes, %": 100.0 * (y[:, 5] <= 0), "direction": np.array([d[t] for t in tok.tolist()]), "turn command": np.where(cmd != 1, 100.0 * (off == 0), np.nan), **e}


def dump(a, s):
    q = PK[s]; p = PICK[a][s][0] if a in PICK else q["fan"][r, stored[a, s]]
    return {"feat_plan": p.reshape(N, -1).astype(np.float32), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"], **{k: q[k] for k in ("lead_grid", "lead_len", "lead_n", "lead_truncated", "token")}, "log_name": q["log"]}


def fam(c): return f"{c[0]} against Tf0 in the same form, {c[1]}", RR.families(dump("Tf" + c[0], c[1]), dump(*c), log, RR.N_BOOT, os.environ["TREE_LAUNCH"] + "/taniteval")


def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, x in q.items(): yield from walk(x, p + "/" + str(k))


V = {a: [value(a, s) for s in (names[a] if a in names else SETS)] for a in ("Tf0", "planner", "TfP", "TfB", "P", "B")}; A = {a: {k: np.mean([x[k] for x in v], 0) for k in v[0]} for a, v in V.items()}; up = lambda k: not k.startswith(("0-point", "off the human"))
print("controls: 48 scenes of R1 judged again", same, "| Tf0", round(float(A["Tf0"]["PDMS"].mean()), 3), "planner", round(float(A["planner"]["PDMS"].mean()), 3)); J = {"judged again on R1": same, "scenes": N, "logs": len(set(log)), "level": {a: {k: round(float(np.nanmean(x)), 3) for k, x in v.items()} for a, v in A.items()}}
[print(f"  {a:8s}", x) for a, x in J["level"].items()]; parts = {**{str(c): near["city"] == c for c in np.unique(near["city"])}, "left": cmd == 0, "straight": cmd == 1, "right": cmd == 2, "under 2 m/s": v0 < 2, "2 to 6": (v0 >= 2) & (v0 < 6), "6 to 10": (v0 >= 6) & (v0 < 10), "over 10": v0 >= 10}
for a, b in (("P", "TfP"), ("B", "TfB"), ("P", "Tf0"), ("B", "Tf0"), ("P", "planner"), ("B", "planner"), ("B", "P")):
    J[f"{a} - {b}"] = e = {k: [round(q, 3) for q in R2.boot(A[a][k] - A[b][k], log)] for k in A[a]}; e.update({"PDMS, " + k: [round(q, 3) for q in R2.boot((A[a]["PDMS"] - A[b]["PDMS"])[m], log[m])] for k, m in parts.items()}); print("==", a, "minus", b)
    [print(f"   {k:28s} {x[0]:+.3g} [{x[1]:+.3g}, {x[2]:+.3g}]{'' if x[1] <= 0 <= x[2] else ' better' if (x[0] > 0) == up(k) else ' WORSE'}") for k, x in e.items()]
with ProcessPoolExecutor(3, mp_context=__import__("multiprocessing").get_context("fork")) as ex: J["families"] = dict(ex.map(fam, [("P", "nts0"), ("B", "nts0"), ("B", "nts1")]))
for n, F in J["families"].items():
    w = dict(walk(F)); print("==", n, "|", len(w), "rows; status", {k: x.get("status") for k, x in F.items() if isinstance(x, dict)})
    for k, x in w.items():
        if x["delta"] is None: print("   none ", k, str(x.get("reason"))[:120])
        else: print(f"  {'WORSE ' if x.get('separated_worse') else 'better' if x.get('separated_better') else '      '} {k} {x['delta']:+.4g} [{x['lo']:+.3g}, {x['hi']:+.3g}] n {x.get('n_units')}")
json.dump(J, open(Q + f"nt{TRY}_{ARM}_read.json", "w"), indent=1, default=float); p, b = J["P - TfP"], J["B - TfB"]; fine = lambda e: all(e[k][2] >= 0 for k in ("NC", "DAC", "TTC")); lv = J["level"]
ctl = same["fine"] and abs(lv["Tf0"]["PDMS"] - 92.118) < .002 and abs(lv["planner"]["PDMS"] - 85.115) < .002 and abs(lv["TfP"]["PDMS"] - 93.10) < .006 and abs(lv["TfB"]["PDMS"] - 93.32) < .006; yes = lambda q: "YES" if q else "NO"
print(f"ZZTPNTREAD {ARM} controls {'fine' if ctl else 'FAILED'} | ALONE BETTER: {yes(p['PDMS'][1] > 0 and fine(p))} | ALONE HOLDS: {yes(p['PDMS'][1] >= -0.3 and fine(p))} {p['PDMS']} | ALL PLANS BETTER: {yes(b['PDMS'][1] > 0 and fine(b))} {b['PDMS']} | levels {lv['P']['PDMS']} and {lv['B']['PDMS']}")
