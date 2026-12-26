"""The read of bar 4 (PREREG_HACT2.md): the full arm on navtest against PL and the planner. nt2_table.py WORK SCRIPTS OFFICIAL SCENES J|S careful|built-in F0 F1 FJ F0c F1c FJc   (F = the final arm: the joint pick J, or the mean of the two seeds S, under the rule named; beside = the other of J and S under the same rule; other rule = the same form under the other rule)
Two sets of plans (the planner's inference seeds) and all training seeds are averaged per scene; paired bootstrap over logs, B 2000: it answers another draw of drives. Writes WORK/READ_NT2.json and prints it."""
import csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
WN, S, O, EXP, FINAL, RULE, *ARMS = sys.argv[1:]; assert FINAL in "JS" and RULE in ("careful", "built-in") and len(ARMS) == 6; H = "/home/nvidia/hact"; TL, SC = os.environ["TREE_LAUNCH"], os.environ["SC"]
sys.path[:0] = [S + "/..", S, SC]
import hact_read as R1, hact2_read as R2, r10rl_read as RR
SETS, KS = ("nts0", "nts1"), ("PDMS", "NC", "DAC", "TTC", "C", "EP", "zero", "direction", "command", "human_m"); SMALLER = ("zero", "human_m")
P = {s: {k: v for k, v in np.load(f"{WN}/pack_{s}.npz").items() if k in ("token", "log", "key", "terms", "cmd", "fan", "log_xy", "log_ok")} for s in SETS}
for s in SETS:
    q = np.load(f"{WN}/in2_{s}.npz"); assert np.array_equal(q["token"], P[s]["token"]); P[s].update(off_cmd=q["off_cmd"], ddc=np.zeros(P[s]["key"].shape))
BANK = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/scores_navtest/"
def rows(a, s):
    """The official scorer's own rows of an arm's picks: this read's, those of PL's read, or the banked ones of the planner."""
    if a in ARMS: return f"{O}/{a}_{s}.csv"
    n = "r8nt_rrv_R8_LEGAL" + ("_s1" if s == "nts1" else ""); return f"{BANK}{n}/{n}.csv" if a == "planner" and os.environ.get("NT_REHEARSAL") != "1" else f"{WN}/official/{a}_{s}.csv"
def direction(a, s):
    d = {r["token"]: 100 * float(r["driving_direction_compliance"]) for r in csv.DictReader(open(rows(a, s), encoding="utf-8")) if r["token"] != "average"}; return np.array([d[t] for t in tok.tolist()])
tok, log = P["nts0"]["token"], P["nts0"]["log"].astype(str)
def res(a, s):
    z = np.load(f"{WN}/infer/{a}_{s}.npz"); assert np.array_equal(z["token"], tok), (a, s); return z["res"]
def pick(a, s): return R1.pick(P[s]["key"], None if a == "planner" else res(a, s))
def dump(a, s):
    q, p = np.load(f"{WN}/pack_{s}.npz"), pick(a, s); n = len(p); assert np.array_equal(q["token"], tok)
    return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"], **{k: q[k] for k in ("lead_grid", "lead_len", "lead_n", "lead_truncated", "token")}, "log_name": q["log"]}
def fam(c): b, a, s = c; return f"{a} against {b}, {s}", RR.families(dump(b, s), dump(a, s), log, RR.N_BOOT, TL + "/taniteval")
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
worse = lambda k, q: q[1] > 0 if k in SMALLER else q[2] < 0
def verdict(FP, FB):
    """Bar 4 as written: at least +1.0 over PL with the interval above 0; NC, DAC, TTC, EP none separated worse than PL; command and direction not separated worse than the planner."""
    w = [f"{k} against PL" for k in ("NC", "DAC", "TTC", "EP") if worse(k, FP[k])] + [f"{k} against the planner" for k in ("command", "direction") if worse(k, FB[k])]
    return ("PASS" if FP["PDMS"][0] >= 1.0 and FP["PDMS"][1] > 0 and not w else "NOT MET"), w
if __name__ == "__main__":
    assert np.array_equal(tok, P["nts1"]["token"]) and len(tok) == int(EXP), "scenes"
    form = lambda f, r: ARMS[3 * (r == "careful"):][:3][slice(2, 3) if f == "J" else slice(0, 2 if ARMS[0][0] == ARMS[1][0] else 1)]; other = {"J": "S", "S": "J", "careful": "built-in", "built-in": "careful"}
    G = {"planner": ["planner"], "PL": ["PL0", "PL1"], "F": form(FINAL, RULE), "beside": form(other[FINAL], RULE), "other rule": form(FINAL, other[RULE])}; have = lambda a: a == "planner" or all(os.path.exists(f"{WN}/infer/{a}_{s}.npz") for s in SETS); G = {k: v for k, v in G.items() if all(map(have, v))}
    V = {(a, s): {**R2.values(P[s], pick(a, s)), "direction": direction(a, s)} for g in G.values() for a in g for s in SETS}; M = {g: {k: np.mean([V[a, s][k] for a in v for s in SETS], 0) for k in KS} for g, v in G.items()}
    B = lambda d, w=slice(None): [round(float(x), 3) for x in R2.boot(d[w], log[w])]; D = lambda x, y, w=slice(None): {k: B(M[x][k] - M[y][k], w) for k in KS}
    J = {"final": FINAL, "rule": RULE, "arms": ARMS, "groups": G, "scenes": len(tok), "logs": len(set(log)), "tier": "NAVSIM v1.1 PDMS, open loop, other traffic does not react", "level": {g: {k: round(float(np.nanmean(v[k])), 3) for k in KS} for g, v in M.items()}, "each": {f"{a} {s}": round(float(v["PDMS"].mean()), 3) for (a, s), v in V.items()}}
    J["official"] = {}
    for a, s in V: J["official"][f"{a} {s}"] = R1.largest_gap(R1.scores(P[s]["terms"], pick(a, s)), R1.official(rows(a, s), tok))
    same = all(v["scenes_off"] == 0 for v in J["official"].values()); J["F - planner"], J["F - beside"], J["F - other rule"] = D("F", "planner"), D("F", "beside"), D("F", "other rule")
    if "PL" in G: J["F - PL"], J["PL - planner"] = D("F", "PL"), D("PL", "planner"); J["bar 4"], J["what is separated worse in bar 4"] = verdict(J["F - PL"], J["F - planner"]) if same else ("NO VERDICT: official rows differ", [])
    tr = {}                                                                        # nothing HAct trained on may be here
    for n, f in (("first set", "work/tokens_train.json"), ("further scenes", "work2/tokens_x.json"), ("D", "work2/tokens_d.json"), ("R2", "work/tokens_r2.json"), ("R1", "work/tokens_r1.json")): tr[n] = len(set(json.load(open(f"{H}/{f}"))["tokens"]) & set(tok.tolist()))
    lg = {l for s in ("train", "x") for l in np.unique(np.load(f"{H}/work2/pack2_{s}.npz")["log"]).astype(str)}; rec = lambda l: "_".join(l.split("_")[:2]); J["shared with training"] = {"scenes": tr, "logs": len(lg & set(log)), "recordings": len(set(map(rec, lg)) & set(map(rec, log)))}
    near = np.load(f"{WN}/near2.npz"); assert np.array_equal(near["token"], tok); ref = "PL" if "PL" in G else "planner"
    part = lambda w: {"scenes": int(w.sum()), "logs": len(set(log[w])), **{g: round(float(M[g]["PDMS"][w].mean()), 2) for g in M}, f"F - {ref}": B(M["F"]["PDMS"] - M[ref]["PDMS"], w) if len(set(log[w])) > 4 else "under 5 logs"}
    J["city"] = {str(c): part(near["city"] == c) for c in np.unique(near["city"])}; J["distance to training"] = {n: part((near["metres"] >= a) & (near["metres"] < b)) for n, a, b in R1.DISTANCES}
    J["command"] = {n: part(P["nts0"]["cmd"] == c) for c, n in ((0, "left"), (1, "straight"), (2, "right"))}
    best = [100 * np.where(np.isfinite(P[s]["key"]), R1.TR_pdms(P[s]["terms"].astype(np.float64)), 0).max(1).mean() for s in SETS]; J["best plan offered"] = round(float(np.mean(best)), 2)
    with ProcessPoolExecutor(4) as ex: J["families"] = dict(ex.map(fam, [(b, a, s) for b in (["PL0"] if "PL" in G else []) + ["planner"] for a in G["F"] for s in SETS]))
    json.dump(J, open(f"{WN}/READ_NT2.json", "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    f = lambda d: " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *q, "" if q[1] <= 0 <= q[2] else " WORSE" if worse(k, q) else " better") for k, q in d.items())
    print("AGAINST THE GOAL OF 95: %.2f, %.2f points to go" % (J["level"]["F"]["PDMS"], 95 - J["level"]["F"]["PDMS"])); print("final arm:", {"J": "the two together", "S": "mean of the two seeds alone" if ARMS[0][0] == ARMS[1][0] else "the first arm alone"}[FINAL], RULE, "rule", G["F"]); print("bar 4:", J.get("bar 4", "needs PL"), J.get("what is separated worse in bar 4", ""))
    for g, v in J["level"].items(): print("%-8s" % g, " ".join("%s %.2f" % q for q in v.items()))
    for k in ("F - PL", "F - planner", "F - beside", "F - other rule", "PL - planner"): print(k, f(J[k])) if k in J else None
    for k in ("each", "official", "shared with training", "best plan offered"): print(k, json.dumps(J[k]))
    for t in ("city", "distance to training", "command"): [print(t, k, json.dumps(v)) for k, v in J[t].items()]
    for n, F in J["families"].items():
        rows = dict(walk(F)); print("==", n, len(rows), "rows", {k: v.get("status") for k, v in F.items() if isinstance(v, dict)})
        for r, x in rows.items(): print("  ", "WORSE " if x.get("separated_worse") else "better" if x.get("separated_better") else "      ", r, "not computed: " + str(x.get("reason"))[:120] if x["delta"] is None else "%+.4g [%+.3g, %+.3g] n %s" % (x["delta"], x["lo"], x["hi"], x.get("n_units")))
