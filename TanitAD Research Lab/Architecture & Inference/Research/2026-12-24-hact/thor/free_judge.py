"""free_judge.py prep r1s0 | prep d | read : judges card H-HACT2-25 (PREREG_HACT2O.md), arm Tp0 against its twin Tf0, second seed Tf1 beside. Processor only.

prep SET : which plans must be scored -> work2/free/judge/plans_SET.npz (token, fan [N, U, 8, 2]) for `hact2_free.py score`; r1s0: the picks at every price; d: the picks at the prices chosen on r1s0 and the 16 favourites of Tp0 and Tf0
read     : marks, terms, groups, distance from the human, families, what a run says of its favourites -> READ_FREE.{json,txt}
Inputs: work2/free/look/RUN_SET.npz (hact2_free.py look), work2/infer/RUN_SET.npz (the adopted form), pack2_SET.npz. RUNS=Tp0,Tf0,Tf1"""
import glob, json, os, sys
import numpy as np
H = os.environ.get("HACT_ROOT", "/home/nvidia/hact"); CODE = os.environ["CODE"]; sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
import hact_read as R1, hact2_read as R2
W2 = H + "/work2/"; O = os.environ.get("FREE_OUT", W2 + "free/judge") + "/"; LK = os.environ.get("FREE_LOOK", W2 + "free/look") + "/"; RUNS = os.environ.get("RUNS", "Tp0,Tf0,Tf1").split(","); NEW, OLD = RUNS[0], RUNS[1]
PRICES, SAY, TIE, NF, K246, KN = (0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.6, 3.4, 4.5), 4.5, 0.006, 298, [3, 5, 7], [0, 1, 2, 3, 5, 7, 9, 11]; os.makedirs(O, exist_ok=True); TXT = []; TERMS = ("NC", "DAC", "TTC", "C", "EP")


def say(t=""): TXT.append(str(t)); print(t, flush=True)
def refuse(t): raise SystemExit("ZZREFUSE_" + t)
def pdms(t): return 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12


def pack(s):
    with np.load(W2 + f"pack2_{s}.npz") as z: return {k: z[k] for k in ("token", "log", "city", "fan", "key", "terms", "ddc", "off_cmd", "cmd", "v0", "log_xy", "log_ok")}


def look(run, s, P):
    with np.load(LK + f"{run}_{s}.npz") as z: L = {k: z[k] for k in z.files}
    if not np.array_equal(L["token"].astype(str), P["token"].astype(str)): refuse(f"token: {run} on {s} is about other scenes")
    L["score"] = np.concatenate([L["F_score"], L["PL_score"]], 1).astype(np.float64); ok = np.concatenate([L["F_ok"], L["PL_ok"]], 1)[..., :3].astype(np.float64); L["doubt"], L["sure"] = 1 - ok.prod(-1), ok
    every = np.concatenate([L["plans"], P["fan"]], 1).astype(np.float64); L["far"] = np.linalg.norm(every[:, :, K246] - L["goals"][:, None].astype(np.float64), axis=-1).mean(-1); L["every"] = every
    if L["plans"].shape[1] != NF: refuse(f"plans: {L['plans'].shape[1]} of its own")
    return L


def form(L, f, c):                                                            # P = its own plans; B = those and the planner's, tied a little to its own goals
    n, e = (NF, 0.0) if f == "P" else (L["score"].shape[1], TIE); return L["score"][:, :n] - SAY * (c * L["doubt"][:, :n] + e * L["far"][:, :n])


def prep(s):
    P = pack(s); N = len(P["token"]); r = np.arange(N); want = {}
    for run in RUNS:
        L = look(run, s, P)
        if s == "r1s0": pk = {f"{f}|{c:g}": form(L, f, c).argmax(1) for f in "PB" for c in PRICES}
        else:
            C = json.load(open(O + "choice.json"))["price"]; pk = {f: form(L, f, C[run][f]).argmax(1) for f in "PB"}
            if run == OLD: pk["P|1.2"] = form(L, "P", 1.2).argmax(1)
            if run in (NEW, OLD): v = np.argsort(-form(L, "P", C[run]["P"]), 1, kind="stable")[:, :16]; pk.update({f"fav{j}": v[:, j] for j in range(16)})
        want.update({f"{run}|{k}": (v, L["every"][r, v].astype(np.float32)) for k, v in pk.items()})
    names = list(want); A = np.stack([want[k][1] for k in names], 1)                # [N, picks, 8, 2]; each different plan of a scene is scored once
    at, fans = np.zeros((N, len(names)), np.int16), []
    for i in range(N): u, inv = np.unique(A[i].reshape(len(names), -1), axis=0, return_inverse=True); at[i] = inv.reshape(-1); fans.append(u.reshape(-1, 8, 2))
    U = max(map(len, fans)); fan = np.stack([np.concatenate([f, np.repeat(f[-1:], U - len(f), 0)]) for f in fans]).astype(np.float32)
    assert np.array_equal(fan[r[:, None], at], A); np.savez(O + f"plans_{s}.npz", token=P["token"], fan=fan, at=at, names=np.array(names), index=np.stack([want[k][0] for k in names], 1).astype(np.int16)); print("ZZFREEJUDGE_PREP", s, N, "scenes,", len(names), "picks, at most", U, "plans a scene")


def scored(s, P):
    """name -> (terms [N, 5], traffic direction, plan [N, 8, 2], index)"""
    with np.load(O + f"plans_{s}.npz") as z: Z = {k: z[k] for k in z.files}
    g = [np.load(f) for f in sorted(glob.glob(O + f"s_{s}/part_*[0-9].npz"))]; rows = np.concatenate([q["row"] for q in g]); N, r = len(P["token"]), np.arange(len(P["token"]))
    if not np.array_equal(np.sort(rows), r): refuse(f"scores: {len(rows)} of {N} scenes of {s}")
    o = np.argsort(rows); T, D = (np.concatenate([q[k] for q in g])[o] for k in ("terms", "ddc")); return {n: (T[r, Z["at"][:, j]].astype(np.float64), D[r, Z["at"][:, j]].astype(np.float64), Z["fan"][r, Z["at"][:, j]].astype(np.float64), Z["index"][:, j].astype(int)) for j, n in enumerate(Z["names"].tolist())}


def choose():
    P = pack("r1s0"); S = scored("r1s0", P); out = {"price": {}, "table": {}}
    for run in RUNS:
        out["price"][run] = {}
        for f in "PB": t = {c: float(pdms(S[f"{run}|{f}|{c:g}"][0]).mean()) for c in PRICES}; out["table"][f"{run}|{f}"] = t; out["price"][run][f] = max(PRICES, key=lambda c: (round(t[c], 6), -c))      # the smaller price at a tie
    json.dump(out, open(O + "choice.json", "w"), indent=1); print("ZZFREEJUDGE_CHOICE", json.dumps(out["price"]))


def boot(d, log): return [round(float(x), 3) for x in R2.boot(np.asarray(d, np.float64), log, 2000)]
def f3(b): return f"{b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]"


def adopted(run, s, P):
    q = np.load(W2 + f"infer/{run}_{s}.npz"); assert np.array_equal(q["token"], P["token"]); i = np.asarray(R1.pick(P["key"], q["res"])); r = np.arange(len(i)); return P["terms"][r, i].astype(np.float64), P["ddc"][r, i].astype(np.float64), P["fan"][r, i].astype(np.float64), i + NF


def families(s, P, pairs):
    sys.path.insert(0, os.environ["SC"]); import r10rl_read as RR
    X = dict(np.load(f"{H}/work/pack_r1s0.npz")); assert np.array_equal(X["token"], P["token"]); n = len(P["token"])
    dump = lambda F: {"feat_plan": F.reshape(n, -1).astype(np.float32), "gt_future": X["human"], "gt_future_present": np.isfinite(X["human"]).all((1, 2)), "drive_cmd": X["cmd"], "ego_speed0": X["v0"], "lead_grid": X["lead_grid"], "lead_len": X["lead_len"], "lead_n": X["lead_n"], "lead_truncated": X["lead_truncated"], "log_name": X["log"], "token": X["token"]}

    def walk(q, p=""):
        if isinstance(q, dict):
            if "delta" in q and "lo" in q: yield p, q
            else:
                for k, v in q.items(): yield from walk(v, p + "/" + str(k))
    out = {}
    for name, (a, b) in pairs.items():
        F = RR.families(dump(b), dump(a), P["log"].astype(str), RR.N_BOOT, os.environ["TREE_LAUNCH"] + "/taniteval"); out[name] = F; rows = dict(walk(F)); say(f"\n== four families on R1, {name} | {len(rows)} rows; status " + str({k: v.get("status") for k, v in F.items() if isinstance(v, dict)}))
        for k, x in rows.items():
            if x["delta"] is None: continue
            t = "WORSE " if x.get("separated_worse") else "better" if x.get("separated_better") else ""
            room = "distance_keeping" in k and (x["lo"] > 0 or x["hi"] < 0)      # the reader gives these rows no verdict: every one whose interval leaves out 0 is named
            if t or room: say(f"   {t or ('more  ' if x['delta'] > 0 else 'less  ')} {k} {x['delta']:+.4g} [{x['lo']:+.3g}, {x['hi']:+.3g}]")
    return out


def read():
    P = pack("d"); log = P["log"].astype(str); N = len(log); r = np.arange(N); S = scored("d", P); C = json.load(open(O + "choice.json")); price = C["price"]
    for run in RUNS: S[f"{run}|A"] = adopted(run, "d", P)
    V = {k: {**dict(zip(TERMS, 100 * v[0].T)), "PDMS": pdms(v[0]), "direction": 100 * v[1]} for k, v in S.items() if "fav" not in k}; hum, hok = P["log_xy"][:, KN].astype(np.float64), P["log_ok"][:, KN].astype(bool)
    off = {k: (P["off_cmd"][r, np.clip(S[k][3] - NF, 0, 148)] if k.endswith("|A") else np.where(S[k][3] >= NF, P["off_cmd"][r, np.clip(S[k][3] - NF, 0, 148)], np.load(LK + f"{k.split('|')[0]}_d.npz")["F_off"][r, np.clip(S[k][3], 0, NF - 1)])) for k in V}
    for k in V: V[k]["command"] = 100 * (1 - off[k].astype(float))
    say(f"card {os.environ.get('CARD_NAME', 'H-HACT2-25')}: {NEW} against {OLD}; D, {N} scenes, {len(np.unique(log))} recordings; open loop; paired bootstrap over recordings, B 2,000, 95 %"); say("prices chosen on R1 (score there): " + "; ".join(f"{k} " + ", ".join(f"{c}: {v:.2f}" for c, v in t.items()) for k, t in C["table"].items())); say("chosen: " + json.dumps(price))
    out = {"price": price, "table": C["table"], "score": {k: round(float(v["PDMS"].mean()), 3) for k, v in V.items()}, "against": {}}; say("score on D: " + ", ".join(f"{k} {v:.2f}" for k, v in out["score"].items()))
    pairs = {"P": (f"{NEW}|P", f"{OLD}|P"), "B": (f"{NEW}|B", f"{OLD}|B"), "A": (f"{NEW}|A", f"{OLD}|A"), "P against the adopted form": (f"{NEW}|P", f"{OLD}|A"), "B against the adopted form": (f"{NEW}|B", f"{OLD}|A"), "P against the twin at 1.2": (f"{NEW}|P", f"{OLD}|P|1.2")}
    if len(RUNS) > 2: pairs.update({f"second seed of the twin, {f}": (f"{RUNS[2]}|{f}", f"{OLD}|{f}") for f in "PBA"})
    for n, (a, b) in pairs.items():
        e = {t: boot(V[a][t] - V[b][t], log) for t in V[a]}; out["against"][n] = e; say(f"\n== {n}: {a} minus {b}")
        for t, x in e.items(): say(f"   {t:10s} {f3(x)}{'  WORSE' if x[2] < 0 else '  better' if x[1] > 0 else ''}")
        grp = {"under 2 m/s": P["v0"] < 2, "2 to 6": (P["v0"] >= 2) & (P["v0"] < 6), "6 to 10": (P["v0"] >= 6) & (P["v0"] < 10), "over 10": P["v0"] >= 10, "left": P["cmd"] == 0, "straight": P["cmd"] == 1, "right": P["cmd"] == 2, **{str(c): P["city"].astype(str) == c for c in np.unique(P["city"].astype(str))}}
        g = {q: boot((V[a]["PDMS"] - V[b]["PDMS"])[w], log[w]) for q, w in grp.items() if w.any()}; e["groups"] = g; say("   score by group: " + "; ".join(f"{q} {f3(x)}{' WORSE' if x[2] < 0 else ' better' if x[1] > 0 else ''}" for q, x in g.items()))
        h = {f"{t} s": boot((np.linalg.norm(S[a][2][:, j] - hum[:, j], axis=1) - np.linalg.norm(S[b][2][:, j] - hum[:, j], axis=1))[hok[:, j]], log[hok[:, j]]) for t, j in ((2, 3), (4, 5), (6, 7))}; e["farther from the human, m"] = h; say("   farther from the human, m: " + "; ".join(f"{q} {f3(x)}" for q, x in h.items()))
    fav = {}
    for run in (NEW, OLD):                                                     # what a run says of the 16 plans it likes best, and what is true of them
        L = look(run, "d", P); T = np.stack([S[f"{run}|fav{j}"][0] for j in range(16)], 1); I = np.stack([S[f"{run}|fav{j}"][3] for j in range(16)], 1); q = L["sure"][r[:, None], I]
        fav[run] = {n: {"said": round(100 * float(q[..., a].mean()), 2), "true": round(100 * float((T[..., b] >= 1).mean()), 2), "too sure": boot(100 * (q[..., a] - (T[..., b] >= 1)).mean(1), log)} for n, a, b in (("no collision", 1, 0), ("on the road", 0, 1), ("time to collision", 2, 2))}; fav[run]["mean score of the 16"] = round(float(pdms(T).mean()), 2)
    out["favourites"] = fav; say("\n== its 16 favourites among its own plans, said and true, %"); [say(f"   {k}: {v}") for k, v in fav.items()]
    b = pack("r1s0"); SR = scored("r1s0", b); pick = lambda run, f: SR[f"{run}|{f}|{price[run][f]:g}"][2]; old = adopted(OLD, "r1s0", b)[2]
    out["families"] = families("r1s0", b, {"P against the twin's P": (pick(NEW, "P"), pick(OLD, "P")), "B against the twin's B": (pick(NEW, "B"), pick(OLD, "B")), "P against the adopted form": (pick(NEW, "P"), old), "B against the adopted form": (pick(NEW, "B"), old)}) if not os.environ.get("NO_FAM") else {}
    x = out["against"]; care = lambda e: all(e[t][2] >= 0 for t in ("NC", "DAC", "TTC")); m = {"1 BETTER ALONE": x["P"]["PDMS"][1] > 0 and care(x["P"]), "2 BETTER WITH ALL PLANS": x["B"]["PDMS"][1] > 0 and care(x["B"]), "3 KNOWS ITS DOUBT": price[NEW]["P"] != PRICES[-1],
        "4 DIRECTION": x["P against the adopted form"]["direction"][2] >= 0, "5 NOTHING LOST": x["A"]["PDMS"][0] >= -0.2 and x["A"]["PDMS"][1] >= -0.5}
    same = float((S[f"{OLD}|A"][3] == np.asarray(R1.pick(P["key"], np.load(W2 + "infer/Tf0_d.npz")["res"])) + NF).mean()) if OLD == "Tf0" else None; ctl = {"twin's P at 1.2 on D (94.5 with Bf0, asked within 0.5)": out["score"].get(f"{OLD}|P|1.2"), "adopted picks repeated": same}
    seed = {f: round(abs(x[f"second seed of the twin, {f}"]["PDMS"][0]), 3) for f in "PB"} if len(RUNS) > 2 else None; apart = {f: (None if seed is None else x[f]["PDMS"][0] > seed[f]) for f in "PB"}
    out.update(marks=m, controls=ctl, distance_between_two_seeds_of_the_twin=seed, gain_larger_than_that=apart, adopt={"alone": m["1 BETTER ALONE"] and m["5 NOTHING LOST"], "with all plans": m["2 BETTER WITH ALL PLANS"] and m["5 NOTHING LOST"]})
    say(f"\ncontrols {ctl}\ntwo seeds of the twin lie apart by {seed}; the gain is larger: {apart}"); say("ZZFREEJUDGE " + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in m.items()) + f" | ADOPT alone: {'YES' if out['adopt']['alone'] else 'NO'}, with all plans: {'YES' if out['adopt']['with all plans'] else 'NO'} | P {f3(x['P']['PDMS'])}, B {f3(x['B']['PDMS'])}, A {f3(x['A']['PDMS'])}")
    json.dump(out, open(O + "READ_FREE.json", "w"), indent=1, default=float); open(O + "READ_FREE.txt", "w", encoding="utf-8").write("\n".join(TXT) + "\n")


if __name__ == "__main__": {"prep": lambda: prep(sys.argv[2]), "choose": choose, "read": read}[sys.argv[1]]()
