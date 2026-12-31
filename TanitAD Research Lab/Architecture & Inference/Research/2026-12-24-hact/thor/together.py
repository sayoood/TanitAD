"""together.py prep SET | choose | read : card H-HACT2-26 (PREREG_HACT2AA.md): three trainings of HAct 2 judge the same 298 plans; the plan with the highest mean is picked. Processor only.
Uses free_judge.py's own loaders, form, scorer files and bootstrap (FREE_OUT = work2/free/together). RUNS=Tp0,Tf0,Tf1"""
import json, os, sys
sys.path.insert(0, "/home/nvidia/hact/free"); import free_judge as J, numpy as np
R = J.RUNS; ROWS = {"all three": R, "Tf0 and Tf1": R[1:], **{r: [r] for r in R}}; COM = np.r_[149:298, 298:447]      # the fixed shapes and the planner's plans: the same in every run
CARD = "/home/nvidia/hact/PREREG_HACT2AA.md"; import hashlib; assert hashlib.sha256(open(CARD, "rb").read()).hexdigest() == "42dc1a32baa261e2b29b84c8f2f92a5069a8b9a37e514dc167db0df023837b5a"


def looks(s, P):
    L = {r: J.look(r, s, P) for r in R}
    for r in R[1:]: assert np.array_equal(L[r]["every"][:, COM], L[R[0]]["every"][:, COM]), "plans differ"
    return L


def mean(L, runs, c): return np.mean([J.form(L[r], "B", c)[:, COM] for r in runs], 0)


def prep(s):
    P = J.pack(s); N, n = len(P["token"]), np.arange(len(P["token"])); L = looks(s, P); every = L[R[0]]["every"][:, COM]
    if s == "r1s0": pk = {f"{k}|{c:g}": mean(L, v, c).argmax(1) for k, v in ROWS.items() for c in J.PRICES}
    else: C = json.load(open(J.O + "choice.json"))["price"]; pk = {k: mean(L, v, C[k]).argmax(1) for k, v in ROWS.items()}
    names = list(pk); A = np.stack([every[n, pk[k]].astype(np.float32) for k in names], 1); at, fans = np.zeros((N, len(names)), np.int16), []
    for i in range(N): u, inv = np.unique(A[i].reshape(len(names), -1), axis=0, return_inverse=True); at[i] = inv.reshape(-1); fans.append(u.reshape(-1, 8, 2))
    U = max(map(len, fans)); fan = np.stack([np.concatenate([f, np.repeat(f[-1:], U - len(f), 0)]) for f in fans]).astype(np.float32); assert np.array_equal(fan[n[:, None], at], A)
    np.savez(J.O + f"plans_{s}.npz", token=P["token"], fan=fan, at=at, names=np.array(names), index=np.stack([COM[pk[k]] for k in names], 1).astype(np.int16)); print("ZZTOGETHER_PREP", s, N, "scenes,", len(names), "picks, at most", U, "plans a scene")


def choose():
    S = J.scored("r1s0", J.pack("r1s0")); t = {k: {c: float(J.pdms(S[f"{k}|{c:g}"][0]).mean()) for c in J.PRICES} for k in ROWS}
    json.dump({"price": {k: max(J.PRICES, key=lambda c: (round(v[c], 6), -c)) for k, v in t.items()}, "table": t}, open(J.O + "choice.json", "w"), indent=1)


def read():
    P = J.pack("d"); log = P["log"].astype(str); S = J.scored("d", P); C = json.load(open(J.O + "choice.json")); f3, say = J.f3, J.say; r = np.arange(len(log))
    W2 = J.W2 + "free/judge/"; stored = json.load(open(W2 + "choice.json"))["price"]; z = np.load(W2 + "plans_d.npz"); nm = z["names"].tolist(); same = {f"{k}|{f}": float((J.form(J.look(k, "d", P), f, stored[k][f]).argmax(1) == z["index"][:, nm.index(f"{k}|{f}")]).mean()) for k in R for f in "PB"}
    say(f"card H-HACT2-26 | D, {len(log)} scenes, {len(np.unique(log))} recordings; open loop; paired bootstrap over recordings, B 2,000, 95 %; the same 298 plans in every row"); say("control, stored picks repeated: " + json.dumps(same)); say("prices from R1: " + json.dumps(C["price"])); [say(f"   R1 {k}: " + ", ".join(f"{c} {x:.2f}" for c, x in t.items())) for k, t in C["table"].items()]
    V = {k: {**dict(zip(J.TERMS, 100 * v[0].T)), "PDMS": J.pdms(v[0]), "direction": 100 * v[1]} for k, v in S.items()}
    for k, v in V.items(): say(f"   D {k:12s} " + " ".join(f"{t} {x.mean():.2f}" for t, x in v.items()) + f"  score 0 {100 * (v['PDMS'] == 0).mean():.2f} %")
    O = J.O; J.O = W2; B = J.scored("d", P)["Tp0|B"]; J.O = O; best = {**dict(zip(J.TERMS, 100 * B[0].T)), "PDMS": J.pdms(B[0]), "direction": 100 * B[1]}; two = {t: (V["Tf0"][t] + V["Tf1"][t]) / 2 for t in V["Tf0"]}; res = {}
    for n, a, b in (("all three against Tp0 alone", V["all three"], V["Tp0"]), ("Tf0 and Tf1 together against their mean alone", V["Tf0 and Tf1"], two), ("all three against Tp0's best form (B with its own goal plans)", V["all three"], best), ("Tp0 alone here against its best form", V["Tp0"], best)):
        e = {t: J.boot(a[t] - b[t], log) for t in a}; res[n] = e; say(f"\n== {n}"); [say(f"   {t:10s} {f3(x)}{'  WORSE' if x[2] < 0 else '  better' if x[1] > 0 else ''}") for t, x in e.items()]
    p = {k: S[k][3] for k in ROWS}; say("\nsame pick: " + ", ".join(f"{a} / {b} {100 * float((p[a] == p[b]).mean()):.1f} %" for a, b in (("Tp0", "Tf0"), ("Tf0", "Tf1"), ("Tp0", "Tf1"), ("all three", "Tp0"))))
    b = J.pack("r1s0"); SR = J.scored("r1s0", b); q = lambda k: SR[f"{k}|{C['price'][k]:g}"][2]; res["families"] = J.families("r1s0", b, {"all three against Tp0 alone": (q("all three"), q("Tp0"))})
    x, y, w = (res[k] for k in ("all three against Tp0 alone", "Tf0 and Tf1 together against their mean alone", "all three against Tp0's best form (B with its own goal plans)")); m = {"1 TOGETHER IS BETTER": x["PDMS"][1] > 0 and all(x[t][2] >= 0 for t in ("NC", "DAC", "TTC")), "2 THE RECIPE ITSELF": y["PDMS"][1] > 0, "3 WORTH CARRYING ON": w["PDMS"][0] >= 0.15}; res.update(marks=m, control=same, price=C["price"], table=C["table"])
    say("\nZZTOGETHER " + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in m.items()) + f" | {f3(x['PDMS'])}, {f3(y['PDMS'])}, {f3(w['PDMS'])}" + ("" if min(same.values()) == 1 else " | CONTROL FAILED")); json.dump(res, open(J.O + "READ_TOGETHER.json", "w"), indent=1, default=float); open(J.O + "READ_TOGETHER.txt", "w", encoding="utf-8").write("\n".join(J.TXT) + "\n")


if __name__ == "__main__": {"prep": lambda: prep(sys.argv[2]), "choose": choose, "read": read}[sys.argv[1]]()
