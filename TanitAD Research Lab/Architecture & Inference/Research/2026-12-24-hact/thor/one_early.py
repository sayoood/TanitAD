"""one_early.py: Uf0 alone with today's picture, from the scores the judge has made already (its last step still waits for the pick file of the camera sets).
Against Tp0 alone, against itself with six cameras; the judge's own functions, prices, bootstrap. Prints only."""
import json, os, sys
H = "/home/nvidia/hact"; F = H + "/work2/free/"; os.environ.update(FREE_OUT=F + "judge_Uf0one", RUNS="Uf0one,Tp0"); sys.path.insert(0, H + "/every")
import numpy as np, free_judge as J
P = J.pack("d"); log = P["log"].astype(str); one, c1 = J.scored("d", P), json.load(open(J.O + "choice.json")); J.O = F + "judge_Uf0six/"; six = J.scored("d", P)
print("prices", json.dumps(c1["price"]), "| on R1:", {k: round(max(v.values()), 2) for k, v in c1["table"].items()})
V = lambda S, k: {**dict(zip(J.TERMS, 100 * S[k][0].T)), "PDMS": J.pdms(S[k][0]), "direction": 100 * S[k][1]}
same = max(float(np.abs(V(one, f"Tp0|{f}")["PDMS"] - V(six, f"Tp0|{f}")["PDMS"]).max()) for f in "PB"); print("control: Tp0 is the same in both judges, largest difference", same)
for f in "PB":
    o, s, t = V(one, f"Uf0one|{f}"), V(six, f"Uf0six|{f}"), V(one, f"Tp0|{f}"); print(f"\n{f}: today's picture {o['PDMS'].mean():.2f}, six cameras {s['PDMS'].mean():.2f}, Tp0 {t['PDMS'].mean():.2f}")
    for n, a, b in (("today's picture minus Tp0", o, t), ("six cameras minus today's picture", s, o)):
        print("  " + n + ": " + "; ".join(f"{k} {J.f3(x)}{' WORSE' if x[2] < 0 else ' better' if x[1] > 0 else ''}" for k in o for x in [J.boot(a[k] - b[k], log)]))
