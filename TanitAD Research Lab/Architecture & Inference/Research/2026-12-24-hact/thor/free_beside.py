"""r1_beside.py: the gain of Tp0 against its twin on R1 at the chosen prices, and at equal prices (R1 is the set the prices were chosen on). Beside the card, no mark. Processor only."""
import os, sys, json
sys.path.insert(0, "/home/nvidia/hact/free"); import free_judge as J, numpy as np
P = J.pack("r1s0"); S = J.scored("r1s0", P); log = P["log"].astype(str); C = json.load(open(J.O + "choice.json"))["price"]; Z = {}
v = lambda k: J.pdms(S[k][0])
for f in "PB":
    a, b, c = (f"{r}|{f}|{C[r][f]:g}" for r in ("Tp0", "Tf0", "Tf1"))
    print(f"R1, {f} at the chosen prices: Tp0-Tf0", J.f3(J.boot(v(a) - v(b), log)), " Tf1-Tf0", J.f3(J.boot(v(c) - v(b), log)))
    for i, t in enumerate(J.TERMS): print("    ", t, J.f3(J.boot(100 * (S[a][0][:, i] - S[b][0][:, i]), log)))
    print("   equal prices, Tp0-Tf0:", "; ".join(f"{p:g} {J.f3(J.boot(v(f'Tp0|{f}|{p:g}') - v(f'Tf0|{f}|{p:g}'), log))}" for p in J.PRICES))
    print("   equal prices, Tf1-Tf0:", "; ".join(f"{p:g} {J.f3(J.boot(v(f'Tf1|{f}|{p:g}') - v(f'Tf0|{f}|{p:g}'), log))}" for p in J.PRICES))
D = J.pack("d"); SD = J.scored("d", D); ld = D["log"].astype(str); w = lambda k: J.pdms(SD[k][0])
for f in "PB":
    print(f"D, {f}: Tp0 minus the mean of the twin's two seeds", J.f3(J.boot(w(f"Tp0|{f}") - (w(f"Tf0|{f}") + w(f"Tf1|{f}")) / 2, ld)), " minus Tf1", J.f3(J.boot(w(f"Tp0|{f}") - w(f"Tf1|{f}"), ld)))
print("D, Tp0: B minus P", J.f3(J.boot(w("Tp0|B") - w("Tp0|P"), ld)))
for k in ("Tp0|P", "Tp0|B", "Tf0|P", "Tf0|B"): print("D terms", k, [round(100 * float(x), 2) for x in SD[k][0].mean(0)], "PDMS", round(float(w(k).mean()), 2), "score 0:", round(100 * float((w(k) == 0).mean()), 2), "direction", round(100 * float(SD[k][1].mean()), 2), "R1", round(float(v(k + f"|{C[k[:3]][k[-1]]:g}").mean()), 2))
A = J.adopted("Tf0", "d", D); print("D terms Tf0|A", [round(100 * float(x), 2) for x in A[0].mean(0)], round(float(J.pdms(A[0]).mean()), 2), "score 0:", round(100 * float((J.pdms(A[0]) == 0).mean()), 2), "direction", round(100 * float(A[1].mean()), 2))
