#!/usr/bin/env python3
"""Independent recomputation of the card's bars from the raw files: plain loops, own scaling, own PDMS, own bootstrap; imports nothing of the project.
usage: indep_check.py WORK_DIR READ.json"""
import json
import math
import sys

import numpy as np

W, READ = sys.argv[1], json.load(open(sys.argv[2]))


def pdms(t):                                       # t = NC, DAC, TTC, C, EP
    return 100.0 * float(t[0]) * float(t[1]) * (5.0 * float(t[4]) + 5.0 * float(t[2]) + 2.0 * float(t[3])) / 12.0


def picks(key, res):
    out = []
    for i in range(len(key)):
        kept = [j for j in range(149) if math.isfinite(key[i, j])]
        v = [float(key[i, j]) for j in kept]
        mu = math.fsum(v) / len(v)
        sd = math.sqrt(math.fsum((x - mu) ** 2 for x in v) / (len(v) - 1))
        best, arg = -math.inf, None
        for j, x in zip(kept, v):
            s = (x - mu) / sd + (sum(float(q) for q in res[i, j]) if res is not None else 0.0)
            if s > best:
                best, arg = s, j
        out.append(arg)
    return out


packs = {s: np.load(f"{W}/pack_{s}.npz") for s in ("r1s0", "r1s1", "r2")}


def score(run, s):
    P = packs[s]
    p = picks(P["key"], None if run is None else np.load(f"{W}/infer/{run}_{s}.npz")["res"])
    t = P["terms"]
    return np.array([[pdms(t[i, j])] + [100.0 * float(t[i, j, k]) for k in (0, 1, 2, 4)] for i, j in enumerate(p)])


def boot(d, logs, B=20000):
    """Log-cluster bootstrap by weighted sums (another random stream and more draws than the reader)."""
    u = sorted(set(logs))
    ix = {l: k for k, l in enumerate(u)}
    s, n = np.zeros(len(u)), np.zeros(len(u))
    for x, l in zip(d, logs):
        s[ix[l]] += x
        n[ix[l]] += 1
    g = np.random.default_rng(987654321)
    w = g.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    m = (w @ s) / (w @ n)
    return float(np.mean(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


r1 = {r: (score(r, "r1s0") + score(r, "r1s1")) / 2 for r in (None, "A0", "A1", "B0", "B1", "X0")}
r2 = {r: score(r, "r2") for r in ("A0", "A1", "B0", "B1")}
l1, l2 = [str(x) for x in packs["r1s0"]["log"]], [str(x) for x in packs["r2"]["log"]]
A1, B1, A2, B2 = (r1["A0"] + r1["A1"]) / 2, (r1["B0"] + r1["B1"]) / 2, (r2["A0"] + r2["A1"]) / 2, (r2["B0"] + r2["B1"]) / 2
names = ("PDMS", "NC", "DAC", "TTC", "EP")
rows, worst = [], 0.0
for title, a, b, l, ref in (("A - base, R1", A1, r1[None], l1, READ["bar1_A_minus_base_R1"]), ("A - B, R2", A2, B2, l2, READ["bar2_A_minus_B_R2"])):
    for k, n in enumerate(names):
        d, lo, hi = boot(a[:, k] - b[:, k], l)
        q = ref[n]
        worst = max(worst, abs(d - q["delta"]))
        rows.append({"read": title, "score": n, "delta": round(d, 4), "lo": round(lo, 3), "hi": round(hi, 3), "reader": [q["delta"], q["lo"], q["hi"]],
                     "same_verdict": (lo > 0) == (q["lo"] > 0) and (hi < 0) == (q["hi"] < 0)})
print(json.dumps({"rows": rows, "largest_difference_of_means": worst, "means_agree": worst < 1e-3, "all_verdicts_agree": all(r["same_verdict"] for r in rows)}, indent=1))
