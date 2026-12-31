#!/usr/bin/env python3
"""Independent recomputation of the bars of PREREG_HACT_VIEW.md from the raw files: plain loops, own scaling, own PDMS, own bootstrap; imports nothing of the project.
usage: indep_view.py WORK_DIR READ_VIEW.json"""
import json
import math
import sys

import numpy as np

W, READ = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))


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


def score(run, s, what="res", tag=None):
    P = np.load(f"{W}/pack_{s}.npz")
    r = None if run is None else np.load(f"{W}/infer/{run}_{tag or s}.npz")[what]
    n = len(P["token"]) if r is None else len(r)
    t, k = P["terms"][:n], P["key"][:n]
    p = picks(k, r)
    room = [max(pdms(t[i, j]) for j in range(149) if math.isfinite(k[i, j])) for i in range(n)] if tag else None
    return np.array([[pdms(t[i, j])] + [100.0 * float(t[i, j, q]) for q in (0, 1, 2, 4)] for i, j in enumerate(p)]), [str(x) for x in P["log"][:n]], room


def boot(d, logs, B=20000):
    u = sorted(set(logs))
    ix = {l: k for k, l in enumerate(u)}
    s, n = np.zeros(len(u)), np.zeros(len(u))
    for x, l in zip(d, logs):
        s[ix[l]] += x
        n[ix[l]] += 1
    w = np.random.default_rng(987654321).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    m = (w @ s) / (w @ n)
    return float(np.mean(d)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def r1(run):
    a, b = score(run, "r1s0"), score(run, "r1s1")
    return (a[0] + b[0]) / 2, a[1]


two = lambda f: (f(0) + f(1)) / 2
base1, l1 = r1(None)
V1 = two(lambda t: r1(f"V{t}")[0])
V2, B2 = two(lambda t: score(f"V{t}", "r2")[0]), two(lambda t: score(f"B{t}", "r2")[0])
co, l2 = two(lambda t: score(f"V{t}", "r2", "res_coarse")[0]), score(None, "r2")[1]
rows, worst = [], 0.0
names = ("PDMS", "NC", "DAC", "TTC", "EP")
jobs = [("V - B, R2", V2 - B2, l2, READ["bar1_V_minus_B_R2"], range(5)), ("V - planner, R1", V1 - base1, l1, READ["bar2_V_minus_base_R1"], range(5)),
        ("detail removed - V, R2", co - V2, l2, {"PDMS": READ["controls"]["K7_detail_removed_minus_V_R2"]}, range(1))]
for title, d, l, ref, ks in jobs:
    for k in ks:
        m, lo, hi = boot(d[:, k], l)
        q = ref[names[k]]
        worst = max(worst, abs(m - q["delta"]))
        rows.append({"read": title, "score": names[k], "delta": round(m, 4), "lo": round(lo, 3), "hi": round(hi, 3), "reader": [q["delta"], q["lo"], q["hi"]], "same_verdict": (lo > 0) == (q["lo"] > 0) and (hi < 0) == (q["hi"] < 0)})
tr = {}
for r in ("V0", "V1", "B0"):
    a, _, best = score(r, "train", tag="train6000")
    P = np.load(f"{W}/pack_train.npz")
    b = np.array([pdms(P["terms"][i, P["pick"][i]]) for i in range(len(a))])
    tr[r] = round(float((a[:, 0] - b).mean() / (np.array(best) - b).mean()), 4)
    worst = max(worst, abs(tr[r] - READ["training_scenes"][r]["share"]))
print(json.dumps({"rows": rows, "training_share": tr, "largest_difference_of_means": worst, "means_agree": worst < 1e-3, "all_verdicts_agree": all(r["same_verdict"] for r in rows)}, indent=1))
