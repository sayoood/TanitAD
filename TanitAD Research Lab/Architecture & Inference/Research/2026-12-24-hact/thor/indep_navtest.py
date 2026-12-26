#!/usr/bin/env python3
"""Independent recomputation of the bars of PREREG_HACT_NAVTEST.md from the raw files: plain loops, own scaling, own PDMS, own bootstrap; imports nothing of the project.
PL's scores come twice: looked up among the planner's plans, and from the devkit's own rows.
usage: indep_navtest.py WORK_DIR READ_NAVTEST.json BANKED_CSV_SEED0 BANKED_CSV_SEED1"""
import csv
import json
import math
import sys

import numpy as np

W, READ, BANKED = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3:5]
NAMES = ("PDMS", "NC", "DAC", "TTC", "EP")
COLS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress")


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


def score(run, s, what="res"):
    P = np.load(f"{W}/pack_{s}.npz")
    p = picks(P["key"], None if run is None else np.load(f"{W}/infer/{run}_{s}.npz")[what])
    t = P["terms"]
    return np.array([[pdms(t[i, j])] + [100.0 * float(t[i, j, q]) for q in (0, 1, 2, 4)] for i, j in enumerate(p)])


def devkit(path, tok):
    d = {r["token"]: [100.0 * float(r[c]) for c in COLS] for r in csv.DictReader(open(path, encoding="utf-8"))}
    return np.array([d[t] for t in tok])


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


Q = np.load(f"{W}/pack_nts0.npz")
tok, logs, sets = [str(t) for t in Q["token"]], [str(x) for x in Q["log"]], ("nts0", "nts1")
four = lambda f: sum(f(f"{t}", s) for t in (0, 1) for s in sets) / 4
base = (score(None, "nts0") + score(None, "nts1")) / 2
X = {n: four(lambda t, s: score(n + t, s)) for n in ("PL", "P", "B")}
away = four(lambda t, s: score("PL" + t, s, "res_elsewhere"))
dev = four(lambda t, s: devkit(f"{W}/official/PL{t}_{s}.csv", tok))
devbase = (devkit(BANKED[0], tok) + devkit(BANKED[1], tok)) / 2
rows, worst = [], 0.0
b = READ["beside"]
for title, d, ref, ks in (("PL - planner", X["PL"] - base, READ["bar1_PL_minus_planner"], range(5)), ("PL - planner, devkit rows", dev - devbase, READ["bar1_PL_minus_planner"], range(5)),
                          ("P - planner", X["P"] - base, b["P_minus_planner"], range(5)), ("B - planner", X["B"] - base, b["B_minus_planner"], range(5)), ("PL - P", X["PL"] - X["P"], b["PL_minus_P"], range(5)),
                          ("PL - B", X["PL"] - X["B"], b["PL_minus_B"], range(5)), ("cells of another drive - own", away - X["PL"], {"PDMS": READ["controls"]["K5_cells_of_another_drive_minus_own"]}, range(1))):
    for k in ks:
        m, lo, hi = boot(d[:, k], logs)
        q = ref[NAMES[k]]
        worst = max(worst, abs(m - q["delta"]))
        rows.append({"read": title, "score": NAMES[k], "delta": round(m, 4), "lo": round(lo, 3), "hi": round(hi, 3), "reader": [q["delta"], q["lo"], q["hi"]], "same_verdict": (lo > 0) == (q["lo"] > 0) and (hi < 0) == (q["hi"] < 0)})
print(json.dumps({"scenes": len(tok), "logs": len(set(logs)), "levels": {"planner": base.mean(0).round(4).tolist(), "planner_devkit": devbase.mean(0).round(4).tolist(), "PL": X["PL"].mean(0).round(4).tolist(), "PL_devkit": dev.mean(0).round(4).tolist(), "columns": NAMES},
                  "rows": rows, "largest_difference_of_means": worst, "means_agree": worst < 1e-3, "all_verdicts_agree": all(r["same_verdict"] for r in rows)}, indent=1))
