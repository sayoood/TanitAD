"""indep_nav.py -- recompute the navtest verdict of nt-r10rl-veto-s0 with separate code: csv module + numpy, own bootstrap (5,000 draws, another random stream); imports nothing of the reader."""
import csv
import gzip
import json
import re
import sys

import numpy as np

TR, INP, VER = sys.argv[1:4]
COL = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "TTC": "time_to_collision_within_bound", "EP": "ego_progress", "C": "comfort", "PDMS": "score"}
doc = json.load(gzip.open(INP, "rt", encoding="utf-8"))["tokens"]
tok = sorted(doc)
log = np.array([doc[t]["log_name"] for t in tok])
drv = np.array([re.match(r"(\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}_veh-\d+)", x).group(1) for x in log])


def load(p):
    r = {x["token"]: x for x in csv.DictReader(open(p, encoding="utf-8")) if x["token"] in doc}
    assert len(r) == len(tok) == 12146
    a = {k: np.array([float(r[t][c]) for t in tok]) * 100 for k, c in COL.items()}
    f = a["NC"] * a["DAC"] / 1e4 * (5 * a["TTC"] + 5 * a["EP"] + 2 * a["C"]) / 12
    print("  score = NC x DAC x (5 TTC + 5 EP + 2 C) / 12: max abs difference", float(np.abs(f - a["PDMS"]).max()))
    return a


def boot(d, cl, seed, n=5000):
    u, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv)
    g = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    m = s[g].sum(1) / c[g].sum(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), len(u)


arm = {s: load(f"{TR}/r10rlv_s0/navtest/rrv/scores_navtest/r8nt_rrv_{s}/r8nt_rrv_{s}.csv") for s in ("R8_LEGAL", "R8_LEGAL_s1")}
ctl = {s: load(f"{TR}/a1xc/navtest/xc/scores_navtest/r8nt_xc_{s}/r8nt_xc_{s}.csv") for s in ("R8_LEGAL", "R8_LEGAL_s1")}
v = json.load(open(VER, encoding="utf-8"))
worst, dm = 0.0, []
for i, s in enumerate(("R8_LEGAL", "R8_LEGAL_s1")):
    for k in ("PDMS", "NC", "DAC", "TTC", "EP", "C"):
        d = arm[s][k] - ctl[s][k]
        a, b, nl = boot(d, log, 101 + i)
        e, f, nd = boot(d, drv, 201 + i)
        line = f"s{i} {k:5s} {ctl[s][k].mean():8.4f} -> {arm[s][k].mean():8.4f}  delta {d.mean():+.4f}  log [{a:+.3f}, {b:+.3f}] ({nl})  drive [{e:+.3f}, {f:+.3f}] ({nd})  better {int((d > 1e-9).sum())} worse {int((d < -1e-9).sum())}"
        r = v["paired_all_tokens"].get(k, {}).get(f"s{i}")
        if r:
            worst = max(worst, abs(r["delta_x100"] - d.mean()))
            line += f"  | reader {r['delta_x100']:+.4f} log [{r['log']['lo']:+.3f}, {r['log']['hi']:+.3f}]"
        print(line)
    dm.append((arm[s]["PDMS"] - ctl[s]["PDMS"]))
m = (dm[0] + dm[1]) / 2
a, b, _ = boot(m, log, 301)
e, f, _ = boot(m, drv, 302)
print(f"seed mean delta {m.mean():+.4f}  log [{a:+.3f}, {b:+.3f}]  drive [{e:+.3f}, {f:+.3f}]")
print("F_inf", abs(ctl["R8_LEGAL"]["PDMS"].mean() - ctl["R8_LEGAL_s1"]["PDMS"].mean()))
print("max abs difference to the reader's point estimates", worst, "ZZINDEP_OK" if worst < 1e-3 else "ZZINDEP_DIFFERS")
