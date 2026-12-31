"""cost.py -- post-hoc, descriptive: the progress cost of nt-r10rl-veto-s0 on navtest with log-cluster intervals (own bootstrap, 5,000 draws)."""
import csv
import gzip
import json
import sys

import numpy as np

TR, INP = sys.argv[1:3]
doc = json.load(gzip.open(INP, "rt", encoding="utf-8"))["tokens"]
tok = sorted(doc)
u, inv = np.unique([doc[t]["log_name"] for t in tok], return_inverse=True)
C = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "TTC": "time_to_collision_within_bound", "EP": "ego_progress", "PDMS": "score"}


def load(p):
    r = {x["token"]: x for x in csv.DictReader(open(p, encoding="utf-8")) if x["token"] in doc}
    return {k: np.array([float(r[t][c]) for t in tok]) * 100 for k, c in C.items()}


def ci(d, m):
    s, c = np.bincount(inv, d * m, len(u)), np.bincount(inv, m.astype(float), len(u))
    g = np.random.default_rng(7).integers(0, len(u), (5000, len(u)))
    x = s[g].sum(1) / c[g].sum(1)
    return f"{(d * m).sum() / m.sum():+.3f} [{np.quantile(x, .025):+.3f}, {np.quantile(x, .975):+.3f}] n {int(m.sum())}"


for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    a, c = load(f"{TR}/r10rlv_s0/navtest/rrv/scores_navtest/r8nt_rrv_{s}/r8nt_rrv_{s}.csv"), load(f"{TR}/a1xc/navtest/xc/scores_navtest/r8nt_xc_{s}/r8nt_xc_{s}.csv")
    A, B = a["NC"] * a["DAC"] > 0, c["NC"] * c["DAC"] > 0
    al = np.ones(len(tok), bool)
    print(s)
    print("  EP where both pass NC and DAC      ", ci(a["EP"] - c["EP"], A & B))
    print("  PDMS where both pass NC and DAC    ", ci(a["PDMS"] - c["PDMS"], A & B))
    print("  share of scenes scored 0, in points", ci(100.0 * (a["PDMS"] == 0) - 100.0 * (c["PDMS"] == 0), al), int((c["PDMS"] == 0).sum()), "->", int((a["PDMS"] == 0).sum()))
    print("  newly failed", int(((a["PDMS"] == 0) & (c["PDMS"] > 0)).sum()), "| newly fixed", int(((a["PDMS"] > 0) & (c["PDMS"] == 0)).sum()))
