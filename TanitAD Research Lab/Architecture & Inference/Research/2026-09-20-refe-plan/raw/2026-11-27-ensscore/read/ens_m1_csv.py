#!/usr/bin/env python3
"""ENS-SCORE (PREREG_ENSSCORE.md 7423cf9d) early M1/M2/G from the harness CSVs (MM, 2026-12-01).

Mechanics only, and a SUBSET of the card's read (ens_read.py does the whole of it): the card's estimator
(p5c_read.Boot: paired log-cluster bootstrap, 10,000 draws, seed 20260927, 95 % percentile, full_set means) applied to
the pinned harness's per-token tracked rows. Logs come from the C1r read's pass1 rows (token -> log), and the C1 rows
there must equal the C1 CSV (printed as CTRL-CSV-C1). No bar is evaluated here that needs ENS1r (R).
  python ens_m1_csv.py <p5c dir> <arm csv> <comparator csv> <rows glob with log> <comparator name in rows> <out json>
"""
import csv
import glob
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import p5c_read as R  # noqa: E402

COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress",
        "ttc": "time_to_collision_within_bound", "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}


def read_csv(p):
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["token"] == "average":
                continue
            assert r["valid"] == "True", r["token"]
            out[r["token"]] = {k: float(r[c]) for k, c in COLS.items()}
    return out


A, Cm = read_csv(sys.argv[2]), read_csv(sys.argv[3])
log, ref_rows = {}, {}
for p in sorted(glob.glob(sys.argv[4])):
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        log[j["token"]] = j["log"]
        ref_rows[j["token"]] = j["arms"][sys.argv[5]]["tracked"]
toks = sorted(A)
assert set(A) == set(Cm) == set(log), (len(A), len(Cm), len(log))
mx = max(abs(ref_rows[t][m] - Cm[t][m]) for t in toks for m in COLS)
bt = R.Boot([log[t] for t in toks])
v = lambda d, m: np.array([d[t][m] * 100.0 for t in toks])  # noqa: E731
res = {"card": "PREREG_ENSSCORE.md 7423cf9d", "subset": "M1, M2 and bars P1, P2, G only (R needs ENS1r)",
       "tier": "T1 NAVSIM v1.1 LQR-tracked, pinned harness CSV", "n_tokens": len(toks), "n_logs": bt.L,
       "estimator": "paired log-cluster bootstrap 10,000 draws seed 20260927 95 % percentile full_set means",
       "CTRL-CSV-C1_max_abs_diff_rows_vs_csv": mx,
       "level_arm": {m: bt.ci(v(A, m)) for m in COLS}, "level_comparator": {m: bt.ci(v(Cm, m)) for m in COLS},
       "delta": {m: bt.ci(v(A, m) - v(Cm, m)) for m in COLS}}
d = res["delta"]
res["bars"] = {"P1_CIlo_gt_0": d["pdms"]["lo"] > 0, "P2_point_ge_0.2316": d["pdms"]["point"] >= 0.2316,
               "G_no_separated_adverse": [m for m in ("nc", "dac", "ttc", "ep", "c") if d[m]["hi"] < 0] == [],
               "G_separated_adverse": [m for m in ("nc", "dac", "ttc", "ep", "c") if d[m]["hi"] < 0],
               "CI_contains_0": d["pdms"]["lo"] <= 0 <= d["pdms"]["hi"], "ADVERSE_CIhi_lt_0": d["pdms"]["hi"] < 0}
res["switched_tokens_pdms_differs"] = int(sum(abs(A[t]["pdms"] - Cm[t]["pdms"]) > 1e-12 for t in toks))
json.dump(res, open(sys.argv[6], "w", encoding="utf-8", newline="\n"), indent=1)
f = lambda c: f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"  # noqa: E731
print(f"n {len(toks)} logs {bt.L}  CTRL-CSV-C1 max|rows-csv| {mx:.3g}")
print("level arm PDMS %.4f [%.4f, %.4f]  comparator %.4f" % (res["level_arm"]["pdms"]["point"], res["level_arm"]["pdms"]["lo"],
                                                             res["level_arm"]["pdms"]["hi"], res["level_comparator"]["pdms"]["point"]))
for m in ("pdms", "nc", "dac", "ttc", "ep", "c", "ddc"):
    print(f"  d {m.upper():5s} {f(d[m])}")
print("bars", json.dumps(res["bars"]), "tokens whose PDMS differs", res["switched_tokens_pdms_differs"])
