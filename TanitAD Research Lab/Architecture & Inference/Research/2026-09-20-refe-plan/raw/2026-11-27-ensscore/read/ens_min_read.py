#!/usr/bin/env python3
"""ENS-MIN judged read on the harness CSV (AMENDMENT_2_ENSMIN.md 98e7ca3f §3, §5, §6: CTRL-SET, CTRL-TH; bars P1, P2, G; R from ENS-MINr when it exists).
Mechanics only. Estimator = p5c_read.Boot (paired log-cluster bootstrap, 10,000 draws, seed 20260927, 95 % percentile, full_set means).
  python ens_min_read.py --p5c <eval/p5c dir> --out <json>
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "E:/Projects/TanitAD-artifacts/ensscore/read")
import ens_min as EM  # noqa: E402  (paths, read_csv, COLS, table path)

CSV_M = f"{EM.DATA}/score/refe_stage2_ensmin_ens1/refe_stage2_ensmin_ens1.csv"
P2 = 0.2316


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5c", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.p5c)
    import p5c_read as R
    cm, c1 = EM.read_csv(CSV_M), EM.read_csv(EM.CSV_C1)
    rows = sum(1 for _ in open(CSV_M, encoding="utf-8"))
    k = np.load("E:/Projects/TanitAD-artifacts/ensscore/read/ensmin_ens1/k_min_ENS1.npz")
    tok, kmin = [str(t) for t in k["token"]], k["k_min"]
    T = {}
    for s in (0, 1):
        for line in open(EM.TBL % s, encoding="utf-8"):
            j = json.loads(line)
            T[j["token"]] = {"log": j["log"], "tr": j["tr"]}
    C = {"CTRL-SET": {"pass": rows == 12148 and set(cm) == set(c1) == set(tok) and len(cm) == 12146, "csv_lines": rows, "n": len(cm)}}
    th = max(abs(T[t]["tr"][m][kmin[i]] - cm[t][m]) for i, t in enumerate(tok) for m in EM.COLS)
    C["CTRL-TH"] = {"pass": th <= 1e-6, "max_abs_harness_vs_table_at_k_min": th}
    pre = json.load(open("E:/Projects/TanitAD-artifacts/ensscore/read/ensmin_ens1/ens_min_ENS1.json", encoding="utf-8"))
    C.update({kk: {"pass": vv["pass"], "from": "ens_min_ENS1.json"} for kk, vv in pre["controls"].items()})
    bt = R.Boot([T[t]["log"] for t in tok])
    v = lambda d, m: np.array([d[t][m] * 100.0 for t in tok])  # noqa: E731
    d = {m: bt.ci(v(cm, m) - v(c1, m)) for m in EM.COLS}
    lvl = bt.ci(v(cm, "pdms"))
    adv = [m for m in ("nc", "dac", "ttc", "ep", "c") if d[m]["hi"] < 0]
    bars = {"P1": d["pdms"]["lo"] > 0, "P2": d["pdms"]["point"] >= P2, "G": not adv, "G_separated_adverse": adv, "R": "PENDING (ENS1r not run)"}
    valid = all(c["pass"] for c in C.values())
    if not valid:
        outcome = "INVALID (numbers descriptive): " + ",".join(kk for kk, c in C.items() if not c["pass"])
    elif d["pdms"]["hi"] < 0 or adv:
        outcome = "ADVERSE" + (f" (separated-adverse: {', '.join(m.upper() for m in adv)})" if adv else "")
    elif d["pdms"]["lo"] <= 0:
        outcome = "NULL"
    elif bars["P2"]:
        outcome = "PENDING R (P1, P2, G hold; ADOPT needs ENS-MINr)"
    else:
        outcome = "SEPARATED-SMALL (P2 fails)"
    out = {"amendment": "AMENDMENT_2_ENSMIN.md 98e7ca3f", "tier": "T1 NAVSIM v1.1 LQR-tracked, pinned harness (stage2_sft.py)",
           "n_tokens": len(tok), "n_logs": bt.L, "estimator": "paired log-cluster bootstrap 10,000 draws seed 20260927 95 % percentile full_set means",
           "level_pdms": lvl, "delta_vs_C1": d, "bars": bars, "controls": C, "outcome": outcome, "goal_status": "BELOW GOAL" if lvl["point"] < 94.55 else "AT/ABOVE GOAL"}
    json.dump(out, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    f = lambda c: f"{c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"  # noqa: E731
    print("ZZENSMIN_READ", outcome, f"ENS-MIN {lvl['point']:.4f} [{lvl['lo']:.4f}, {lvl['hi']:.4f}] d_vs_C1 {f(d['pdms'])}",
          " ".join(f"{m.upper()} {f(d[m])}" for m in ("nc", "dac", "ttc", "ep", "c", "ddc")),
          "controls " + ",".join(f"{kk}={'PASS' if c['pass'] else 'FAIL'}" for kk, c in C.items()))


if __name__ == "__main__":
    main()
