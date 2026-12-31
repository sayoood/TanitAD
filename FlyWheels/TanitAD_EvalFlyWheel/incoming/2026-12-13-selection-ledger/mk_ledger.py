"""Build the selection-lever ledger + the R10-SCR in-run table (MM 4a3d05, 2026-12-13). CPU only; reads the pulled metrics.jsonl."""
import hashlib
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
W = "C:/Users/Admin/r10scr_gate/rank"
OUT = f"{W}/out"
os.makedirs(OUT, exist_ok=True)
raw = open(f"{W}/scr_metrics.jsonl", "rb").read()
rows = [json.loads(l) for l in raw.decode("utf-8").splitlines()]
tr = [r for r in rows if r.get("r10_pick_pdms") is not None]
rng = np.random.default_rng(0)


def cell(rs):
    p, o, m = (100 * np.array([r[k] for r in rs]) for k in ("r10_pick_pdms", "r10_oracle_pdms", "r10_mean_pdms"))
    b = rng.integers(0, len(rs), (2000, len(rs)))
    lo, hi = np.percentile(p[b].mean(1), [2.5, 97.5])
    return {"n_rows": len(rs), "pick": round(float(p.mean()), 2), "pick_ci_rows": [round(float(lo), 2), round(float(hi), 2)], "oracle": round(float(o.mean()), 2),
            "fan_mean": round(float(m.mean()), 2), "regret": round(float((o - p).mean()), 2), "bce_ep": round(float(np.mean([r["r10_bce_ep"] for r in rs])), 4)}


edges = [12500, 14060, 15620, 17180, 18740, 20300, 21860, 24957]
res = {"what": "R10-SCR trainer log: the TRUE PDMS of the scorer's own pick over the survivors, on TRAINING tokens and the TRAINING-forward fan, one batch of 16 per logged row. "
               "In-sample, never a navtest number. Interval = bootstrap over logged rows (2,000 draws), it says nothing about another training run.",
       "source": "Thor nt/runs/nt-r10scr-s0/metrics.jsonl", "source_sha256": hashlib.sha256(raw).hexdigest(), "n_rows": len(tr),
       "bins": {f"{a}-{b - 1}": cell([r for r in tr if a <= r["step"] < b]) for a, b in zip(edges, edges[1:])},
       "second_half": cell([r for r in tr if r["step"] >= 18740])}
json.dump(res, open(f"{OUT}/R10SCR_INRUN_PICK.json", "w", encoding="utf-8", newline="\n"), indent=1)
for k, v in res["bins"].items():
    print(k, v)
print("second half", res["second_half"])
