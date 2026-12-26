"""Known values for L7-NS-4 controls on the train bank (descriptive; no fit): uniform-random pick within top-K by
sel_score, per-term oracle-within-top-K gaps, and the fraction of tokens whose top-K holds a candidate at the fan oracle."""
import json
import os
import sys

import numpy as np

FAN, SCD, OUT = sys.argv[1:4]
f = np.load(FAN, allow_pickle=False)
tok = f["token"].astype(str)
sel = f["sel_idx"].astype(int)
ss = f["sel_score"].astype(np.float64)
n, c = ss.shape
sub = {k: np.empty((n, c)) for k in ("nc", "dac", "ep", "ttc", "c", "pdms")}
for i, t in enumerate(tok):
    z = np.load(os.path.join(SCD, t + ".npz"), allow_pickle=False)
    for k in sub:
        sub[k][i] = z[k]
ar = np.arange(n)
pd = sub["pdms"]
own = pd[ar, sel]
orc = pd.max(1)
rank = np.argsort(-ss, axis=1, kind="stable")
r = {"n_tokens": int(n), "note": "unmasked (bank lacks ceil_keep / r8_emit_keep); x100"}
for K in (8, 16, 32, 149):
    idx = rank[:, :K]
    vals = pd[ar[:, None], idx]
    oi = idx[ar, vals.argmax(1)]
    d = {"random_in_topK_minus_own": float((vals.mean(1) - own).mean() * 100),
         "oracle_in_topK_minus_own": float((vals.max(1) - own).mean() * 100),
         "topK_holds_fan_oracle_value_frac": float((vals.max(1) >= orc - 1e-9).mean())}
    for k in ("nc", "dac", "ttc", "c", "ep"):
        d[f"gap_{k}_oracleK_minus_own"] = float((sub[k][ar, oi] - sub[k][ar, sel]).mean() * 100)
    r[f"K{K}"] = d
json.dump(r, open(OUT, "w"), indent=1)
print(json.dumps(r, indent=1))
