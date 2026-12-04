"""Descriptive label/headroom statistics on the L7-NS-2 train bank (design input for L7-NS-4; no fit, no outcome).

Reads the bank fan npz (NOT q) and the per-token score npz files. Prints JSON.
"""
import glob
import json
import os
import sys

import numpy as np

FAN = sys.argv[1]
SCD = sys.argv[2]
OUT = sys.argv[3]

f = np.load(FAN, allow_pickle=False)
keys = list(f.keys())
tok = f["token"].astype(str)
sel = f["sel_idx"].astype(int)
ss = f["sel_score"].astype(np.float64) if "sel_score" in keys else None
rk = f["reach_keep"].astype(bool) if "reach_keep" in keys else None
at = f["anchor_traj"].astype(np.float64)
n, c = at.shape[:2]

sub = {k: np.full((n, c), np.nan) for k in ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")}
score_keys = None
for i, t in enumerate(tok):
    z = np.load(os.path.join(SCD, t + ".npz"), allow_pickle=False)
    if score_keys is None:
        score_keys = {k: list(z[k].shape) for k in z.keys()}
    for k in sub:
        if k in z.keys():
            sub[k][i] = z[k].astype(np.float64)

pd = sub["pdms"]
form = sub["nc"] * sub["dac"] * (5 * sub["ttc"] + 2 * sub["c"] + 5 * sub["ep"]) / 12.0
form_ddc = form * sub["ddc"]
r = {"fan_keys": keys, "score_keys": score_keys, "n_tokens": int(n), "n_cand": int(c),
     "formula_v1_maxabs": float(np.nanmax(np.abs(pd - form))),
     "formula_v1_x_ddc_maxabs": float(np.nanmax(np.abs(pd - form_ddc)))}
ar = np.arange(n)
own = pd[ar, sel]
orc = pd.max(1)
r["own_x100"] = float(own.mean() * 100)
r["oracle_x100"] = float(orc.mean() * 100)
r["H_x100"] = float((orc - own).mean() * 100)
r["own_at_oracle_value_frac"] = float((own >= orc - 1e-9).mean())
# value sets
for k in ("nc", "dac", "ttc", "c", "ddc"):
    r[f"values_{k}"] = sorted({round(float(v), 3) for v in np.unique(sub[k][np.isfinite(sub[k])])})[:10]
# base rates per candidate (all; and reach survivors)
def rates(mask):
    o = {}
    for k in ("nc", "dac", "ttc", "c", "ddc"):
        v = sub[k][mask]
        o[f"P({k}<1)"] = float((v < 1).mean())
    o["mean_ep"] = float(sub["ep"][mask].mean())
    o["mean_pdms"] = float(pd[mask].mean())
    o["n"] = int(mask.sum())
    return o
allm = np.ones((n, c), bool)
r["cand_rates_all"] = rates(allm)
if rk is not None:
    r["cand_rates_reach_keep"] = rates(rk)
    r["reach_keep_mean_survivors"] = float(rk.sum(1).mean())
    orc_k = np.where(rk, pd, -1).max(1)
    r["oracle_within_reach_keep_x100"] = float(orc_k.mean() * 100)
    r["own_in_reach_keep_frac"] = float(rk[ar, sel].mean())
# own-pick failure rates and per-term gap
for k in ("nc", "dac", "ttc", "c", "ddc"):
    r[f"own_P({k}<1)"] = float((sub[k][ar, sel] < 1).mean())
    r[f"tok_any_cand_{k}_fail_frac"] = float((sub[k] < 1).any(1).mean())
    r[f"tok_any_cand_{k}_pass_frac"] = float((sub[k] >= 1).any(1).mean())
oi = pd.argmax(1)
for k in ("nc", "dac", "ttc", "c", "ep", "ddc"):
    r[f"gap_{k}_x100(oracle-own)"] = float((sub[k][ar, oi] - sub[k][ar, sel]).mean() * 100)
# top-K by sel_score
if ss is not None:
    rank = np.argsort(-ss, axis=1, kind="stable")
    topk = {}
    for K in (1, 2, 4, 8, 16, 32, 64, 149):
        idx = rank[:, :K]
        o = pd[ar[:, None], idx].max(1)
        topk[str(K)] = round(float((o - own).mean() * 100), 3)
    r["H_within_topK_by_sel_score_x100"] = topk
    r["sel_argmax_equals_sel_idx_frac"] = float((ss.argmax(1) == sel).mean())
    # within-token Spearman sel_score vs pdms
    def spear(a, b):
        out = []
        for i in range(n):
            x, y = a[i], b[i]
            if np.std(y) < 1e-12 or np.std(x) < 1e-12:
                continue
            rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
            out.append(np.corrcoef(rx, ry)[0, 1])
        return float(np.mean(out)), len(out)
    r["spearman_sel_score_pdms"] = spear(ss, pd)
    seg = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, c, 1, 2)), at], 2), axis=2), axis=-1).sum(-1)
    r["spearman_pathlen_ep"] = spear(seg, sub["ep"])
    r["spearman_sel_score_ep"] = spear(ss, sub["ep"])
# regret decomposition (REFe D-REFE-HEADATTR-1 form): tokens where own pick is gated (nc*dac<1) vs not
gated = (sub["nc"][ar, sel] * sub["dac"][ar, sel]) < 1
r["own_gated_frac"] = float(gated.mean())
r["regret_from_gated_tokens_x100"] = float(((orc - own) * gated).mean() * 100)
r["regret_from_ungated_tokens_x100"] = float(((orc - own) * ~gated).mean() * 100)
json.dump(r, open(OUT, "w"), indent=1)
print(json.dumps(r, indent=1))
