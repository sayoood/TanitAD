"""K5 diagnostic (MM 2026-12-04): how the dev-box 4060 sample fan differs from the banked pod fan -- distribution, not just the max."""
import json
import sys

import numpy as np

a = np.load(sys.argv[1])  # dev box sample fan
b = np.load(sys.argv[2])  # banked pod fan
ta = [str(t) for t in a["token"]]
tb = {str(t): i for i, t in enumerate(b["token"])}
ia = np.array([i for i, t in enumerate(ta) if t in tb])
ib = np.array([tb[ta[i]] for i in ia])
out = {"n": int(len(ia))}
for key in ("anchor_traj", "traj"):
    x, y = a[key][ia].astype(np.float64), b[key][ib].astype(np.float64)
    out[key + "_shape"] = list(x.shape)
    ep = np.linalg.norm(x[..., -1, :2] - y[..., -1, :2], axis=-1)  # tokens x candidates (or tokens for traj)
    ep = ep.reshape(len(ia), -1)
    out[key] = {
        "frac_cand_endpoint_gt_1cm": float(np.mean(ep > 0.01)),
        "frac_cand_endpoint_gt_10cm": float(np.mean(ep > 0.10)),
        "frac_cand_endpoint_gt_1m": float(np.mean(ep > 1.0)),
        "frac_tokens_any_cand_gt_1cm": float(np.mean((ep > 0.01).any(1))),
        "frac_tokens_any_cand_gt_1m": float(np.mean((ep > 1.0).any(1))),
        "median_cand_endpoint_m": float(np.median(ep)),
        "p99_cand_endpoint_m": float(np.quantile(ep, 0.99)),
        "max_m": float(ep.max()),
        "bit_equal_tokens": int(sum(np.array_equal(x[k], y[k]) for k in range(len(ia)))),
    }
for key in ("refined_logits", "anchor_logits", "sel_score"):
    x, y = a[key][ia].astype(np.float64), b[key][ib].astype(np.float64)
    d = np.abs(x - y)
    out[key] = {"median_abs": float(np.median(d)), "p99_abs": float(np.quantile(d, 0.99)), "max_abs": float(d.max())}
rk_a, rk_b = a["reach_keep"][ia], b["reach_keep"][ib]
out["reach_keep_cand_agree"] = float(np.mean(rk_a == rk_b))
out["sel_idx_agree"] = float(np.mean(a["sel_idx"][ia] == b["sel_idx"][ib]))
# is the anchor SET the same but re-ordered? (sorted anchor endpoints per token)
x, y = a["anchor_traj"][ia][:, :, -1, :2].astype(np.float64), b["anchor_traj"][ib][:, :, -1, :2].astype(np.float64)
same_set = 0
for k in range(len(ia)):
    sx = x[k][np.lexsort((x[k][:, 1], x[k][:, 0]))]
    sy = y[k][np.lexsort((y[k][:, 1], y[k][:, 0]))]
    same_set += int(np.allclose(sx, sy, atol=0.01))
out["tokens_anchor_endpoint_set_equal_1cm_any_order"] = same_set
print(json.dumps(out, indent=1))
