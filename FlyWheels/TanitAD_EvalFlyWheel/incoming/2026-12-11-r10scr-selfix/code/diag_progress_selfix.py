"""R10-SCR-SELFIX read, CPU only: the length of the SELECTED 4 s plan per token for the arm's read (X = veto `sv` | ep_geom `sp`), the attribution read (`attr`: the same checkpoint ranked by
`blended`, banked) and A1X-C, on the same navtest tokens, one inference seed per call. Same measure as `2026-12-10-r10scr-attr/code/diag_progress_attr.py` (path length of `poses[:, :, :2]`
from the origin). Beside the verdict, decides nothing: does the arm restore the progress the heads' choices gave up (attr mean 20.13 m vs the heads' 17.40 m, under-1 m plans 1.4 % vs 4.7 %)?
It also carries the control `switch_reached_the_roll` (PREREG_R10SCR_SELFIX sec. 4 (2)): X and attr are the same checkpoint at the same inference seed, so a switch that never reached the
roll leaves the two seams equal on every token; the control needs max |pose diff| > 1e-3 on at least ONE token.
Usage: python -I diag_progress_selfix.py <x_seam.npz> <attr_seam.npz> <a1xc_seam.npz> <out.json>
"""
import json
import sys

import numpy as np


def load(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def path_len(z):
    p = z["poses"][:, :, :2].astype(np.float64)
    seg = np.diff(np.concatenate([np.zeros((p.shape[0], 1, 2)), p], axis=1), axis=1)
    return np.linalg.norm(seg, axis=2).sum(1), p


def summarise(x, attr, a1xc):
    z = {"x": x, "attr": attr, "a1xc": a1xc}
    toks = x["token"]
    for k, v in z.items():
        if not (v["token"] == toks).all():
            raise SystemExit(f"token order of {k} differs from x's")
    L, out = {}, {}
    for k, v in z.items():
        L[k], p = path_len(v)
        out[k] = {"path_len_mean_m": float(L[k].mean()), "path_len_median_m": float(np.median(L[k])), "final_x_mean_m": float(p[:, -1, 0].mean()), "frac_path_lt_1m": float((L[k] < 1.0).mean())}

    def pair(a, b):
        d = L[a] - L[b]
        return {"path_len_delta_mean_m": float(d.mean()), "frac_a_shorter_by_gt_0p5m": float((d < -0.5).mean()), "frac_a_longer_by_gt_0p5m": float((d > 0.5).mean()), "n": int(len(d))}
    out["paired"] = {"x_minus_attr": pair("x", "attr"), "x_minus_a1xc": pair("x", "a1xc"), "attr_minus_a1xc": pair("attr", "a1xc")}
    dmax = np.abs(x["poses"].astype(np.float64) - attr["poses"].astype(np.float64)).reshape(len(toks), -1).max(1)
    out["reach_roll"] = {"n_tokens_x_ne_attr_gt_1e-3": int((dmax > 1e-3).sum()), "frac_tokens_x_ne_attr_gt_1e-3": float((dmax > 1e-3).mean()), "max_abs_pose_diff": float(dmax.max()), "n": int(len(dmax))}
    return out


if __name__ == "__main__":
    a, h, c, o = sys.argv[1:5]
    res = summarise(load(a), load(h), load(c))
    json.dump(res, open(o, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["paired"]))
