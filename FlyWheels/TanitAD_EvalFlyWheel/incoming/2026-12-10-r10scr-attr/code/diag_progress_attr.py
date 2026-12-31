"""R10-SCR attribution read, CPU only: the length of the SELECTED 4 s plan per token for the three reads on the same navtest tokens -- attr (R10-SCR ranked by A1X-C's key),
heads (R10-SCR ranked by its own scorer, the banked read) and A1X-C. Same measure as `2026-12-10-r10scr-read/diag_progress.py` (path length of `poses[:, :, :2]` from the origin).
The question it answers beside the verdict (deciding nothing): is the 2.71 m shortfall of the heads read still there when the rank key is A1X-C's? If the plans are as short as
the heads read's the DECODER moved the fan; if they are as long as A1X-C's the selector chose them.
Usage: python -I diag_progress_attr.py <attr_seam.npz> <heads_seam.npz> <a1xc_seam.npz> <out.json>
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


def summarise(attr, heads, a1xc):
    z = {"attr": attr, "heads": heads, "a1xc": a1xc}
    toks = attr["token"]
    for k, v in z.items():
        if not (v["token"] == toks).all():
            raise SystemExit(f"token order of {k} differs from attr's")
    L, out = {}, {}
    for k, v in z.items():
        L[k], p = path_len(v)
        out[k] = {"path_len_mean_m": float(L[k].mean()), "path_len_median_m": float(np.median(L[k])), "final_x_mean_m": float(p[:, -1, 0].mean()), "frac_path_lt_1m": float((L[k] < 1.0).mean())}
    def pair(a, b):
        d = L[a] - L[b]
        return {"path_len_delta_mean_m": float(d.mean()), "frac_a_shorter_by_gt_0p5m": float((d < -0.5).mean()), "frac_a_longer_by_gt_0p5m": float((d > 0.5).mean()), "n": int(len(d))}
    out["paired"] = {"attr_minus_heads": pair("attr", "heads"), "attr_minus_a1xc": pair("attr", "a1xc"), "heads_minus_a1xc": pair("heads", "a1xc")}
    # MM 2026-12-10 control `switch_reached_the_roll`: same checkpoint, same inference seed, so a switch that never reached the roll
    # leaves attr == heads on every token (EQ-A1XC shows the roll reproduces to 1e-4 m). Max |pose diff| per token, x/y/heading.
    dmax = np.abs(attr["poses"].astype(np.float64) - heads["poses"].astype(np.float64)).reshape(len(toks), -1).max(1)
    out["reach_roll"] = {"frac_tokens_attr_ne_heads_gt_1e-3": float((dmax > 1e-3).mean()), "max_abs_pose_diff": float(dmax.max()), "n": int(len(dmax))}
    return out


if __name__ == "__main__":
    a, h, c, o = sys.argv[1:5]
    res = summarise(load(a), load(h), load(c))
    json.dump(res, open(o, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["paired"]))
