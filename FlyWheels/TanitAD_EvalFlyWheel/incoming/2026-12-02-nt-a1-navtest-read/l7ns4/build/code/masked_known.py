#!/usr/bin/env python3
"""masked_known -- card sec. 15 item 1: recompute the sec. 2 / sec. 10 known values on A1's MASKED survivors, from the re-dump.  No fit, no pick, no held-out number.

    python masked_known.py --fan redump/bank/fan_R8_LEGAL.npz --scores DIR --out MASKED_KNOWN.json [--rank-key sel_score_v3]

Reports, for the rank key (default the e9 ranking score ``sel_score_v3``) AND for the card's literal ``sel_score``: survivors, H_top-K (K 8/16/32/all, x100 PDMS over own),
uniform-random pick inside top-16 and inside all survivors, own-in-top-16 rate, and the C-MASK mutation level (agreement with the masks dropped).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l7ns4_data as D  # noqa: E402


def known(fan: dict, pdms: np.ndarray, rank_key: str) -> dict:
    keep = D.e9_survivors(fan)
    sel = np.asarray(fan["sel_idx"], np.int64)
    T = len(sel)
    ar = np.arange(T)
    own = pdms[ar, sel]
    res = {"rank_key": rank_key, "n_tokens": int(T), "survivors_mean": float(keep.sum(1).mean()), "survivors_min": int(keep.sum(1).min()),
           "own_pdms_x100": float(100 * own.mean()), "H_all_unmasked_x100": float(100 * (pdms.max(1) - own).mean()),
           "H_all_survivors_x100": float(100 * (np.where(keep, pdms, -1).max(1) - own).mean())}
    rank = np.asarray(fan[rank_key], np.float64)
    for k in (8, 16, 32):
        idx, valid = D.topk_indices(rank, keep, k)
        p = np.where(valid, np.take_along_axis(pdms, idx, 1), -1.0)
        res[f"H_top{k}_x100"] = float(100 * (p.max(1) - own).mean())
        res[f"own_in_top{k}_rate"] = float((idx == sel[:, None]).any(1).mean())
        pm = np.where(valid, np.take_along_axis(pdms, idx, 1), np.nan)
        res[f"random_in_top{k}_minus_own_x100"] = float(100 * (np.nanmean(pm, 1) - own).mean())
    res["random_in_all_survivors_minus_own_x100"] = float(100 * (np.nanmean(np.where(keep, pdms, np.nan), 1) - own).mean())
    res["mask_mutation_agreement_unmasked_argmax_of_rank_key"] = float((rank.argmax(1) == sel).mean())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fan", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R2, FH = D.kit()
    fan = FH.load_fan(a.fan)
    sub, missing = FH.load_scores(a.scores, [str(t) for t in fan["token"]])
    assert sub is not None, f"{len(missing)} tokens without scores"
    out = {k: known(fan, sub["pdms"], k) for k in D.RANK_KEYS}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
