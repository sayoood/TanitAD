#!/usr/bin/env python3
"""cap_fan -- POD-SIDE, CPU: per-token CAP-7 / CAP-8 fan terms from the banked A1 fan of the navtrain log-held-out sample (2,089 tokens, 149 candidates).

Reads the fan dump (``fan_R8_LEGAL[_s1].npz``: knots [N,149,8,2], sel_idx), the per-candidate scorer outputs (``scores_s*/<token>.npz``: nc dac ep ttc c ddc pdms [149]) and the
sample inputs (human future).  Candidate poses = the bridge's OWN ``knots_to_navsim`` (the same conversion that produced the submitted plan).  NO model, NO scoring.
Writes ``cap_fan_<seed>.jsonl``, one line per token.  Metric definitions: AMENDMENTS_PROPOSED.md part B (CAP-7 / CAP-8 sample tier).

    python cap_fan.py --fan F.npz --scores DIR --inputs I.json.gz --bridge-py bridge.py --out O.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys

import numpy as np

SAFE_GAP_M = 1.5            # distinct lateral modes: a gap > 1.5 m between sorted 4 s lateral coordinates starts a new mode
GOOD_PDMS = 0.90            # "good candidate" (CAPABILITY_CRITERIA CAP-7)


def token_terms(plans: np.ndarray, human: np.ndarray, sc: dict, sel: int) -> dict:
    """plans [149,8,3] (ego frame), human [8,3], sc = per-candidate sub-scores [149] each, sel = the model's own pick."""
    pd_ = np.asarray(sc["pdms"], float)
    nc, dac = np.asarray(sc["nc"], float), np.asarray(sc["dac"], float)
    d = np.sqrt(((plans[:, :, :2] - human[None, :, :2]) ** 2).sum(2))                      # [149,8]
    y4 = np.sort(plans[:, -1, 1].astype(float))
    modes = 1 + int((np.diff(y4) > SAFE_GAP_M).sum())
    own = float(pd_[sel])
    less, eq = float((pd_ < own).sum()), float((pd_ == own).sum())
    return {"oracle": float(pd_.max()), "own": own, "regret": float(pd_.max() - own),                         # EMIT oracle
            "pct": 100.0 * (less + 0.5 * eq) / pd_.size,                                                        # EMIT pct
            "safe_share": float(((nc == 1.0) & (dac == 1.0)).mean()),                                          # EMIT safe_share
            "good_any": float(pd_.max() >= GOOD_PDMS),                                                          # EMIT good_any
            "minade_m": float(d.mean(1).min()), "minfde_m": float(d[:, -1].min()),                             # EMIT minade_m
            "lat_spread_m": float(plans[:, -1, 1].std()), "n_modes": modes,                                     # EMIT n_modes
            "own_nc": float(nc[sel]), "own_dac": float(dac[sel]), "own_ttc": float(np.asarray(sc["ttc"], float)[sel]),
            "own_c": float(np.asarray(sc["c"], float)[sel]), "own_ep": float(np.asarray(sc["ep"], float)[sel])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fan", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--bridge-py", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("bridge_cap", a.bridge_py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bridge_cap"] = mod
    spec.loader.exec_module(mod)
    conv = mod.knots_to_navsim
    exp = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    z = np.load(a.fan, allow_pickle=True)
    n_err = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for i, tok in enumerate(z["token"]):
            tok = str(tok)
            p = os.path.join(a.scores, tok + ".npz")
            try:
                sc = np.load(p, allow_pickle=True)
                plans = np.stack([conv(np.asarray(k, np.float64)) for k in z["anchor_traj"][i]]).astype(np.float64)
                hum = np.asarray(exp[tok]["human_future_poses"], float)
                r = token_terms(plans, hum, {k: sc[k] for k in sc.files if k != "token"}, int(z["sel_idx"][i]))
                r.update({"token": tok, "log": exp[tok]["log_name"]})
            except Exception as e:                                       # noqa: BLE001
                n_err += 1
                r = {"token": tok, "error": f"{type(e).__name__}: {e}"[:300]}
            fo.write(json.dumps(r) + "\n")
    print(f"ZZCAPFAN done n={len(z['token'])} errors={n_err}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
