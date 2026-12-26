#!/usr/bin/env python3
"""synth_q -- SYNTHETIC q for kit testing and fit-time sizing (never a result).  The files carry a ``synthetic`` key; l7ns1_rerank refuses them outside --smoke.

  python synth_q.py make --fan fan_R8_LEGAL.npz --out q_synth_s0.npz --d 256 [--seed 0]
  python synth_q.py time --fan F --scores-dir D --tokens-json T --d 256 [--q-only]      # one UNCAPPED fold, 23 + d features (and optionally q-only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l7ns1_rerank as R1  # noqa: E402

R0, FH = R1.R0, R1.FH


def make(fan_path: str, out: str, d: int, seed: int = 0) -> None:
    fan = FH.load_fan(fan_path)
    rng = np.random.RandomState(seed)
    n = len(fan["token"])
    q = rng.normal(0, 1, (n, R1.N_CAND, d)).astype(np.float32)
    w = rng.normal(0, 0.1, (d,)).astype(np.float32)
    cp = (q @ w).astype(np.float32)
    np.savez(out, token=fan["token"], seed=np.zeros(n, np.int64), q=q, refined_logits=np.asarray(fan["refined_logits"], np.float32), conf_pre=cp, synthetic=np.asarray(True))


def time_fold(fan_path: str, scores_dir: str, tokens_json: str, d: int, q_only: bool) -> dict:
    fan = FH.load_fan(fan_path)
    toks = [str(t) for t in fan["token"]]
    token_log = {str(k): v for k, v in json.load(open(tokens_json, encoding="utf-8"))["token_log"].items()}
    sub, miss = FH.load_scores(scores_dir, toks)
    assert sub is not None, miss[:2]
    q = np.random.RandomState(0).normal(0, 1, (len(toks), R1.N_CAND, d)).astype(np.float32)
    X, names = R1.build_all_features(fan, q)
    folds = R0.make_folds(toks, token_log)
    times, rows = [], {}
    for label, cols in (("23+q", None), ("q_only", list(range(23, 23 + d)))):
        if label == "q_only" and not q_only:
            continue
        t0 = time.time()
        R0.cv_predictions(X, sub["pdms"], folds, 0, fold_ids=[0], cols=cols, log=lambda s: print(s, flush=True))
        rows[label] = round(time.time() - t0, 1)
    return {"d": d, "n_features": len(names), "X_bytes": int(X.nbytes), "one_uncapped_fold_seconds_incl_predict": rows,
            "train_tokens_fold0": int(len(folds[0]["train_idx"])), "note": "SYNTHETIC q (pure noise): early stopping may end a noise fit earlier than a real-signal fit would"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("make")
    a.add_argument("--fan", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--d", type=int, default=256)
    a.add_argument("--seed", type=int, default=0)
    b = sp.add_parser("time")
    b.add_argument("--fan", required=True)
    b.add_argument("--scores-dir", required=True)
    b.add_argument("--tokens-json", required=True)
    b.add_argument("--d", type=int, default=256)
    b.add_argument("--q-only", action="store_true")
    b.add_argument("--no-early-stop", action="store_true", help="worst case: all 300 iterations (early_stopping=False)")
    ns = ap.parse_args(argv)
    if ns.cmd == "make":
        make(ns.fan, ns.out, ns.d, ns.seed)
        print("ZZSYNTHQ " + ns.out)
    else:
        if ns.no_early_stop:
            R0.HGB_PARAMS["early_stopping"] = False
        print("ZZSYNTHTIME " + json.dumps(time_fold(ns.fan, ns.scores_dir, ns.tokens_json, ns.d, ns.q_only)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
