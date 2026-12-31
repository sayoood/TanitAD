#!/usr/bin/env python3
"""HAct data, step 1 (Thor, GPU): the base planner's 149 candidate plans, its rank key and the TRUE NAVSIM v1.1 sub-scores of every plan.

    hact_fan.py --probe-dir <launch tree>/stack/scripts --tokens-file T.json --arm R8_LEGAL --out DIR --go-file GO <the r10rl_probe bridge flags>

The model, the scene inputs, the labeller and the resumable part store are ``r10rl_probe``'s, called unchanged (``BridgeSource``, ``LabelPipe``, ``PartStore``): this
script only keeps other columns -- the FULL fan and the FULL masked key, which the stage-2 dumps do not carry. ``hact_data.py check`` compares the result with those dumps.

Per scene: token, seed, fan [149, 8, 2] f32 (metres, knots 0.5 .. 6 s), key [149] f64 (the rank key; -inf = dropped by a keep mask, exactly as the pick is made), pick,
terms [149, 5] f32 (NC, DAC, TTC, C, EP).
It stops cleanly (exit 7) when ``--yield-file`` appears: another approved job needs the machine. A restart resumes."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own = {}
    for f in ("--probe-dir", "--yield-file"):
        if f in argv:
            i = argv.index(f)
            own[f] = argv[i + 1]
            del argv[i:i + 2]
    sys.path.insert(0, own["--probe-dir"])
    import r10rl_probe as P
    a = P.parse(argv)
    if not P.read_go(a.go_file):
        print("ZZREFUSE_no_go: --go-file missing or empty")
        return 10
    src = P.BridgeSource(a)
    idx = P.index_metric_cache(a.metric_cache, set(src.tokens))
    toks = [t for t in src.tokens if t in idx]
    store = P.PartStore(a.out, a.arm, a.part_every)
    todo = [t for t in toks if t not in store.done]
    if hasattr(src.bank1, "set_order"):
        src.bank1.set_order(todo)
    rec = {"schema": "hact-fan/1", "arm": a.arm, "ckpt": a.ckpt, "ckpt_bytes": os.path.getsize(a.ckpt), "config": a.config, "n_tokens": len(toks),
           "no_metric_cache": sorted(set(src.tokens) - set(toks))}
    mp = os.path.join(a.out, f"meta_{a.arm}.json")
    if os.path.isfile(mp):
        old = json.load(open(mp, encoding="utf-8"))
        bad = [k for k in rec if old.get(k) != rec[k]]
        if bad:
            print(f"ZZREFUSE_resume_other_run {bad}")
            return 13
    json.dump(rec, open(mp, "w", encoding="utf-8"), indent=1)
    lab = P.make_labeller(a)
    pipe = P.LabelPipe(lab, a.label_batch or a.label_workers)
    t0, n, t_fwd, t_put = time.time(), 0, 0.0, 0.0

    def keep(scored):
        nonlocal n
        for row, y, ok in scored:
            if ok != 1.0 or y.shape != (row["fan"].shape[0], 5) or not np.isfinite(y).all():
                raise SystemExit(f"ZZREFUSE_labels {row['token']}: ok={ok} shape={y.shape}")
            row["terms"] = y.astype(np.float32)
            store.add(row)
            n += 1
            if n % 100 == 0:
                print(f"ZZHACT_PROGRESS {len(store.done)}/{len(toks)} {(time.time() - t0) / n:.3f} s/scene (forward {t_fwd / max(n, 1):.3f}, label wait {t_put / max(n, 1):.3f})", flush=True)

    stopped = False
    try:
        for tok in todo:
            if own.get("--yield-file") and os.path.exists(own["--yield-file"]):
                stopped = True
                break
            t = time.time()
            out, _rec, res = src.forward(tok)
            o = P.out_row(out)
            fan = o["anchor_traj"].astype(np.float32)
            key = P.V.rank_key_masked(o["sel_score_v3"], [o.get(k) for k in ("reach_keep", "ceil_keep", "r8_emit_keep")])
            pick = int(o["sel_idx"])
            if int(np.argmax(key)) != pick or not np.array_equal(fan[pick], res["traj_f32"]) or fan.shape != (149, 8, 2):
                raise SystemExit(f"ZZREFUSE_pick {tok}: argmax {int(np.argmax(key))} pick {pick} fan {fan.shape}")
            t1 = time.time()
            t_fwd += t1 - t
            log, path = idx[tok]
            keep(pipe.put({"token": tok, "log": log, "seed": np.int64(P.tok_hash(a.arm)), "fan": fan, "key": key, "pick": np.int64(pick)}, fan.astype(np.float64),
                          {"log_name": log, "token": tok, "path": path}))
            t_put += time.time() - t1
        keep(pipe.drain())
    finally:
        pipe.close()
    store.flush()
    lab.close()
    print(f"ZZHACT_{'YIELD' if stopped else 'FAN_DONE'} arm={a.arm} n={len(store.done)}/{len(toks)} wall_s={time.time() - t0:.0f}", flush=True)
    return 7 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
