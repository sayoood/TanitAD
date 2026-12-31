#!/usr/bin/env python3
"""CTRL-REPRO (PREREG_LEVEL2.md section 6, FIRST, before any training): the on-the-fly input is the input the labels were cached against.

On the first 300 pool tokens in canonical sorted order (log, token): C1's FROZEN trunk on the local four-camera frames -> `visual_ctx`; the CACHED `props` [64,20,3]; C1's OWN
`score_trajectories` -> logits.  Against the cached `logits`:
    PASS  iff   argmax-agg32 agreement >= 99 %  (D.select(new) == the cached pick)   AND   median over tokens of max|dlogit| <= 0.01.
Otherwise the on-the-fly input is NOT the input the labels were cached against and Level 2 is INVALID (outcome 1).  No bar moves.

AMENDMENT 2 (AMENDMENT_2_LEVEL2.md): `--tf32 {on,off}` is REQUIRED (no default) and is applied at process start, BEFORE the model is built; ctrl_repro.json records the flags as torch HOLDS them (read back).  `--sweep` measures
the four ordered settings of Amendment 1 + 2 at their own batch, in this order, each under its own TF32 mode (the declared one first, then whichever of these it is not):
    (a) trunk bf16 / scorer fp32, TF32 on, batch 4     (b) trunk fp32 / scorer fp32, TF32 on, batch 4     (c) trunk fp32 / scorer fp32, TF32 off, batch 4     (d) as (c), batch 1
`on` = cudnn.allow_tf32 True + matmul.allow_tf32 False (the torch defaults, made explicit); `off` = both False.  The combos key carries precision, TF32 state and batch: trunk_<t>_scorer_<s>_tf32<on|off>_b<batch>.

PRECISION is a build choice the card does not name (the VAGT trunk path runs bf16 autocast on CUDA, the scorer in fp32; the cached logits' own dump precision is not stated in the card).  The control judges the
combination declared by --trunk-precision / --scorer-precision (the same two flags l2_train.py takes); `--sweep` ALSO measures the other three combinations and prints them, DESCRIPTIVE ONLY: if the declared
combination fails and another passes, that is a finding to take to the MM (a dated amendment), never a silent switch.  CALIBRATION likewise: --calib table (per-log rig, the VAGT/VDAC path) | baked (the
config's one rig, calib=None); the checkpoint's own `per_sample_calib` meta is printed so the choice can be compared to how C1 was trained.

    python l2_repro.py --index <index_l2.csv> --ckpt <C1 model_final.pt> --ckpt-sha256 <f09949e2... full sha> --calib-table F:/vdactrk_meta/calib_table_564.json --calib table \
        --trunk-precision bf16 --scorer-precision fp32 --tf32 on --n-tokens 300 --batch 4 --device cuda --out <dir>/ctrl_repro.json [--sweep]
CPU is possible but slow (ViT-L on 7,680 tokens x 4 cameras); it needs a GPU or a no-training window.  Peak memory is the model (1.3 GB) + one batch.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_common as C  # noqa: E402
import numpy as np  # noqa: E402

D = C.D
BAR_AGREE, BAR_MEDIAN_MAXABS = 0.99, 0.01
# Amendment 1 sec 2.3 + Amendment 2 sec 3: the ORDERED list, (trunk precision, scorer precision, tf32, batch).  The first that PASSes is the run's precision.
SETTINGS = (("bf16", "fp32", "on", 4), ("fp32", "fp32", "on", 4), ("fp32", "fp32", "off", 4), ("fp32", "fp32", "off", 1))


def combo_key(trunk: str, scorer: str, tf32: str, batch: int) -> str:
    return f"trunk_{trunk}_scorer_{scorer}_tf32{tf32}_b{int(batch)}"


def repro_metrics(new_logits: np.ndarray, cached_logits: np.ndarray, cached_pick: np.ndarray) -> dict:
    """The two registered statistics, pure numpy (float32 agg32 argmax, the planner's rule).  Judged against the registered bars."""
    new = np.asarray(new_logits, np.float32)
    cached = np.asarray(cached_logits, np.float32)
    agree = float((D.select(new) == np.asarray(cached_pick)).mean())
    per_tok_max = np.abs(new - cached).max(axis=(1, 2))
    med = float(np.median(per_tok_max))
    return {"n_tokens": int(len(new)), "argmax_agg32_agreement": agree, "median_max_abs_dlogit": med, "p95_max_abs_dlogit": float(np.percentile(per_tok_max, 95)), "max_max_abs_dlogit": float(per_tok_max.max()),
            "bar_agreement": BAR_AGREE, "bar_median_max_abs": BAR_MEDIAN_MAXABS, "pass": bool(agree >= BAR_AGREE and med <= BAR_MEDIAN_MAXABS)}


def score_tokens(model, pool, idx_all, get_inputs, *, batch, device, trunk_precision, scorer_precision):
    """-> logits [n,64,6] float32 for pool rows `idx_all`, via C1's own score_trajectories on the on-the-fly ctx."""
    import torch
    dev = torch.device(device)
    amp_t = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (trunk_precision == "bf16" and dev.type == "cuda") else contextlib.nullcontext
    amp_s = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (scorer_precision == "bf16" and dev.type == "cuda") else contextlib.nullcontext
    out = []
    for b0 in range(0, len(idx_all), batch):
        idx = np.asarray(idx_all[b0:b0 + batch])
        img, cal = get_inputs(idx)
        with torch.no_grad():
            with amp_t():
                ctx = C.trunk_visual_ctx(model, img.to(dev), None if cal is None else cal.to(dev))
            ctx = ctx.float()
            with amp_s():
                z = model.score_trajectories(torch.from_numpy(pool.props[idx]).to(dev), ctx)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out, 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--index", "--ckpt", "--ckpt-sha256", "--calib-table", "--out", "--device"):
        ap.add_argument(f, required=True)
    ap.add_argument("--calib", required=True, choices=("table", "baked"))
    ap.add_argument("--trunk-precision", required=True, choices=("bf16", "fp32"))
    ap.add_argument("--scorer-precision", required=True, choices=("bf16", "fp32"))
    ap.add_argument("--n-tokens", type=int, required=True, help="PREREG 6: 300")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--tf32", required=True, choices=C.TF32_MODES, help="Amendment 2: REQUIRED, no default.  off = cudnn AND matmul allow_tf32 False; on = the torch defaults made explicit (cudnn True, matmul False)")
    ap.add_argument("--sweep", action="store_true", help="descriptive: also measure the other precision combinations")
    ap.add_argument("--also-per-source", type=int, default=0, help="descriptive only: additionally score the first N tokens of EACH source (parent / x150) not already in the first --n-tokens")
    a = ap.parse_args(argv)
    import torch
    applied_at_start = C.apply_tf32(a.tf32)                                      # AMENDMENT 2: at process start, BEFORE the model is built and before any forward
    pool = C.Pool(a.index, verify_sha=True)
    model, meta = C.load_c1(a.ckpt, a.ckpt_sha256, a.device)
    before = C.state_sha256(model)
    import l2_train as T
    get_inputs = T.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), (C.CalibTable(a.calib_table) if a.calib == "table" else None), a.calib, 2)
    first = np.arange(min(a.n_tokens, pool.n))
    declared = (a.trunk_precision, a.scorer_precision, a.tf32, int(a.batch))
    combos = [declared] + ([c for c in SETTINGS if c != declared] if a.sweep else [])
    res = {"card": "PREREG_LEVEL2.md section 6 CTRL-REPRO", "calib": a.calib, "ckpt_meta_per_sample_calib": meta.get("per_sample_calib"), "n_tokens": int(len(first)), "token_range": [str(pool.token[0]), str(pool.token[first[-1]])],
           "declared": {"trunk_precision": a.trunk_precision, "scorer_precision": a.scorer_precision, "tf32": a.tf32, "batch": int(a.batch)},
           "tf32_applied_at_start": applied_at_start, "combos": {}, "evidence": "MEASURED (real C1, real frames)"}
    for t, s, tf, bt in combos:
        applied = C.apply_tf32(tf)                                               # this setting's TF32 mode (read back), before its first forward
        n_cleared = C.clear_model_caches(model)                                  # AMENDMENT 3: no setting reuses a frustum another setting built
        z = score_tokens(model, pool, first, get_inputs, batch=bt, device=a.device, trunk_precision=t, scorer_precision=s)
        applied_after = C.read_tf32()
        m = repro_metrics(z, pool.logits[first], pool.pick[first])
        m.update({"trunk_precision": t, "scorer_precision": s, "tf32": tf, "batch": int(bt), "tf32_applied": applied, "tf32_applied_after": applied_after, "caches_cleared_before": n_cleared})
        m["pass"] = bool(m["pass"] and applied == applied_after == C.expected_tf32(tf))        # a combo whose flags moved mid-measurement is not a measurement of that combo
        m["by_source"] = {src: repro_metrics(z[[i for i in range(len(first)) if pool.rows[i]["src"] == src]], pool.logits[first][[i for i in range(len(first)) if pool.rows[i]["src"] == src]],
                                             pool.pick[first][[i for i in range(len(first)) if pool.rows[i]["src"] == src]]) for src in ("parent", "x150") if any(pool.rows[i]["src"] == src for i in first)}
        res["combos"][combo_key(t, s, tf, bt)] = m
    C.apply_tf32(a.tf32)                                                         # back to the declared mode for the descriptive extras
    C.clear_model_caches(model)                                                  # AMENDMENT 3
    if a.also_per_source:
        extra = []
        for src in ("parent", "x150"):
            extra += [i for i in range(pool.n) if pool.rows[i]["src"] == src and i not in set(first.tolist())][:a.also_per_source]
        if extra:
            z = score_tokens(model, pool, extra, get_inputs, batch=a.batch, device=a.device, trunk_precision=a.trunk_precision, scorer_precision=a.scorer_precision)
            res["descriptive_extra_tokens"] = repro_metrics(z, pool.logits[extra], pool.pick[extra])
    decl = res["combos"][combo_key(*declared)]
    res["pass"] = bool(decl["pass"])
    res["trunk_unchanged"] = before == C.state_sha256(model)
    res["pass"] = bool(res["pass"] and res["trunk_unchanged"])
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("ZZL2_REPRO", "PASS" if res["pass"] else "FAIL", json.dumps({k: decl[k] for k in ("argmax_agg32_agreement", "median_max_abs_dlogit")}))
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
