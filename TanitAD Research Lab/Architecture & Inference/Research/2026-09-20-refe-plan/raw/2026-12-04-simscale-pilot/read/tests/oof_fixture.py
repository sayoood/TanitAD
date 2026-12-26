"""Fixtures for the P1 tests: a synthetic judge pool (Level 2's synth), fake OOF tables in the l2_train.oof_arrays layout, fake cv_select files."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import ssp_read_common as RC  # noqa: E402
sys.path.insert(0, str(RC.SS_BUILD))
import synth  # noqa: E402

STEPS = (0, 250, 500, 1000, 2000)


def make_pool(root, n_logs=10, n_tok=6, seed=0):
    return synth.make_pool_index(Path(root), n_logs=n_logs, n_tok=n_tok, seed=seed)


def write_oof(out, pool, seed, arms=("s0", "red"), steps=STEPS, token_sha=None, n=None, bad_shape=False, nan=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(seed)
    nn = pool.n if n is None else n
    for a in arms:
        for s in steps:
            z = g.normal(0, 1.5, (nn if not bad_shape else nn - 1, 64, 6)).astype(np.float32)
            if nan:
                z[0, 0, 0] = np.nan
            if s == 0:
                z = pool.logits.copy() if nn == pool.n else z
            np.save(out / f"oof_{a}_step{s:05d}.npy", z)
    meta = {"arms": sorted(arms), "steps": list(steps), "n": int(nn), "tokens_sha256": token_sha or RC.pool_token_sha(pool), "trunk_precision": "fp32", "scorer_precision": "fp32"}
    (out / "oof_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return out


def write_cv(path, pool, chosen=0, eligible=None, n_tokens=None):
    ulogs = sorted(set(pool.log.tolist()))
    el = ([chosen] if chosen else []) if eligible is None else eligible
    Path(path).write_text(json.dumps({"n_tokens": int(pool.n if n_tokens is None else n_tokens), "per_log": {lg: {} for lg in ulogs}, "chosen_step": chosen, "eligible_steps": el}), encoding="utf-8")
    return path
