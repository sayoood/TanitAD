"""Synthetic dumps for the SCR-REWEIGHT tests: numpy only, no torch, no pod file.  Planted structure: the per-candidate truth `P` (PDMS in 0..1) is driven by a latent
quality q; the five head logits carry q (the heads are informative), `blended` carries it weakly (so the blended pick is mediocre and a re-weighting has headroom)."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np

N = 149
LOGS = [f"2021.0{5 + (i * 7 // 30) // 5}.{12 + i * 7 // 30:02d}.19.36.12_veh-35_{i:05d}_{i + 100:05d}" for i in range(30)]   # 30 logs on 7 drives


def token_logs(per_log: int = 6):
    toks, logs = [], []
    for li, lg in enumerate(LOGS):
        for j in range(per_log):
            toks.append(f"t{li:02d}{j:02d}{(li * 7 + j) % 97:02x}")
            logs.append(lg)
    return toks, logs


def make_seed(toks, seed: int, *, planted: bool = True, blended_noise: float = 1.2, break_pick: bool = False):
    rng = np.random.default_rng(1000 + seed)
    U = len(toks)
    q = rng.normal(size=(U, N)) if planted else np.zeros((U, N))
    noise = lambda s: rng.normal(scale=s, size=(U, N))      # noqa: E731
    P = 1.0 / (1.0 + np.exp(-(1.6 * q + noise(0.5))))
    P = np.clip(P, 0.0, 1.0)
    logits = np.stack([2.0 * q + noise(0.7) if planted else noise(1.0) for _ in range(5)], axis=-1)
    blended = 0.5 * q + noise(blended_noise)
    # trajectories: candidate length grows with a hidden factor, a bit correlated with q
    ang = rng.normal(scale=0.2, size=(U, N))
    step = (2.0 + 0.5 * q + rng.normal(scale=0.3, size=(U, N))).clip(0.2, None)
    x = (np.arange(1, 9) * 0.5)[None, None, :] * step[..., None]
    traj = np.stack([x, x * np.tan(ang)[..., None] * 0.1], axis=-1)
    reach = rng.random((U, N)) > 0.2
    reach[:, 0] = True
    emit = np.ones((U, N), bool)
    rank = np.where(reach, blended, -np.inf)
    sel = np.argmax(rank, axis=1)
    if break_pick:
        sel = (sel + 1) % N                                  # the dump disagrees with its own key: C1 must fail
    fan = {"token": np.asarray(toks), "seed": np.full(U, seed), "anchor_traj": traj.astype(np.float32), "sel_idx": sel.astype(np.int64),
           "traj": traj[np.arange(U), sel].astype(np.float32), "sel_score_v3": blended.astype(np.float32), "r10_term_logits": logits.astype(np.float32),
           "reach_keep": reach, "r8_emit_keep": emit, "arm": np.asarray("R8_LEGAL")}
    sub = {"pdms": P}
    for k in ("nc", "dac", "ep", "ttc", "c", "ddc"):
        sub[k] = np.clip(P + rng.normal(scale=0.05, size=P.shape), 0, 1)
    return fan, sub


def write_dump(tmp, *, planted=True, break_pick=False, per_log=6):
    toks, logs = token_logs(per_log)
    d = {}
    for sd, name in (("s0", "R8_LEGAL"), ("s1", "R8_LEGAL_s1")):
        fan, sub = make_seed(toks, 0 if sd == "s0" else 1, planted=planted, break_pick=break_pick)
        fp = os.path.join(tmp, f"fan_{name}.npz")
        np.savez(fp, **fan)
        sdir = os.path.join(tmp, f"scores_{sd}")
        os.makedirs(sdir, exist_ok=True)
        for i, t in enumerate(toks):
            np.savez(os.path.join(sdir, f"{t}.npz"), **{k: v[i] for k, v in sub.items()})
        # a seam in the bridge schema (poses are the knots padded to 3 columns; the converter in tests is the identity-pad)
        k = fan["traj"]
        np.savez(os.path.join(tmp, f"seam_{name}.npz"), token=np.asarray(toks), fingerprint=np.asarray(["f"] * len(toks)), source=np.asarray(["refcv8"] * len(toks)),
                 poses=np.concatenate([k, np.zeros(k.shape[:-1] + (1,), np.float32)], -1), knots=k, sampling=np.asarray([8, 0.5]), arm=np.asarray(name))
        d[sd] = {"fan": fp, "scores": sdir, "seam": os.path.join(tmp, f"seam_{name}.npz")}
    inp = os.path.join(tmp, "sample_inputs.json.gz")
    with gzip.open(inp, "wt", encoding="utf-8") as fh:
        json.dump({"tokens": {t: {"log_name": lg} for t, lg in zip(toks, logs)}}, fh)
    held = os.path.join(tmp, "nt_heldout.json")
    json.dump({"heldout_logs": sorted(set(logs)) + ["2099.01.01.00.00.00_veh-0_00000_00001"]}, open(held, "w"))
    d.update({"inputs": inp, "heldout": held, "tokens": toks, "logs": logs})
    return d
