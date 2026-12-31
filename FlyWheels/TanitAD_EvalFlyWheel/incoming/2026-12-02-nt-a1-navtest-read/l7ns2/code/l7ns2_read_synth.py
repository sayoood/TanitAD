#!/usr/bin/env python3
"""l7ns2_read_synth -- a SYNTHETIC world for the L7-NS-2 read (tests and plumbing checks only; never real data).

``make_world(root, ...)`` writes, under ``root``: a train bank (fan + q npz, per-candidate score dir, bank token file, check-subset file), a held-out sample (fan / q /
scores for s0 and s1, token file), K1-K7 records, and fake L7-NS-1 picks.  The latent ``u`` (per token x candidate) drives the true PDMS, q component 0 carries u
(so a scorer trained on the bank has something to learn) and the dumped sel_score is only weakly informative.  The q files carry NO ``synthetic`` key unless
``mark_synthetic=True`` (the real read refuses such a file outside --smoke).
"""
from __future__ import annotations

import json
import os

import numpy as np

N_CAND = 149
SUBS = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")


def _scene(n, seed_scene, seed_inf, d, signal=1.0):
    rs = np.random.RandomState(seed_scene)
    u = rs.normal(size=(n, N_CAND))
    speed = rs.uniform(0.3, 1.0, (n, N_CAND, 1)) * rs.uniform(1.0, 8.0, (n, 1, 1))
    lat = rs.normal(0, 0.5, (n, N_CAND, 1)) * np.linspace(0.1, 1, 8)[None, None, :]
    x = speed * (0.5 * np.arange(1, 9))[None, None, :]
    traj = np.stack([x, lat], -1).astype(np.float32)
    pdms_true = np.clip(0.55 + 0.25 * np.tanh(u) + rs.normal(0, 0.03, u.shape), 0, 1)
    ri = np.random.RandomState(seed_inf)
    pdms = np.clip(pdms_true + ri.normal(0, 0.01, u.shape), 0, 1)
    q = ri.normal(size=(n, N_CAND, d)).astype(np.float32)
    q[:, :, 0] = (signal * u + ri.normal(0, 0.3, u.shape)).astype(np.float32)
    ss = (0.3 * u + ri.normal(0, 1, u.shape)).astype(np.float32)
    sel = ss.argmax(1).astype(np.int64)
    fan = {"anchor_traj": traj, "sel_score": ss, "refined_logits": ri.normal(size=u.shape).astype(np.float32),
           "reach_keep": ri.uniform(0, 1, u.shape) > 0.1, "sel_idx": sel}
    sub = {s: np.clip(pdms + (0 if s == "pdms" else ri.normal(0, 0.05, u.shape)), 0, 1).astype(np.float64) for s in SUBS}
    return fan, q, sub


def _write_scores(dirpath, tokens, sub):
    os.makedirs(dirpath, exist_ok=True)
    for i, t in enumerate(tokens):
        np.savez(os.path.join(dirpath, f"{t}.npz"), **{s: sub[s][i] for s in SUBS})


def make_world(root, *, n_bank_logs=30, per_bank_log=10, n_sample_logs=10, per_sample_log=6, d=4, check_logs=12, seed=0, mark_synthetic=False,
               shuffle_bank_file=True) -> dict:
    os.makedirs(root, exist_ok=True)
    # ---- bank
    nb = n_bank_logs * per_bank_log
    btok = [f"b{i:05d}" for i in range(nb)]
    blog_of = [f"2021.bank_log_{i // per_bank_log:03d}" for i in range(nb)]
    log_order = [f"2021.bank_log_{i:03d}" for i in range(n_bank_logs)]
    rs = np.random.RandomState(seed + 100)
    if shuffle_bank_file:                                              # the sampled order of logs is NOT alphabetical in the real token file
        perm = rs.permutation(n_bank_logs)
        log_order = [log_order[i] for i in perm]
    fan, q, sub = _scene(nb, seed + 1, seed + 2, d)
    fan = dict(fan, token=np.asarray(btok))
    extra = {"synthetic": np.asarray(1)} if mark_synthetic else {}
    np.savez(os.path.join(root, "bank_fan.npz"), **fan)
    np.savez(os.path.join(root, "bank_q.npz"), token=np.asarray(btok), q=q, **extra)
    _write_scores(os.path.join(root, "bank_scores"), btok, sub)
    tl = dict(zip(btok, blog_of))
    json.dump({"tokens": btok, "token_log": tl, "log_names": log_order, "count": nb, "n_logs": n_bank_logs}, open(os.path.join(root, "bank_tokens.json"), "w"))
    first = set(log_order[:check_logs])
    ctok = [t for t in btok if tl[t] in first]
    json.dump({"tokens": ctok, "token_log": {t: tl[t] for t in ctok}, "log_names": log_order[:check_logs], "count": len(ctok)}, open(os.path.join(root, "bank_check.json"), "w"))
    # ---- sample
    ns = n_sample_logs * per_sample_log
    stok = [f"s{i:05d}" for i in range(ns)]
    slog = {t: f"2021.sample_log_{i // per_sample_log:03d}" for i, t in enumerate(stok)}
    json.dump({"tokens": stok, "token_log": slog}, open(os.path.join(root, "sample_tokens.json"), "w"))
    for k, sd in enumerate(("s0", "s1")):
        f2, q2, s2 = _scene(ns, seed + 3, seed + 10 + k, d)
        f2 = dict(f2, token=np.asarray(stok))
        np.savez(os.path.join(root, f"fan_{sd}.npz"), **f2)
        np.savez(os.path.join(root, f"q_{sd}.npz"), token=np.asarray(stok), q=q2, **extra)
        _write_scores(os.path.join(root, f"scores_{sd}"), stok, s2)
    # ---- K records
    kd = os.path.join(root, "controls")
    os.makedirs(kd, exist_ok=True)
    for k in range(1, 8):
        json.dump({"control": f"K{k}", "pass": True, "synthetic": True}, open(os.path.join(kd, f"K{k}_synthetic.json"), "w"))
    return {"root": root, "n_bank": nb, "n_sample": ns, "d": d, "bank_log_order": log_order, "bank_token_log": tl}


def write_fake_l7ns1_picks(root, out_dir, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    for ts in (0, 1):
        for sd in ("s0", "s1"):
            z = np.load(os.path.join(root, f"fan_{sd}.npz"))
            n = len(z["token"])
            np.savez(os.path.join(out_dir, f"picks_train{ts}_{sd}.npz"), token=z["token"], pick_idx=np.random.RandomState(seed + ts * 2 + (sd == "s1")).randint(0, N_CAND, n).astype(np.int64),
                     sel_idx=z["sel_idx"])
