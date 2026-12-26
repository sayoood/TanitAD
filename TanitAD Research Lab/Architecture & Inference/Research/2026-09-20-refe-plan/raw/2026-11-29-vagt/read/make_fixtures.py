#!/usr/bin/env python3
"""FIXTURE head dumps built from GT labels (never a trained head).  Used only to test the read driver.

  perfect : every GT t0-annotated agent present (logit +20), box / velocity exact, 8-step future = the scorer-aligned `sc_fut` as (dx, dy, dyaw) offsets (held after the last observed step)
  null    : no agent (every logit -20)
  graded  : every GT agent present with a seeded uniform probability p in (0.02, 0.98) -> a head whose recall falls as tau rises (tau-rule / monotonicity tests)
Each dump also carries C1's banked s_plan / props8 / k_ship so CTRL-PLAN can be exercised.   NAVSIM venv (pickle route for navtest).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vagt_check_run as V  # noqa: E402

Q = 64


def gt_head_dump(set_name: str, tokens: list, out: str, kind: str = "perfect", seed: int = 0, fut_steps: int = 8) -> str:
    sd = V.SetData(set_name)
    lab = V.LabelSource(set_name)
    c1 = (V.load_navtest if set_name == "navtest" else V.load_hc40)(tokens)
    n = len(tokens)
    rng = np.random.default_rng(seed)
    pl = np.full((n, Q), -20.0, np.float32)
    cl = np.zeros((n, Q, 4), np.float32)
    box = np.tile(np.array([0.0, 0.0, 4.0, 2.0], np.float32), (n, Q, 1))
    yv = np.tile(np.array([0.0, 1.0], np.float32), (n, Q, 1))
    vel = np.zeros((n, Q, 2), np.float32)
    fut = np.zeros((n, Q, fut_steps, 3), np.float32)
    for i, t in enumerate(tokens):
        d = lab.raw(sd.log[t], t)
        order = np.argsort(np.hypot(d["box"][:, 0], d["box"][:, 1]))[:Q]
        for q, a in enumerate(order):
            b = d["box"][a]
            cl[i, q, min(int(d["cls"][a]), 3)] = 10.0
            box[i, q] = (b[0], b[1], b[3], b[4])
            yv[i, q] = (np.sin(b[2]), np.cos(b[2]))
            vel[i, q] = (b[6], b[7])
            m, f = d["sc_mask"][a], d["sc_fut"][a]
            last = np.zeros(3)
            for k in range(fut_steps):
                if m[k]:
                    last = np.array([f[k, 0] - b[0], f[k, 1] - b[1], K_wrap(f[k, 2] - b[2])])
                fut[i, q, k] = last
            pl[i, q] = {"perfect": 20.0, "null": -20.0, "graded": float(np.log((p := rng.uniform(0.02, 0.98)) / (1 - p)))}[kind]
        if kind == "null":
            pl[i] = -20.0
    ix = np.array([sd._pos[t] for t in tokens])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, token=np.array(tokens), presence_logit=pl, cls_logits=cl, box=box, yaw_vec=yv, vel=vel, fut=fut,
             s_plan=c1.S, props8=np.asarray(sd._props[ix], np.float32), k_ship=c1.kship)
    return out


def K_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
