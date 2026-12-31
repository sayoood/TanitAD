"""VAGT labels: (log, token) -> agent targets, read from the agent label store through ONE function (`read_log`).

If the store is rebuilt (the MM is diagnosing control C-OBS), nothing here changes: the store location is `$VAGT_LABEL_STORE`
(default `E:/Projects/TanitAD-artifacts/agentlab/label_store`) and the per-log npz layout is `agentlab/LABELS_REPORT.md`'s.
No measurement claim is made from the store by this module.

Targets use the t0 ego frame (x forward, y left): `box` columns x, y, yaw, length, width, height, vx, vy; GT-observed future
`fut`/`fmask` (default) or the scorer-aligned `sc_fut`/`sc_mask` (fut_source="scorer").  Class map: store 0/1/2 -> vehicle/pedestrian/
bicycle, 3..6 -> static.  Agents outside the BEV range x in [-32, 72), y in [-32, 32) are dropped (counted).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

STORE_ENV = "VAGT_LABEL_STORE"
DEFAULT_STORE = "E:/Projects/TanitAD-artifacts/agentlab/label_store"
X0, X1, Y0, Y1 = -32.0, 72.0, -32.0, 32.0
FUT_STEPS = 8


def store_dir() -> Path:
    return Path(os.environ.get(STORE_ENV) or DEFAULT_STORE)


@functools.lru_cache(maxsize=64)
def read_log(log: str) -> dict:
    """THE one place the store is read.  Returns the npz arrays of one log as a dict (loaded eagerly: no open file handle)."""
    p = store_dir() / f"{log}.npz"
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def list_logs() -> list:
    return sorted(p.name[:-4] for p in store_dir().glob("*.npz") if not p.name.endswith(".tmp.npz"))


def log_tokens(log: str) -> list:
    """the tokens of one log (reads ONLY the `tokens` array of the npz, not the objects: cheap enough to index every log)."""
    with np.load(store_dir() / f"{log}.npz") as z:
        return [str(t) for t in z["tokens"]]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def token_targets(log: str, token: str, *, fut_steps: int = 0, fut_source: str = "obs") -> dict:
    """one token's targets (numpy, A agents inside the BEV range).  Keys: box [A,4] (cx, cy, l, w), yaw [A], cls [A] int64 (0..3), vel [A,2],
    fut [A,K,3] offsets from the t0 pose (dx, dy, wrapped dyaw), fmask [A,K] bool (K = fut_steps), n_in_store, n_out_of_range."""
    if fut_source not in ("obs", "scorer"):
        raise ValueError(f"fut_source {fut_source!r} not in ('obs', 'scorer')")
    if not 0 <= fut_steps <= FUT_STEPS:
        raise ValueError(f"fut_steps {fut_steps} not in 0..{FUT_STEPS}")
    d = read_log(log)
    toks = d["tokens"]
    hit = np.nonzero(toks == token)[0]
    if hit.size != 1:
        raise KeyError(f"{log}/{token}: {hit.size} entries in the store")
    i = int(hit[0])
    s, e = int(d["obj_off"][i]), int(d["obj_off"][i + 1])
    box = d["box"][s:e].astype(np.float32)
    inr = (box[:, 0] >= X0) & (box[:, 0] < X1) & (box[:, 1] >= Y0) & (box[:, 1] < Y1)
    sel = np.nonzero(inr)[0] + s
    b = d["box"][sel].astype(np.float32)
    cls = d["cls"][sel].astype(np.int64)
    cls = np.where(cls >= 3, 3, cls)
    out = {"box": b[:, [0, 1, 3, 4]], "yaw": b[:, 2], "cls": cls, "vel": b[:, 6:8], "n_in_store": int(e - s), "n_out_of_range": int(e - s - sel.size)}
    if fut_steps:
        fk, mk = ("fut", "fmask") if fut_source == "obs" else ("sc_fut", "sc_mask")
        f = d[fk][sel][:, :fut_steps].astype(np.float32)
        m = d[mk][sel][:, :fut_steps].astype(bool)
        off = np.empty_like(f)
        off[..., 0] = f[..., 0] - b[:, None, 0]
        off[..., 1] = f[..., 1] - b[:, None, 1]
        off[..., 2] = _wrap(f[..., 2] - b[:, None, 2])
        off = np.where(m[..., None], off, 0.0).astype(np.float32)
        out["fut"], out["fmask"] = off, m
    return out


def collate_targets(items: list, *, fut_steps: int = 0):
    """list of token_targets dicts -> padded torch dict (box, yaw, cls, valid, vel[, fut, fmask]) for agent_head.vagt_loss."""
    import torch
    B = len(items)
    A = max(1, max(len(it["cls"]) for it in items))
    t = {"box": torch.zeros(B, A, 4), "yaw": torch.zeros(B, A), "cls": torch.full((B, A), -1, dtype=torch.long),
         "valid": torch.zeros(B, A, dtype=torch.bool), "vel": torch.zeros(B, A, 2)}
    if fut_steps:
        t["fut"], t["fmask"] = torch.zeros(B, A, fut_steps, 3), torch.zeros(B, A, fut_steps, dtype=torch.bool)
    for i, it in enumerate(items):
        n = len(it["cls"])
        if not n:
            continue
        t["box"][i, :n] = torch.from_numpy(it["box"])
        t["yaw"][i, :n] = torch.from_numpy(it["yaw"])
        t["cls"][i, :n] = torch.from_numpy(it["cls"])
        t["valid"][i, :n] = True
        t["vel"][i, :n] = torch.from_numpy(it["vel"])
        if fut_steps:
            t["fut"][i, :n] = torch.from_numpy(it["fut"])
            t["fmask"][i, :n] = torch.from_numpy(it["fmask"])
    return t


def read_name_list(path: str) -> list:
    return sorted(x.strip() for x in open(path, encoding="utf-8").read().splitlines() if x.strip())
