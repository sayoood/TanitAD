"""l7ns4b_cache -- L7-NS-4 Stage B scene-tensor cache: what is cached per token, the writer / reader, and the capture hook on A1's emitting pass (PREREG sec. 4, 6.2, 14).

Per token (A1 EMA-12,478 shapes, MEASURED from the checkpoint key list; sizes ESTIMATED from shapes):

    kv        [P=416, 384]       the decoder's scene memory  ``feat_proj(fmap)`` (``agent_head.mem_pos`` has 416 positions)   fp16   319,488 B
    cond      [384]              the final conditioning vector (cond_proj + ctx + ego + tgt + route)                          fp32     1,536 B
    agents    [M=300, 384]       ``agent_embed`` slot tokens (``agent_head.queries`` has 300)                                  fp16   230,400 B
    agent_pad [300]              slot padding mask                                                                              u8         300 B
    bev       [96, 120, 64]      the BEV map ``bev_wp`` reads (d_bev 96, ``GRID_DEFAULT`` 120 x 64)                           fp16 1,474,560 B
    phi32     [32, 17]           per-candidate r8 tag vector of the top-32 candidates                                          fp32     2,176 B
    x32       [32, 8, 2]         the EMITTED fan's waypoints of the top-32 candidates (``anchor_traj`` rows)                  fp32     2,048 B
    idx32     [32]               candidate index of each row (rank-key order)                                                  i64       256 B
    X32       [32, 407]          Stage A's feature matrix of the same rows (23 fan | 384 q_A1), for the head's z-score and G-CLOCK   fp32    52,096 B
    t         [1]                the emitting pass's timestep                                                                  fp32         4 B
    ----------------------------------------------------------------------------------------------------------------------------------------
    ~ 2.08 MB per token -> 20,000 bank tokens ~ 41.6 GB; + 4,178 sample tokens ~ 8.7 GB; both ESTIMATED (the card's ~50 GB is the same order).  fp16 storage of the three large
    tensors is a declared choice (halves the bill); the C-STEP0 fixture uses a SEPARATE all-fp32 cache (``step0_fields``) so the 1e-5 control is not judged on a quantised input.

``candidates in the cache are the top-32 only``: the decoder has no candidate-candidate interaction, so the other 117 candidates never need scoring.

Capture (``Capture``): wraps ``decoder._decode_ctrl`` on the INSTANCE and records the arguments of the LAST call that carried the full candidate set (the top-level call, before
``_r8_split`` recurses into the 117 + 32 passes).  It records references only; the writer converts.  UNVERIFIED against the real A1 forward here (no GPU): it is verified against a
REAL ``AnchoredDiffusionDecoder`` on CPU by ``test_step0_real_decoder`` (rig build, F3 + F4 + r8, the same branch A1 runs).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

BIG = ("kv", "agents", "bev")
A1_SHAPES = {"kv": (416, 384), "cond": (384,), "agents": (300, 384), "agent_pad": (300,), "bev": (96, 120, 64), "phi32": (32, 17), "x32": (32, 8, 2), "idx32": (32,),
             "X32": (32, 407), "t": (1,)}
#: the C-STEP0 fixture (200 bank tokens, ALL-fp32 cache): the FULL 149-candidate set, because the control must run A1's own 117 + 32 split passes (``ScoreDec.forward_split``).
STEP0_EXTRA = {"x_in149": (149, 8, 2), "q_ref149": (149, 384), "phi149": (149, 17)}


def make_spec(shapes: dict, fp32_all: bool = False, extra: dict | None = None) -> dict:
    """{field: (shape, numpy dtype str)}; BIG fields fp16 unless ``fp32_all`` (the step-0 fixture)."""
    sp = {}
    for k, s in {**shapes, **(extra or {})}.items():
        if k == "agent_pad":
            dt = "uint8"
        elif k == "idx32":
            dt = "int64"
        elif k in BIG and not fp32_all:
            dt = "float16"
        else:
            dt = "float32"
        sp[k] = (tuple(s), dt)
    return sp


def bytes_per_token(spec: dict) -> int:
    return int(sum(int(np.prod(s)) * np.dtype(dt).itemsize for s, dt in spec.values()))


class CacheWriter:
    """One ``.npy`` memmap per field + ``tokens.json`` + ``done.npy`` (uint8 per token).  Resumable: re-open with ``resume=True`` and skip tokens already done."""

    def __init__(self, root: str, spec: dict, tokens: list, resume: bool = False):
        self.root, self.spec, self.tokens = root, spec, [str(t) for t in tokens]
        os.makedirs(root, exist_ok=True)
        n = len(self.tokens)
        mode = "r+" if resume and os.path.exists(os.path.join(root, "done.npy")) else "w+"
        self.mm = {k: np.lib.format.open_memmap(os.path.join(root, f"{k}.npy"), mode=mode, dtype=dt, shape=(n,) + s) for k, (s, dt) in spec.items()}
        self.done = np.lib.format.open_memmap(os.path.join(root, "done.npy"), mode=mode, dtype="uint8", shape=(n,))
        if mode == "w+":
            self.done[:] = 0
        with open(os.path.join(root, "tokens.json"), "w", encoding="utf-8") as f:
            json.dump({"tokens": self.tokens, "spec": {k: [list(s), dt] for k, (s, dt) in spec.items()}}, f)

    def put(self, i: int, rec: dict) -> None:
        for k, (s, dt) in self.spec.items():
            v = rec[k]
            v = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            if tuple(v.shape) != tuple(s):
                raise ValueError(f"token {self.tokens[i]} field {k}: shape {tuple(v.shape)} != spec {tuple(s)}")
            if not np.isfinite(v.astype(np.float64)).all():
                raise ValueError(f"token {self.tokens[i]} field {k}: non-finite values")
            self.mm[k][i] = v.astype(dt)
        self.done[i] = 1

    def close(self) -> dict:
        for m in self.mm.values():
            m.flush()
        self.done.flush()
        return {"n": len(self.tokens), "n_done": int(self.done.sum()), "bytes": bytes_per_token(self.spec) * len(self.tokens)}


class CacheReader:
    """Read-only memmaps; ``get(ix)`` returns float32 torch tensors (fp16 fields upcast) for the token indices ``ix``."""

    def __init__(self, root: str):
        self.root = root
        meta = json.load(open(os.path.join(root, "tokens.json"), encoding="utf-8"))
        self.tokens = meta["tokens"]
        self.spec = {k: (tuple(v[0]), v[1]) for k, v in meta["spec"].items()}
        self.mm = {k: np.load(os.path.join(root, f"{k}.npy"), mmap_mode="r") for k in self.spec}
        self.done = np.load(os.path.join(root, "done.npy"), mmap_mode="r")
        if not bool(np.all(self.done == 1)):
            raise ValueError(f"cache {root}: {int((self.done == 0).sum())} of {len(self.done)} tokens are not written (an unfinished cache is never read)")

    def __len__(self):
        return len(self.tokens)

    def get(self, ix, fields=None) -> dict:
        ix = np.asarray(ix, np.int64)
        out = {}
        for k in (fields or self.spec):
            a = np.stack([self.mm[k][i] for i in ix])
            t = torch.from_numpy(np.ascontiguousarray(a))
            out[k] = t.float() if t.dtype == torch.float16 else (t.bool() if k == "agent_pad" else t)
        return out


# --------------------------------------------------------------------------------------------------------------------- capture hook
class Capture:
    """Records the arguments of the emitting pass (the LAST ``_decode_ctrl`` call whose candidate count is the largest seen) and the module's ``_r8_last_q``."""

    def __init__(self, dec):
        self.dec, self.last, self.n_calls = dec, None, 0
        self._orig = dec._decode_ctrl
        cap = self

        def wrapped(kv, cond, x_path, t, agents, agent_pad, agent_pos=None, bev=None):
            res = cap._orig(kv, cond, x_path, t, agents, agent_pad, agent_pos, bev)
            cap.n_calls += 1
            if cap.last is None or x_path.shape[1] >= cap.last["x_path"].shape[1]:
                cap.last = {"kv": kv.detach(), "cond": cond.detach(), "x_path": x_path.detach(), "t": t.detach(), "agents": None if agents is None else agents.detach(),
                            "agent_pad": None if agent_pad is None else agent_pad.detach(), "bev": None if bev is None else bev.detach(),
                            "phi": None if dec._r8_phi is None else dec._r8_phi.detach(), "q": None if getattr(dec, "_r8_last_q", None) is None else dec._r8_last_q.detach()}
            return res

        dec._decode_ctrl = wrapped

    def reset(self):
        self.last, self.n_calls = None, 0

    def remove(self):
        self.dec._decode_ctrl = self._orig
        del self.dec.__dict__["_decode_ctrl"]


def check_capture_complete(rec: dict) -> None:
    """The capture must hold every tensor the copy reads; a missing one is REFUSED, never zero-filled."""
    miss = [k for k in ("kv", "cond", "x_path", "t", "agents", "agent_pad", "bev", "phi", "q") if rec.get(k) is None]
    if miss:
        raise ValueError(f"emitting-pass capture lacks {miss}: the decoder was not run on A1's cascade + adaln + r8 + agents + BEV branch")
