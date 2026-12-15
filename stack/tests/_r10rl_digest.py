"""R10-RL WP-A1 test helper (no repo imports): the tiny refcv8 rig's forward, opened, and a sha256 over every tensor of its output."""
from __future__ import annotations

import hashlib

import torch


def open_model(m, seed=0):
    """`test_ddv2_refcv10._open`: force the zero-init conditioning open (r8_mod +0.05, control heads re-drawn non-zero)."""
    dec = m.core.decoder
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in dec.r8_mod.parameters():
            p.add_(0.05)
        for h in dec.cascade.control_heads:
            h.weight.copy_(torch.randn(h.weight.shape, generator=g) * 0.02)
    m.eval()


def tensors_of(out: dict) -> dict:
    return {k: v for k, v in sorted(out.items()) if isinstance(v, torch.Tensor)}


def digest(out: dict) -> str:
    h = hashlib.sha256()
    for k, v in tensors_of(out).items():
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().contiguous().to(torch.float64).numpy().tobytes() if v.is_floating_point() else v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def rig_forward(R, T, seed=2, steps=None, **build_kw):
    cfg, m = R.build(T, True, n_alloc=8, **build_kw)
    open_model(m)
    bt = R.batch(cfg)
    kw = {} if steps is None else {}
    out = R.forward(cfg, m, bt)
    return cfg, m, bt, out
