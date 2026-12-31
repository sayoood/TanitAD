"""R10-RL WP-A1 -- the WARM START of the gen / rank split from an UNSPLIT checkpoint (A1X-C type).

An unsplit state_dict holds the last layer once, under ``core.decoder.layers.L.*``, ``adaln.L.*``, ``r8_mod.proj.L.*``. The split model holds it twice: the
original names are ``gen`` and ``core.decoder.rl_rank.{layer,adaln,r8_proj}.*`` is ``rank``. Both are filled with the ORIGINAL weights, exactly (a tensor copy, no
arithmetic), so the split model at step 0 reproduces the unsplit model's plans AND confidences bit for bit.

``rank_pairs`` is the one mapping (rank key <- unsplit key); :func:`warm_start` loads the unsplit state with the original names, then copies each pair.
"""
from __future__ import annotations

import re

import torch

DEC = "core.decoder."


def last_layer_index_from_keys(keys) -> int:
    idx = [int(m.group(1)) for k in keys for m in [re.match(re.escape(DEC) + r"layers\.(\d+)\.", k)] if m]
    if not idx:
        raise ValueError("[r10-rl-resume] no core.decoder.layers.<i>.* key in the state_dict: not a refc build")
    return max(idx)


def rank_pairs(keys) -> list:
    """``[(rank_key, source_key), ...]`` for the unsplit key set (sorted by rank key). The source of every rank tensor is the original last-layer tensor."""
    keys = list(keys)
    last = last_layer_index_from_keys(keys)
    rules = ((f"{DEC}layers.{last}.", f"{DEC}rl_rank.layer."),
             (f"{DEC}adaln.{last}.", f"{DEC}rl_rank.adaln."),
             (f"{DEC}r8_mod.proj.{last}.", f"{DEC}rl_rank.r8_proj."))
    out = []
    for k in keys:
        for src_pre, dst_pre in rules:
            if k.startswith(src_pre):
                out.append((dst_pre + k[len(src_pre):], k))
    return sorted(out)


def warm_start(model, unsplit_sd: dict) -> dict:
    """Load ``unsplit_sd`` (an UNSPLIT state_dict) into the SPLIT ``model``: the original names strictly (every unsplit key must exist in the model with the
    same shape), then every rank tensor from its original. Returns ``{"n_loaded", "n_rank", "rank_keys"}``; raises if the model's keys outside the unsplit set
    are not exactly the rank keys (so a missing rank tensor, or an extra one, is loud)."""
    pairs = rank_pairs(unsplit_sd.keys())
    rank_keys = [r for r, _ in pairs]
    res = model.load_state_dict(unsplit_sd, strict=False)
    if list(res.unexpected_keys):
        raise ValueError(f"[r10-rl-resume] the unsplit state_dict has keys the model does not: {sorted(res.unexpected_keys)[:6]}")
    if sorted(res.missing_keys) != sorted(rank_keys):
        raise ValueError("[r10-rl-resume] the model's keys outside the unsplit state_dict are not exactly the rank keys: "
                         f"missing-only-in-state {sorted(set(res.missing_keys) - set(rank_keys))[:6]}, "
                         f"rank keys already in the state {sorted(set(rank_keys) - set(res.missing_keys))[:6]}")
    params = {**dict(model.named_buffers()), **dict(model.named_parameters())}      # a layer's buffers are rank tensors too
    for rk, sk in pairs:
        dst = params[rk]
        with torch.no_grad():
            dst.copy_(unsplit_sd[sk])
    return {"n_loaded": len(unsplit_sd), "n_rank": len(pairs), "rank_keys": rank_keys}


def verify_warm_start(model, unsplit_sd: dict) -> list:
    """Independent check after :func:`warm_start`: every original tensor and every rank tensor equals its source EXACTLY. Returns the offending keys."""
    # compared on the CPU: the model may live on cuda while the checkpoint was read with map_location="cpu" (MEASURED on Thor 2026-12-16: torch.equal across devices
    # RAISED in the first real RL launch, D-R10RL-KTRL-DVB-1).  A device copy is bit-exact, so this is still EXACT equality.
    cur = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    bad = [k for k in unsplit_sd if not torch.equal(cur[k], unsplit_sd[k].detach().cpu())]
    bad += [r for r, s in rank_pairs(unsplit_sd.keys()) if not torch.equal(cur[r], unsplit_sd[s].detach().cpu())]
    return bad
