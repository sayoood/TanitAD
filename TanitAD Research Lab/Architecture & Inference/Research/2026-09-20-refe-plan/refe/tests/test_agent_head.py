"""Tests of VagtHead + vagt_loss (CPU).  Run:  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q test_agent_head.py  (tanitad venv)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

import agent_head as AH


def small_cfg(fut=0):
    return AH.VagtConfig(ctx_dim=32, width=32, heads=4, depth=2, n_queries=16, fut_steps=fut, seed=1)


def synth_targets(B=4, A=5, fut=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = {"box": torch.cat([torch.rand(B, A, 1, generator=g) * 90 - 25, torch.rand(B, A, 1, generator=g) * 50 - 25,
                           torch.rand(B, A, 2, generator=g) * 3 + 1], -1),
         "yaw": torch.rand(B, A, generator=g) * 6 - 3, "cls": torch.randint(0, 4, (B, A), generator=g),
         "valid": torch.ones(B, A, dtype=torch.bool), "vel": torch.randn(B, A, 2, generator=g) * 3}
    t["valid"][0, 3:] = False
    if fut:
        t["fut"] = torch.randn(B, A, fut, 3, generator=g)
        t["fmask"] = torch.rand(B, A, fut, generator=g) > 0.3
    return t


def test_shapes_and_ranges():
    for fut in (0, 8):
        h = AH.build_head(small_cfg(fut))
        o = h(torch.randn(3, 20, 32))
        assert o["presence_logit"].shape == (3, 16) and o["cls_logits"].shape == (3, 16, 4) and o["box"].shape == (3, 16, 4)
        assert o["yaw_vec"].shape == (3, 16, 2) and o["vel"].shape == (3, 16, 2)
        assert ("fut" in o) == (fut > 0)
        if fut:
            assert o["fut"].shape == (3, 16, 8, 3)
        assert (o["box"][..., 0] >= AH.X0).all() and (o["box"][..., 0] < AH.X1).all()
        assert (o["box"][..., 1] >= AH.Y0).all() and (o["box"][..., 1] < AH.Y1).all()
        assert (o["box"][..., 2:] > 0).all()
        assert torch.allclose(o["yaw_vec"].norm(dim=-1), torch.ones(3, 16), atol=1e-5)


def test_real_size_params_and_facts():
    h = AH.build_head(AH.VagtConfig())
    f = h.built_facts()
    assert f["n_queries"] == 64 and f["depth"] == 2 and f["width"] == 256 and f["heads"] == 8 and f["ctx_dim"] == 256
    assert f["fut_steps"] == 0 and not f["fut_head_built"]
    o = h(torch.randn(1, 40, 256))
    assert o["presence_logit"].shape == (1, 64)
    assert AH.build_head(AH.VagtConfig(fut_steps=8)).built_facts()["fut_steps"] == 8


def test_seeded_build_is_deterministic_and_does_not_touch_global_rng():
    torch.manual_seed(5)
    a = torch.rand(1)
    torch.manual_seed(5)
    h1 = AH.build_head(small_cfg())
    b = torch.rand(1)
    assert torch.equal(a, b), "building the head consumed the global RNG"
    h2 = AH.build_head(small_cfg())
    assert all(torch.equal(p, q) for p, q in zip(h1.parameters(), h2.parameters()))


def test_loss_terms_finite_and_counted():
    for fut in (0, 8):
        h = AH.build_head(small_cfg(fut))
        p = h(torch.randn(4, 20, 32))
        L = AH.vagt_loss(p, synth_targets(fut=fut))
        for k in ("total", "exist", "cls", "box", "yaw", "vel") + (("fut",) if fut else ()):
            assert torch.isfinite(L[k]), k
        assert L["n_matched"] == 4 * 5 - 2 and L["n_dropped"] == 0
        assert L["n"]["fut"] > 0 if fut else True


def test_uses_agent_slots_matcher():
    from tanitad.models import agent_slots as AS
    calls = []
    orig = AS.match_slots
    AS.match_slots = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        AH.vagt_loss(AH.build_head(small_cfg())(torch.randn(2, 10, 32)), synth_targets(B=2))
    finally:
        AS.match_slots = orig
    assert calls, "vagt_loss did not go through agent_slots.match_slots"


def test_surplus_targets_dropped_and_counted():
    h = AH.build_head(small_cfg())          # 16 queries
    t = synth_targets(B=1, A=20)
    t["valid"][:] = True
    L = AH.vagt_loss(h(torch.randn(1, 10, 32)), t)
    assert L["n_target"] == 20 and L["n_dropped"] == 4 and L["n_matched"] == 16


def test_empty_targets_zero_terms_with_counts():
    h = AH.build_head(small_cfg())
    t = synth_targets(B=2)
    t["valid"][:] = False
    L = AH.vagt_loss(h(torch.randn(2, 10, 32)), t)
    assert L["n_matched"] == 0 and float(L["box"]) == 0.0 and L["n"]["box"] == 0 and torch.isfinite(L["total"])


def test_training_lowers_loss_and_permuted_targets_raise_it():
    """(a) deliberate-regression arm: after fitting a fixed (ctx, targets) pair, the SAME head on PERMUTED targets must have a higher loss."""
    torch.manual_seed(0)
    h = AH.build_head(small_cfg())
    ctx = torch.randn(4, 20, 32)
    t = synth_targets()
    opt = torch.optim.AdamW(h.parameters(), lr=3e-3)
    first = None
    for _ in range(120):
        L = AH.vagt_loss(h(ctx), t)
        first = first if first is not None else float(L["total"])
        opt.zero_grad()
        L["total"].backward()
        opt.step()
    h.eval()
    with torch.no_grad():
        good = float(AH.vagt_loss(h(ctx), t)["total"])
        bad = float(AH.vagt_loss(h(ctx), AH.permute_targets(t, 3))["total"])
    assert good < 0.6 * first, (first, good)
    assert bad > good + 0.1, f"permuted-target arm must raise the loss: good {good} bad {bad}"


def _frozen_trunk():
    trunk = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 32))
    for p in trunk.parameters():
        p.requires_grad_(False)
    return trunk


def _probe(head, trunk, t, *, detach=True):
    """grad probe: the trunk is ARMED (requires_grad True) so a leak could show; ctx detached = the real path, not detached = the positive control."""
    for p in trunk.parameters():
        p.requires_grad_(True)
        p.grad = None
    head.zero_grad(set_to_none=True)
    try:
        ctx = trunk(torch.randn(4, 20, 8))
        ctx = ctx.detach() if detach else ctx
        AH.vagt_loss(head(ctx), t)["total"].backward()
        hg = {n: p.grad for n, p in head.named_parameters()}
        tg = [p.grad for p in trunk.parameters() if p.grad is not None]
        return hg, float(max((g.abs().max() for g in tg), default=torch.zeros(()))), len(tg)
    finally:
        for p in trunk.parameters():
            p.requires_grad_(False)
            p.grad = None


@pytest.mark.parametrize("fut", [0, 8])
def test_gradient_probe_head_nonzero_trunk_exactly_zero(fut):
    """(b) every head parameter gets a non-zero gradient; the frozen trunk gets EXACTLY 0.0; and the positive control (ctx left attached)
    gives the armed trunk a non-zero gradient, proving the zero reading is a reading."""
    torch.manual_seed(0)
    head, trunk, t = AH.build_head(small_cfg(fut)), _frozen_trunk(), synth_targets(fut=fut)
    hg, trunk_max, n_trunk = _probe(head, trunk, t, detach=True)
    dead = [n for n, g in hg.items() if g is None or float(g.abs().sum()) == 0.0]
    assert not dead, f"head parameters without gradient: {dead}"
    assert n_trunk == 0 and trunk_max == 0.0
    _, pos_max, pos_n = _probe(head, trunk, t, detach=False)
    assert pos_n > 0 and pos_max > 0.0, "positive control: an attached ctx must reach the armed trunk"


def test_gradient_probe_mutation_head_detached_goes_red():
    """mutation: detach the head's output -> the head-gradient assertion must NOT hold (the check is not a comment)."""
    head, trunk, t = AH.build_head(small_cfg()), _frozen_trunk(), synth_targets()
    head.zero_grad(set_to_none=True)
    p = head(trunk(torch.randn(4, 20, 8)).detach())
    p = {k: v.detach() for k, v in p.items()}
    L = AH.vagt_loss(p, t)
    assert not L["total"].requires_grad
    assert all(q.grad is None for q in head.parameters())


def test_zero_loss_weights_give_exactly_zero_grads():
    """control: all loss weights 0 -> gradient tensors exist and are EXACTLY 0.0 (the probe reads zero when the loss is off)."""
    head, t = AH.build_head(small_cfg()), synth_targets()
    z = AH.VagtLossWeights(exist=0.0, cls=0.0, box=0.0, yaw=0.0, vel=0.0, fut=0.0)
    AH.vagt_loss(head(torch.randn(4, 20, 32)), t, z)["total"].backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) == 0.0 for p in head.parameters())


def test_forward_takes_exactly_one_tensor():
    import inspect
    assert list(inspect.signature(AH.VagtHead.forward).parameters) == ["self", "ctx"]


def test_class_map():
    assert AH.map_store_cls(torch.tensor([0, 1, 2, 3, 4, 5, 6])).tolist() == [0, 1, 2, 3, 3, 3, 3]
