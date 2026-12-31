"""B-F2 tests (CPU, tiny dims).  Run:  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -p no:cacheprovider test_forecast_head.py   (tanitad venv)
Mutation arm (must be RED):  FORECAST_TEST_MUTANT=1 ... -k w_ego_gradient   -> the head drops the ego term; the W_ego-gradient test FAILS."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from torch import nn

import forecast_head as FH
from forecast_head import AH


def parent_cfg(fut=8, seed=3):
    return AH.VagtConfig(ctx_dim=32, width=32, heads=4, depth=2, n_queries=16, fut_steps=fut, seed=seed)


def fcfg(frames, ego, fut=8, seed=3):
    return FH.ForecastConfig(ctx_dim=32, width=32, heads=4, depth=2, n_queries=16, fut_steps=fut, seed=seed, hist_frames=frames, hist_ego=ego)


def synth_targets(B=4, A=5, fut=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = {"box": torch.cat([torch.rand(B, A, 1, generator=g) * 90 - 25, torch.rand(B, A, 1, generator=g) * 50 - 25,
                           torch.rand(B, A, 2, generator=g) * 3 + 1], -1),
         "yaw": torch.rand(B, A, generator=g) * 6 - 3, "cls": torch.randint(0, 4, (B, A), generator=g),
         "valid": torch.ones(B, A, dtype=torch.bool), "vel": torch.randn(B, A, 2, generator=g) * 3}
    t["fut"] = torch.randn(B, A, fut, 3, generator=g)
    t["fmask"] = torch.rand(B, A, fut, generator=g) > 0.3
    return t


class MutantNoEgo(FH.ForecastHead):
    """deliberate regression: W_ego is built (and registered) but its term is silently dropped from the keys."""

    def keys(self, ctx, ego=None):
        return (ctx + self.e_time[None, :, None, :]).reshape(ctx.shape[0], -1, ctx.shape[3])


def _head(frames=3, ego=1, mutant=False):
    cfg = fcfg(frames, ego)
    if mutant:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            return MutantNoEgo(cfg)
    return FH.build_forecast_head(cfg)


class FrozenTrunk(nn.Module):
    """stand-in for the frozen C1 trunk: raw frame features -> visual_ctx per slot."""

    def __init__(self, d_in=7, d=32):
        super().__init__()
        self.proj = nn.Linear(d_in, d)

    def forward(self, x):                 # x [B,3,T,d_in]
        return self.proj(x)


def grad_probe(head, *, detach=True):
    """one forward + backward of the REAL loss through the head; returns |grad| sums of e_time, W_ego, the other head params and the trunk."""
    torch.manual_seed(0)
    trunk = FrozenTrunk()
    for p in trunk.parameters():
        p.requires_grad_(True)            # ARMED: a leak would show a gradient
    x = torch.randn(4, 3, 6, 7)
    ego = torch.randn(4, 3, 3)
    ctx = trunk(x)
    if detach:
        ctx = ctx.detach()
    pred = head(ctx, ego if head.cfg.hist_ego else None)
    L = AH.vagt_loss(pred, synth_targets())
    L["total"].backward()
    g = lambda p: 0.0 if p.grad is None else float(p.grad.abs().sum())
    named = dict(head.named_parameters())
    return {"e_time": g(named["e_time"]), "w_ego": sum(g(p) for n, p in named.items() if n.startswith("w_ego")),
            "w_ego_weight": g(named["w_ego.weight"]) if "w_ego.weight" in named else None,
            "orig_zero": [n for n, p in named.items() if n != "e_time" and not n.startswith("w_ego") and (p.grad is None or float(p.grad.abs().sum()) == 0.0)],
            "trunk": sum(g(p) for p in trunk.parameters()), "trunk_n_grad": sum(p.grad is not None for p in trunk.parameters())}


def ego_grad_ok(head) -> bool:
    r = grad_probe(head)
    return bool(r["w_ego_weight"] is not None and r["w_ego_weight"] > 0.0 and torch.isfinite(torch.tensor(r["w_ego_weight"])))


# ---------------------------------------------------------------- (a) hist_frames = 0 is the parent head, bit for bit
@pytest.mark.parametrize("fut", [0, 8])
def test_hist0_is_parent_bit_for_bit(fut):
    parent = AH.build_head(parent_cfg(fut))
    child = FH.build_forecast_head(fcfg(0, 0, fut))
    sp, sc = parent.state_dict(), child.state_dict()
    assert list(sp) == list(sc), "parameter names/order differ"
    for k in sp:
        assert torch.equal(sp[k], sc[k]), f"param {k} differs"
    assert [n for n, _ in parent.named_parameters()] == [n for n, _ in child.named_parameters()]
    parent.eval(), child.eval()
    x = torch.randn(3, 20, 32, generator=torch.Generator().manual_seed(9))
    op, oc = parent(x), child(x)
    assert op.keys() == oc.keys()
    for k in op:
        assert torch.equal(op[k], oc[k]), f"output {k} differs"
    f = child.built_facts()
    assert f["n_hist_params"] == 0 and not f["e_time_built"] and not f["w_ego_built"]
    assert f["n_params"] == sum(p.numel() for p in parent.parameters())


def test_hist3_original_parameters_equal_the_parent_at_the_same_seed():
    """the added tensors are built AFTER the parent's, so the parent's own init is untouched by the extension."""
    parent = AH.build_head(parent_cfg())
    sc = FH.build_forecast_head(fcfg(3, 1)).state_dict()
    for k, v in parent.state_dict().items():
        assert torch.equal(v, sc[k]), k


def test_hist0_refuses_history_inputs_and_bad_config():
    h = FH.build_forecast_head(fcfg(0, 0))
    with pytest.raises(ValueError):
        h(torch.randn(2, 3, 6, 32))
    with pytest.raises(ValueError):
        h(torch.randn(2, 6, 32), torch.randn(2, 3, 3))
    for bad in ((2, 1), (3, 2), (0, 1)):
        with pytest.raises(ValueError):
            fcfg(*bad)


def test_hist3_shape_and_input_contract():
    h = FH.build_forecast_head(fcfg(3, 1))
    o = h(torch.randn(2, 3, 6, 32), torch.randn(2, 3, 3))
    assert o["presence_logit"].shape == (2, 16) and o["fut"].shape == (2, 16, 8, 3)
    with pytest.raises(ValueError):
        h(torch.randn(2, 3, 6, 32))                       # ego required
    with pytest.raises(ValueError):
        h(torch.randn(2, 2, 6, 32), torch.randn(2, 2, 3))  # wrong slot count
    with pytest.raises(ValueError):
        h(torch.randn(2, 6, 32), torch.randn(2, 3, 3))    # un-stacked ctx
    h0 = FH.build_forecast_head(fcfg(3, 0))
    assert h0.w_ego is None
    with pytest.raises(ValueError):
        h0(torch.randn(2, 3, 6, 32), torch.randn(2, 3, 3))


def test_keys_are_slot_ordered_and_carry_time_and_ego():
    h = FH.build_forecast_head(fcfg(3, 1))
    ctx = torch.zeros(1, 3, 2, 32)
    ego = torch.randn(1, 3, 3)
    k = h.keys(ctx, ego).reshape(1, 3, 2, 32)
    for t in range(3):
        assert torch.allclose(k[0, t, 0], h.e_time[t] + h.w_ego(ego[0, t]), atol=1e-6)
    k2 = h.keys(ctx, ego[:, [0, 2, 1]])
    assert not torch.allclose(k, k2.reshape(1, 3, 2, 32))


# ---------------------------------------------------------------- (b) gradients, with the zero control
def test_new_params_get_finite_nonzero_grads_and_trunk_exactly_zero():
    r = grad_probe(_head())
    assert r["e_time"] > 0.0 and torch.isfinite(torch.tensor(r["e_time"]))
    assert r["w_ego"] > 0.0 and torch.isfinite(torch.tensor(r["w_ego"]))
    assert r["orig_zero"] == [], f"original head params with zero/None grad: {r['orig_zero']}"
    assert r["trunk"] == 0.0 and r["trunk_n_grad"] == 0        # CONTROL: exactly 0.0 (detached frozen trunk)


def test_positive_control_trunk_gets_a_gradient_when_attached():
    r = grad_probe(_head(), detach=False)
    assert r["trunk"] > 0.0 and r["trunk_n_grad"] > 0           # proves the zero reading above is a reading


# ---------------------------------------------------------------- (c) mutation: dropping the ego term must turn the W_ego test RED
def test_w_ego_gradient_nonzero():
    """THE W_ego gradient test.  With FORECAST_TEST_MUTANT=1 the head drops the ego term and this test must FAIL (recorded RED)."""
    head = _head(mutant=os.environ.get("FORECAST_TEST_MUTANT") == "1")
    assert ego_grad_ok(head), "W_ego receives no gradient"


def test_mutant_is_caught_by_the_same_predicate():
    assert ego_grad_ok(_head())
    assert not ego_grad_ok(_head(mutant=True))
    r = grad_probe(_head(mutant=True))
    assert r["w_ego_weight"] == 0.0 and r["e_time"] > 0.0       # the mutant only loses the ego path


def test_param_counts_at_ctx_256():
    f = FH.build_forecast_head(FH.ForecastConfig(hist_frames=3, hist_ego=1)).built_facts()
    base = AH.build_head(AH.VagtConfig()).built_facts()["n_params"]
    assert f["n_hist_params"] == 768 + 1024 == 1792
    assert f["n_params"] == base + 1792
    assert FH.build_forecast_head(FH.ForecastConfig(hist_frames=3, hist_ego=0)).built_facts()["n_hist_params"] == 768


def test_build_does_not_touch_global_rng():
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    FH.build_forecast_head(fcfg(3, 1))
    assert torch.equal(a, torch.rand(3))
