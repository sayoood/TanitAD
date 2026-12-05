import dataclasses

import numpy as np
import pytest
import torch

import l7ns4_head as H
from conftest import make_cfg, synth


def test_cfg_refuses_unknown_missing_and_attribute_add():
    c = make_cfg()
    d = {f.name: getattr(c, f.name) for f in dataclasses.fields(c)}
    with pytest.raises(ValueError):
        H.HeadCfg.from_dict({**d, "bogus": 1})
    with pytest.raises(ValueError):
        H.HeadCfg.from_dict({k: v for k, v in d.items() if k != "w_ep"})
    with pytest.raises((AttributeError, TypeError)):
        c.bogus = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.lr = 1.0


def test_param_count_is_about_a_third_of_a_million():
    m = H.Head(make_cfg(hidden1=512, hidden2=256), np.zeros(407, np.float32), np.ones(407, np.float32))
    n = sum(p.numel() for p in m.parameters())
    assert 330_000 < n < 350_000, n


def test_qfl_numeric_pin():
    # logit 0 -> p 0.5; target 1: |1-.5|^2 * -log(.5) = .25 * 0.693147
    v = H.qfl(torch.zeros(1), torch.ones(1), 2.0).item()
    assert abs(v - 0.25 * np.log(2)) < 1e-6
    # perfect prediction -> ~0
    assert H.qfl(torch.tensor([30.0]), torch.ones(1)).item() < 1e-9


def test_aggregator_formula_and_true_subscores():
    Y = np.array([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 0, 1, .5], [.5, 1, 1, 0, 0]], np.float64)
    p = H.expected_pdms(Y)
    assert np.allclose(p, [1.0, 0.0, (0 + 2 + 2.5) / 12, 0.5 * (5 + 0 + 0) / 12])


def test_aggregator_swap_mutation_is_detected():
    Y = np.array([[1, 1, 1, 1, .2]], np.float64)
    good = H.expected_pdms(Y)[0]
    swapped = (Y[0, 0] * Y[0, 1] * (5 * Y[0, 4] + 2 * Y[0, 3] + 5 * Y[0, 2]) / 12)
    assert abs(good - (5 + 2 + 1) / 12) < 1e-12 and abs(good - swapped) < 1e-12   # TTC and EP weigh 5:5, so the swap is identical here ...
    Y2 = np.array([[1, 1, 1, .0, .2]], np.float64)
    swap2 = (Y2[0, 0] * Y2[0, 1] * (5 * Y2[0, 4] + 2 * Y2[0, 3] + 5 * Y2[0, 2]) / 12)
    assert abs(H.expected_pdms(Y2)[0] - swap2) < 1e-12                              # ... and C vs TTC is the real discriminator:
    wrong = Y2[0, 0] * Y2[0, 1] * (5 * Y2[0, 3] + 2 * Y2[0, 2] + 5 * Y2[0, 4]) / 12
    assert abs(H.expected_pdms(Y2)[0] - wrong) > 1e-3


def test_pick_inf_is_own_and_switch_needs_margin_and_ties_keep_rank():
    S = np.array([[0.5, 0.9, 0.9], [0.5, 0.52, 0.1], [0.3, 0.3, 0.3]])
    v = np.ones_like(S, bool)
    own = np.zeros(3, np.int64)
    assert (H.pick_positions(S, v, float("inf"), own) == own).all()
    p = H.pick_positions(S, v, 0.05, own)
    assert p.tolist() == [1, 0, 0]               # token 0: tie 0.9 / 0.9 -> the better rank (position 1); token 1: gain 0.02 <= m -> own
    v2 = v.copy()
    v2[0, 1] = False
    assert H.pick_positions(S, v2, 0.0, own)[0] == 2   # never picks an invalid position


def test_fit_is_deterministic_and_learns_a_signal():
    X, Y, valid, _ = synth(48, 6)
    c = make_cfg(epochs=6, saved_epochs=(0, 6), batch_tokens=8, lr=5e-3)
    a, b = H.fit_head(c, X, Y, valid, 3), H.fit_head(c, X, Y, valid, 3)
    for k in a[6]:
        assert a[6][k].numpy().tobytes() == b[6][k].numpy().tobytes()
    P0 = H.predict_probs(H.build_model(c, a[0]), X)[..., 0]
    P6 = H.predict_probs(H.build_model(c, a[6]), X)[..., 0]
    err = lambda P: float(np.abs(P - Y[..., 0]).mean())   # noqa: E731
    assert err(P6) < err(P0)
