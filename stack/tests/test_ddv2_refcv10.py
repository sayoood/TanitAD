"""R10-RL WP1: the refcv8+ sampler binding (`tanitad.rl.ddv2_refcv10`), its exploration log-probability and its advantage rules.

CPU only, on a REAL `RefCV3Model` built by `_refcv8_rig` (tiny: 3 scenes, 20 base anchors + 8 allocated [+ 20 prior-free]),
with the tactical conditioning FORCED OPEN (the zero-init modulation and control heads are re-drawn non-zero, exactly as
`raw/hop_check.py` does).  Every expectation is a literal or an independent recomputation, never an expression over the code under test.
Each hop of design sec. 4 has a MUTATION (env `R10RL_BIND_MUTATE`) that must turn parity RED.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
import torch

import _refcv8_rig as R
from tanitad.rl import ddv2_refcv10 as V
from tanitad.rl import ddv2_rl as D
from tanitad.rl import pdm_proxy as P


def _open(m, seed=0):
    """Force the conditioning open: a fresh build has zero-init r8_mod and zero-init control heads."""
    dec = m.core.decoder
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in dec.r8_mod.parameters():
            p.add_(0.05)
        for h in dec.cascade.control_heads:
            h.weight.copy_(torch.randn(h.weight.shape, generator=g) * 0.02)
    m.eval()


def _build(prior_free: bool):
    T = R.trainer()
    kw = {"prior_free_group": True} if prior_free else {}
    cfg, m = R.build(T, True, n_alloc=8, **kw)
    _open(m)
    bt = R.batch(cfg)
    dec = m.core.decoder
    with V.capture_sampler_inputs(dec) as recs:
        out = R.forward(cfg, m, bt)
    return cfg, m, dec, bt, out, recs[0]


@pytest.fixture(scope="module")
def a1x():
    """A1X-C-shaped: base + allocated, NO prior-free group (x0_offset is None)."""
    return _build(False)


@pytest.fixture(scope="module")
def pf():
    """With the X2b prior-free group: x0_offset is a real tensor, 20 + 8 + 20 candidates."""
    return _build(True)


@pytest.fixture
def mutate(monkeypatch):
    def set_(name):
        monkeypatch.setenv(V.MUTATE_ENV, name)
    return set_


# --------------------------------------------------------------------------- #
# H1: the capture                                                               #
# --------------------------------------------------------------------------- #
def test_capture_records_the_refcv8_arguments(a1x, pf):
    for cfg, m, dec, bt, out, r in (a1x, pf):
        assert r.cand_src is not None and r.cand_src.shape == (3, r.n_total)
        assert r.state.phi is not None and r.state.phi.shape[:2] == (3, r.n_total)
        assert r.state.split_nb == 20 and r.n_total > 20
        assert r.prior is not None and r.t_noise == 8                      # sampler_infer_t, literal of the rig
        assert r.eps.shape == r.x0_n.shape == (3, r.n_total, 8, 2)
    assert a1x[5].x0_offset is None and a1x[5].n_total == 28
    assert pf[5].x0_offset is not None and pf[5].n_total == 48 and float(pf[5].x0_offset.abs().max()) > 0.1


def test_the_forward_clears_exactly_the_state_the_binding_captures(a1x):
    cfg, m, dec, bt, out, r = a1x
    assert dec._r8_phi is None and dec._r8_split_nb is None and dec._r10_goal is None and dec._r8_last_q is None
    assert r.last_q is not None and r.last_q.shape[:2] == (3, 28)          # the OUTPUT state, kept before the forward cleared it


def test_old_refcv7_hook_would_raise_a_typeerror_on_this_build(a1x):
    """H1 as MEASURED: a hook with the refcv7 signature (no cand_src / x0_offset) fails loudly on a refcv8+ forward."""
    cfg, m, dec, bt, out, r = a1x
    orig = dec._sample

    def old_hook(kv, cond, bank, v_ms, steps, agents=None, agent_pad=None, agent_pos=None, bev=None, prior=None):
        return orig(kv, cond, bank, v_ms, steps, agents, agent_pad, agent_pos, bev, prior=prior)
    dec._sample = old_hook
    try:
        with pytest.raises(TypeError):
            R.forward(cfg, m, bt)
    finally:
        del dec._sample


def test_capture_restores_the_sampler_and_the_schedule(a1x):
    cfg, m, dec, bt, out, r = a1x
    assert "_sample" not in dec.__dict__ and "add_noise" not in dec.sched.__dict__


def test_capture_refuses_a_train_mode_decoder(a1x):
    cfg, m, dec, bt, out, r = a1x
    dec.train(True)
    try:
        with pytest.raises(V.Ddv2V10Error):
            with V.capture_sampler_inputs(dec):
                pass
    finally:
        dec.eval()


# --------------------------------------------------------------------------- #
# H2: the start state                                                           #
# --------------------------------------------------------------------------- #
def test_start_state_covers_every_candidate_and_equals_the_captured_one_bit_for_bit(a1x, pf):
    for cfg, m, dec, bt, out, r in (a1x, pf):
        x0 = V.start_state(dec, 3, r.bank.dtype, r.cand_src, r.x0_offset, r.n_total)
        assert x0.shape[1] == r.n_total and torch.equal(x0, r.x0_n)


def test_the_117_base_only_start_state_is_what_the_old_binding_built(a1x):
    cfg, m, dec, bt, out, r = a1x
    base = dec.anchor_control_seq(3, r.bank.dtype) / r.bank.new_tensor(tuple(dec.cfg.control_norm))
    assert base.shape[1] == 20 and r.n_total == 28            # refcv7's anchor_state: 20 of 28 candidates (the tiny-model H2 count)


# --------------------------------------------------------------------------- #
# parity and the four mutations (design sec. 4, 10)                             #
# --------------------------------------------------------------------------- #
def test_parity_zero_exploration_reproduces_the_full_fan_bit_for_bit(a1x, pf):
    for cfg, m, dec, bt, out, r in (a1x, pf):
        assert torch.equal(V.deployed_fan(r), out["anchor_traj"])           # the reference IS the model's own emitted fan
        rep = V.parity_report(dec, r)
        assert rep["ok"] and rep["n_wrong"] == 0 and rep["max_abs"] == 0.0 and rep["n_total"] == 3 * r.n_total
        # the recorded final state rolled by hand equals the emitted fan too
        rec = V.run_chain(dec, r, V.Layout.full_of(r))
        assert torch.equal(rec.fan, out["anchor_traj"])


@pytest.mark.parametrize("name", ["drop_phi", "drop_split", "base_only"])
def test_each_hop_regression_turns_parity_red_on_a1x(a1x, mutate, name):
    cfg, m, dec, bt, out, r = a1x
    assert V.parity_report(dec, r)["ok"]                                    # the control: green without the mutation
    mutate(name)
    rep = V.parity_report(dec, r)
    assert rep["ok"] is False and (rep["n_wrong"] is None or rep["n_wrong"] > 0)


def test_dropping_the_offset_turns_parity_red_on_the_prior_free_build(pf, mutate):
    cfg, m, dec, bt, out, r = pf
    assert V.parity_report(dec, r)["ok"]
    mutate("drop_offset")
    rep = V.parity_report(dec, r)
    assert rep["ok"] is False and rep["n_wrong"] > 0 and rep["max_abs"] > 1.0   # the offset is metres of plan, not rounding


def test_dropping_the_offset_is_invisible_where_the_offset_is_none(a1x, mutate):
    """A1X-C builds no prior-free group, so its x0_offset is None: that mutation cannot bite there (declared, not hidden)."""
    cfg, m, dec, bt, out, r = a1x
    mutate("drop_offset")
    assert V.parity_report(dec, r)["ok"]


def test_a_redrive_outside_bind_state_raises_never_runs_silently(a1x):
    cfg, m, dec, bt, out, r = a1x
    with V.bind_state(dec, r, V.Layout.full_of(r)) as bound:
        pass                                                                 # state restored (cleared) on exit, as after a forward
    fn = V.make_x0_fn(dec, r, bound)
    x = r.x0_n
    with pytest.raises(V.Ddv2V10Error, match="H3"):
        fn(x, 10)


def test_a_redrive_with_phi_removed_raises_without_the_mutation(a1x):
    cfg, m, dec, bt, out, r = a1x
    with V.bind_state(dec, r, V.Layout.full_of(r)) as bound:
        saved = dec._r8_phi
        dec._r8_phi = None
        fn = V.make_x0_fn(dec, r, bound)
        try:
            with pytest.raises(V.Ddv2V10Error, match="phi"):
                fn(r.x0_n, 10)
        finally:
            dec._r8_phi = saved


def test_a_refcv8_candidate_set_without_phi_is_refused_at_capture(a1x):
    cfg, m, dec, bt, out, r = a1x
    with V.capture_sampler_inputs(dec) as _recs:
        hook = dec._sample

        def strip(*a, **k):
            dec._r8_phi = None                                               # the lost-phi defect, arriving before the sampler
            return hook(*a, **k)
        dec._sample = strip
        try:
            with pytest.raises(V.Ddv2V10Error, match="phi"):
                R.forward(cfg, m, bt)
        finally:                                                             # the aborted forward never reached its clearing lines
            dec._r8_phi = dec._r8_split_nb = dec._r10_goal = dec._r8_last_q = None
    assert "_sample" not in dec.__dict__


def test_unknown_mutation_name_is_refused(a1x, mutate):
    cfg, m, dec, bt, out, r = a1x
    mutate("nonsense")
    with pytest.raises(V.Ddv2V10Error):
        V.parity_report(dec, r)


# --------------------------------------------------------------------------- #
# layouts: the sampled subset                                                   #
# --------------------------------------------------------------------------- #
def test_subset_layout_at_zero_exploration_matches_the_deployed_candidates(a1x):
    cfg, m, dec, bt, out, r = a1x
    cols = torch.tensor([[27, 3, 3, 21, 0, 0], [5, 5, 24, 24, 10, 20], [1, 2, 3, 4, 25, 26]])
    rec = V.run_chain(dec, r, V.Layout.subset(cols))
    ref = torch.stack([out["anchor_traj"][b, cols[b]] for b in range(3)])
    assert rec.fan.shape == ref.shape
    assert float((rec.fan - ref).abs().max()) < 1e-4                          # one-pass decode: GEMM shapes differ (refc.py:2824)
    assert torch.equal(rec.fan[0, 1], rec.fan[0, 2]) and torch.equal(rec.fan[1, 0], rec.fan[1, 1])   # G copies are identical


def test_subset_bind_slices_phi_and_drops_the_split_index(a1x):
    cfg, m, dec, bt, out, r = a1x
    cols = torch.tensor([[27, 3], [5, 5], [1, 2]])
    with V.bind_state(dec, r, V.Layout.subset(cols)) as bound:
        assert dec._r8_split_nb is None and dec._r8_phi.shape[:2] == (3, 2)
        assert torch.equal(dec._r8_phi[0, 0], r.state.phi[0, 27])
    assert dec._r8_phi is None and dec._r8_split_nb is None                  # restored to what a finished forward leaves


# --------------------------------------------------------------------------- #
# exploration and its log-probability                                           #
# --------------------------------------------------------------------------- #
def test_doses_are_the_three_literals_and_move_the_plan_as_designed():
    assert [(d.sigma_lon, d.sigma_lat) for d in V.DOSES] == [(0.0625, 0.025), (0.125, 0.05), (0.25, 0.10)]
    assert [d.plan_shift_4s() for d in V.DOSES] == [(0.5, 0.2), (1.0, 0.4), (2.0, 0.8)]


def test_gaussian2d_logprob_against_the_closed_form():
    d = torch.tensor([[0.3, -0.2], [0.0, 0.0], [1.0, 2.0]], dtype=torch.float64)
    s = torch.tensor([0.5, 0.25], dtype=torch.float64)
    got = V.gaussian2d_logprob(d, s).numpy()
    want = []
    for a, b in d.numpy():
        want.append(-0.5 * (a / 0.5) ** 2 - 0.5 * (b / 0.25) ** 2 - math.log(0.5) - math.log(0.25) - math.log(2 * math.pi))
    assert np.allclose(got, want, atol=1e-12, rtol=0)
    # normalisation: the density integrates to 1 on a grid (an independent check of the constant)
    xs = np.linspace(-6, 6, 1201)
    gx, gy = np.meshgrid(xs * 0.5, xs * 0.25)
    dens = np.exp(V.gaussian2d_logprob(torch.tensor(np.stack([gx, gy], -1)), s).numpy())
    assert abs(dens.sum() * (xs[1] - xs[0]) * 0.5 * (xs[1] - xs[0]) * 0.25 - 1.0) < 1e-3


def test_logprob_gradient_against_finite_differences():
    torch.manual_seed(0)
    mean = torch.randn(2, 3, 4, 2, dtype=torch.float64, requires_grad=True)
    sample = (mean.detach() + torch.randn(2, 3, 1, 2, dtype=torch.float64) * 0.3).expand(2, 3, 4, 2).contiguous()
    s = torch.tensor([0.4, 0.2], dtype=torch.float64)

    def f(mu):
        return V.gaussian2d_logprob(V.slot_mean_residual(sample, mu), s).sum()
    f(mean).backward()
    g = mean.grad.clone()
    h = 1e-6
    for idx in [(0, 0, 0, 0), (1, 2, 3, 1), (0, 1, 2, 0), (1, 0, 1, 1)]:
        a, b = mean.detach().clone(), mean.detach().clone()
        a[idx] += h
        b[idx] -= h
        fd = (f(a) - f(b)) / (2 * h)
        assert abs(float(fd) - float(g[idx])) < 1e-6


def test_exploration_is_one_constant_offset_per_chain_and_step(a1x):
    cfg, m, dec, bt, out, r = a1x
    cols = torch.tensor([[1, 2, 3, 4]] * 3)
    z = V.draw_std_normals(3, 4, 2, torch.Generator().manual_seed(3))
    e = V.offsets_from_std(z, V.DOSES[1], dec.cfg.control_norm)
    assert torch.allclose(e[..., 0], z[..., 0] * (0.125 / 4.0)) and torch.allclose(e[..., 1], z[..., 1] * (0.05 / 3.0))
    rec = V.run_chain(dec, r, V.Layout.subset(cols), e)
    for k in range(2):
        d = rec.sample[k] - rec.mean[k]
        assert torch.allclose(d, e[:, :, k, :][:, :, None, :].expand_as(d), atol=1e-6)       # constant over the S slots
        assert float((d - d[:, :, :1]).abs().max()) < 1e-6
    zero = V.run_chain(dec, r, V.Layout.subset(cols))
    assert float((rec.fan - zero.fan).abs().max()) > 0.01                                      # the offsets do move the plan


def test_chain_logprob_equals_the_closed_form_of_the_draw_and_its_gradient_reaches_the_generator(a1x):
    cfg, m, dec, bt, out, r = a1x
    cols = torch.tensor([[1, 2, 3, 22]] * 3)
    lay = V.Layout.subset(cols)
    dose = V.DOSES[2]
    z = V.draw_std_normals(3, 4, 2, torch.Generator().manual_seed(11))
    e = V.offsets_from_std(z, dose, dec.cfg.control_norm)
    rec = V.run_chain(dec, r, lay, e)
    m.zero_grad(set_to_none=True)
    with torch.enable_grad():
        lp = V.chain_logprob(dec, r, lay, rec, dose)
    assert lp.shape == (3, 4, 2)
    sig = np.array([0.25 / 4.0, 0.10 / 3.0])
    want = -0.5 * (z.numpy() ** 2).sum(-1) - np.log(sig).sum() - math.log(2 * math.pi)
    assert np.allclose(lp.detach().numpy(), want, atol=2e-4)              # at the roll-out parameters d == e: the density of the draw
    lp.sum().backward()
    head = dec.cascade.control_heads[-1].weight
    assert head.grad is not None and float(head.grad.abs().sum()) > 0.0
    # a parameter that cannot reach the emitted sample reads exactly 0 / None (the control the nonzero reading needs)
    assert dec.offset_head.weight.grad is None or float(dec.offset_head.weight.grad.abs().sum()) == 0.0


def test_chain_logprob_finite_difference_on_a_real_parameter(a1x):
    cfg, m, dec, bt, out, r = a1x
    cols = torch.tensor([[1, 2, 3, 22]] * 3)
    lay = V.Layout.subset(cols)
    dose = V.DOSES[2]
    e = V.offsets_from_std(V.draw_std_normals(3, 4, 2, torch.Generator().manual_seed(5)), dose, dec.cfg.control_norm)
    rec = V.run_chain(dec, r, lay, e)
    w = dec.cascade.control_heads[-1].weight
    m.zero_grad(set_to_none=True)
    with torch.enable_grad():
        V.chain_logprob(dec, r, lay, rec, dose).sum().backward()
    idx = (0, 0)
    g = float(w.grad[idx])
    h = 1e-3
    vals = []
    for sgn in (+1, -1):
        with torch.no_grad():
            w[idx] += sgn * h
        with torch.no_grad():
            vals.append(float(V.chain_logprob(dec, r, lay, rec, dose).sum()))
        with torch.no_grad():
            w[idx] -= sgn * h
    fd = (vals[0] - vals[1]) / (2 * h)
    assert abs(fd - g) <= 0.02 * max(abs(g), 1e-3) + 1e-3, (fd, g)


def test_zero_exploration_logprob_is_the_same_constant_for_every_chain(a1x):
    cfg, m, dec, bt, out, r = a1x
    lay = V.Layout.subset(torch.tensor([[1, 2, 3, 4]] * 3))
    rec = V.run_chain(dec, r, lay)
    with torch.no_grad():
        lp = V.chain_logprob(dec, r, lay, rec, V.DOSES[0])
    sig = np.array([0.0625 / 4.0, 0.025 / 3.0])
    assert np.allclose(lp.numpy(), -np.log(sig).sum() - math.log(2 * math.pi), atol=1e-4)


# --------------------------------------------------------------------------- #
# rewards and the advantage (design sec. 5.3, 10)                               #
# --------------------------------------------------------------------------- #
def _terms(b=1, k=2, g=4, val=1.0):
    t = torch.full((b, k, g, 5), val)
    return t


def test_pdms_from_terms_literals_and_against_the_library():
    t = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 0.5, 0.8, 0.6, 0.9]])
    got = V.pdms_from_terms(t)
    assert torch.allclose(got, torch.tensor([1.0, 7.0 / 12.0, 0.0, 0.5 * (4.0 + 4.5 + 1.2) / 12.0]), atol=1e-7)
    lib = P.pdms(t[:, 0], t[:, 1], t[:, 4], t[:, 2], t[:, 3])
    assert torch.allclose(got, lib, atol=1e-7)


def test_veto_fires_on_nc_dac_and_ttc():
    t = torch.ones(3, 5)
    t[0, 0] = 0.0
    t[1, 1] = 0.0
    t[2, 2] = 0.0
    assert V.veto_mask(t).tolist() == [True, True, True]
    assert V.veto_mask(torch.ones(1, 5)).tolist() == [False]
    ep_low = torch.ones(1, 5)
    ep_low[0, 4] = 0.0
    assert V.veto_mask(ep_low).tolist() == [False]                              # EP / comfort never veto


def test_a_ttc_failure_gets_a_negative_signal_here_and_none_in_the_released_form():
    reward = torch.tensor([[[0.95, 0.80, 0.80, 0.80]]])
    terms = torch.ones(1, 1, 4, 5)
    terms[0, 0, 1, 2] = 0.0                                                      # sample 1: TTC fails, NC and DAC fine
    human = torch.tensor([0.5])
    mine = V.proposed_advantage(reward, terms, use_bar=True, use_terms=False, reward_human=human)
    assert float(mine["advantage"][0, 0, 1]) == -1.0
    nc_dac_fail = (terms[..., 0] < 1) | (terms[..., 1] < 1)
    rel = D.intra_anchor_advantage(reward.permute(0, 2, 1), human, nc_dac_fail.permute(0, 2, 1))["advantage"]   # released layout [B, G, N]
    assert float(rel[0, 1, 0]) == 0.0                                            # the released rule: no veto on TTC -> clamped to 0


def test_centre_only_no_division_by_the_group_std():
    reward = torch.tensor([[[0.900, 0.910, 0.900, 0.910]]])
    adv = V.proposed_advantage(reward, _terms(1, 1), use_bar=False, use_terms=False)["advantage"]
    assert torch.allclose(adv, torch.tensor([[[0.0, 0.005, 0.0, 0.005]]]), atol=1e-7)     # PDMS units, not ~1.0 as after / std
    rel = D.intra_anchor_advantage(reward.permute(0, 2, 1), torch.tensor([0.0]), torch.zeros(1, 4, 1, dtype=torch.bool))["advantage"]
    assert float(rel.max()) > 0.5                                                 # the released form blows a 0.01 gap up to ~0.87


def test_equal_rewards_with_the_veto_off_give_exactly_zero_and_with_it_on_do_not():
    reward = torch.full((2, 3, 4), 0.7)
    terms = _terms(2, 3)
    terms[0, 1, 2, 2] = 0.0                                                       # one TTC failure
    off = V.proposed_advantage(reward, terms, use_bar=False, use_terms=False, veto=False)
    assert float(off["advantage"].abs().max()) == 0.0 and float(off["frac_nonzero"]) == 0.0
    on = V.proposed_advantage(reward, terms, use_bar=False, use_terms=False, veto=True)
    assert float(on["advantage"][0, 1, 2]) == -1.0 and int((on["advantage"] != 0).sum()) == 1


def test_a_bar_above_every_reward_gives_exactly_zero_with_the_veto_off():
    torch.manual_seed(1)
    reward = torch.rand(3, 5, 4) * 0.9
    adv = V.proposed_advantage(reward, _terms(3, 5), reward_human=torch.full((3,), 0.99), use_bar=True, use_terms=False, veto=False)
    assert float(adv["advantage"].abs().max()) == 0.0 and adv["frac_admitted_bar"] == 0.0


def test_a_bar_below_every_reward_equals_no_bar_bit_for_bit():
    torch.manual_seed(2)
    reward = torch.rand(3, 5, 4) * 0.9 + 0.05
    terms = _terms(3, 5)
    terms[1, 2, 3, 0] = 0.0
    no_bar = V.proposed_advantage(reward, terms, use_bar=False, use_terms=False)
    low = V.proposed_advantage(reward, terms, reward_human=torch.full((3,), -1.0), use_bar=True, use_terms=False)
    assert torch.equal(no_bar["advantage"], low["advantage"]) and low["frac_admitted_bar"] == 1.0


def test_a_bar_in_the_middle_admits_some_and_not_all():
    reward = torch.tensor([[[0.2, 0.4, 0.6, 0.8], [0.1, 0.1, 0.9, 0.9]]])
    out = V.proposed_advantage(reward, _terms(1, 2), reward_human=torch.tensor([0.5]), use_bar=True, use_terms=False, veto=False)
    assert 0.0 < out["frac_admitted_bar"] < 1.0 and out["frac_admitted_bar"] == 0.5
    assert out["advantage"][0, 0].tolist() == [0.0, 0.0, pytest.approx(0.1), pytest.approx(0.3)]   # group mean 0.5; only 0.6 and 0.8 clear the bar


def test_the_per_term_rule_blocks_a_sample_that_gives_up_safety_but_scored_higher():
    reward = torch.tensor([[[0.9, 0.5, 0.5, 0.5]]])
    terms = _terms(1, 1)
    terms_base = torch.ones(1, 1, 5)
    terms_base[0, 0, 2] = 0.5                                                    # A1X-C's own plan had TTC 0.5
    terms[0, 0, 0, 2] = 0.2                                                      # the high-reward sample has TTC 0.2 < 0.5 (and fails the veto)
    out = V.proposed_advantage(reward, terms, terms_base, use_bar=False, use_terms=True, veto=False)
    assert float(out["advantage"][0, 0, 0]) == 0.0 and out["frac_admitted_terms"] == 0.75
    ok = V.proposed_advantage(reward, _terms(1, 1), terms_base, use_bar=False, use_terms=True, veto=False)
    assert float(ok["advantage"][0, 0, 0]) > 0.0


def test_the_veto_overrides_the_admission_rules():
    reward = torch.tensor([[[0.9, 0.5, 0.5, 0.5]]])
    terms = _terms(1, 1)
    terms[0, 0, 0, 0] = 0.0
    out = V.proposed_advantage(reward, terms, torch.ones(1, 1, 5), torch.tensor([0.1]), use_bar=True, use_terms=True)
    assert float(out["advantage"][0, 0, 0]) == -1.0


def test_group_signal_counts_a_group_with_only_a_veto():
    adv = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0]]])
    assert V.group_signal(adv).tolist() == [[False, True, True]]


def test_proposed_advantage_refuses_bad_shapes_and_missing_inputs():
    reward = torch.rand(1, 2, 4)
    with pytest.raises(V.Ddv2V10Error):
        V.proposed_advantage(reward[:, :, :1], _terms(1, 2, 1), use_bar=False, use_terms=False)
    with pytest.raises(V.Ddv2V10Error):
        V.proposed_advantage(reward, _terms(1, 2), use_bar=True, use_terms=False)
    with pytest.raises(V.Ddv2V10Error):
        V.proposed_advantage(reward, _terms(1, 2), use_bar=False, use_terms=True)
    with pytest.raises(V.Ddv2V10Error):
        V.proposed_advantage(reward[0], _terms(1, 2), use_bar=False, use_terms=False)


# --------------------------------------------------------------------------- #
# candidates and moves                                                           #
# --------------------------------------------------------------------------- #
def test_select_candidates_is_top16_plus_4_random_from_the_rest():
    rng = np.random.default_rng(0)
    score = np.random.default_rng(1).normal(size=149)
    idx = V.select_candidates(score, rng)
    assert idx.shape == (20,) and len(set(idx.tolist())) == 20
    assert set(idx[:16].tolist()) == set(np.argsort(-score)[:16].tolist())
    assert not set(idx[16:].tolist()) & set(idx[:16].tolist())
    assert V.select_candidates(score, np.random.default_rng(0)).tolist() == idx.tolist()          # deterministic
    assert V.select_candidates(score, np.random.default_rng(7)).tolist() != idx.tolist()          # and seed-dependent
    assert int(np.argmax(score)) == int(idx[0])                                                   # the pick is inside
    top16 = set(np.argsort(-score)[:16].tolist())
    for sd in range(200):                    # a draw from the WHOLE fan collides with the top 16 in about 1 seed of 3
        ix = V.select_candidates(score, np.random.default_rng(sd))
        assert len(set(ix.tolist())) == 20 and not set(ix[16:].tolist()) & top16


def test_select_candidates_refuses_a_masked_top_and_a_small_fan():
    s = np.random.default_rng(1).normal(size=149)
    keep = np.zeros(149, bool)
    keep[:10] = True
    with pytest.raises(V.Ddv2V10Error):
        V.select_candidates(V.rank_key_masked(s, [keep]), np.random.default_rng(0))
    with pytest.raises(V.Ddv2V10Error):
        V.select_candidates(s[:19], np.random.default_rng(0))


def test_rank_key_gaps_and_mask():
    s = np.array([5.0, 9.0, 7.0, 8.0, 1.0, 6.5])
    assert np.allclose(V.rank_key_gaps(s, 1, 4), [9 - 8, 9 - 7, 9 - 6.5, 9 - 5])
    m = V.rank_key_masked(s, [np.array([1, 1, 0, 1, 1, 1], bool)])
    assert m[2] == -np.inf and m[1] == 9.0
    assert V.rank_key_gaps(np.array([2.0, 1.0]), 0, 4).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_moves_are_eight_and_shift_the_plan_by_the_amplitude_at_the_4s_knot():
    assert len(V.MOVES) == 8 and V.KNOT_T[5] == 4.0
    plan = np.zeros((8, 2))
    for mv in V.MOVES:
        q = V.apply_move(plan, mv)
        ax = 0 if mv[0] == "lon" else 1
        assert q[5, ax] == pytest.approx(mv[1]) and q[5, 1 - ax] == 0.0
        assert q[7, ax] == pytest.approx(mv[1] * 2.25) and q[0, ax] == pytest.approx(mv[1] / 64.0)
    assert plan.sum() == 0.0                                                         # input untouched
