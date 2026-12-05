"""B-STEP0 on a REAL AnchoredDiffusionDecoder (A1's branch: F3 cascade + F4 adaln + refcv8 r8_mod + agents), module-list pin, frozen copy, gradient reach, candidate independence."""
import copy

import numpy as np
import pytest
import torch

pytest.importorskip("timm")
import l7ns4b_cache as C  # noqa: E402
import l7ns4b_gate as GB  # noqa: E402
import l7ns4b_read as RB  # noqa: E402
import l7ns4b_scoredec as SD  # noqa: E402


@pytest.fixture(scope="module")
def real():
    import _refcv8_rig as R
    T = R.trainer()
    cfg, m = R.build(T, True, n_alloc=8, prior_free_group=True)
    dec = m.core.decoder
    with torch.no_grad():                                                   # make every gated branch live (A1's gates are trained, not zero)
        for p in dec.r8_mod.proj:
            p.weight.normal_(0, 0.01)
            p.bias.normal_(0, 0.01)
        for a in dec.adaln:
            a.scale_shift_mlp[-1].weight.normal_(0, 0.01)
        for ly in dec.layers:
            if ly.agent_gate is not None:
                ly.agent_gate.fill_(0.3)
            if getattr(ly, "bev_wp", None) is not None:
                ly.bev_wp.gate.fill_(0.3)
    cap = C.Capture(dec)
    R.forward(cfg, m, R.batch(cfg))
    return dec, cap


def _score(sd, rec, x=None):
    with torch.no_grad():
        return sd(rec["x_path"] if x is None else x, rec["kv"], rec["cond"], rec["agents"], rec["agent_pad"], rec["bev"], rec["phi"], rec["t"])


def test_a1_branch_is_the_cascade_adaln_r8_branch(real):
    dec, cap = real
    assert dec.cascade is not None and dec.adaln is not None and dec.r8_mod is not None      # the same branch A1 runs (:2885-2923)
    assert cap.last is not None and cap.n_calls >= 3                                         # top-level + the 117/32 split passes were seen; the top-level one is kept
    assert cap.last["x_path"].shape[1] == cap.last["q"].shape[1]                             # the kept record is the FULL candidate set


def test_step0_real_decoder_reproduces_the_emitting_pass_query(real):
    dec, cap = real
    rec = cap.last
    C.check_capture_complete({**rec, "agents": rec["agents"] if rec["agents"] is not None else torch.zeros(1), "bev": rec["bev"] if rec["bev"] is not None else torch.zeros(1)})
    sd = SD.ScoreDec.from_decoder(dec)
    nb = int(dec.anchors.shape[0])
    with torch.no_grad():
        q = sd.forward_split(rec["x_path"], rec["kv"], rec["cond"], rec["agents"], rec["agent_pad"], rec["bev"], rec["phi"], rec["t"], nb)
    c = RB.c_step0(q.numpy(), rec["q"].numpy())
    assert c["pass"], c
    assert c["max_abs"] <= 1e-5
    one = RB.c_step0(_score(sd, rec).numpy(), rec["q"].numpy())          # a single full-width pass: the kernel-shape effect, MEASURED and disclosed (BUILD_PLAN sec. 5)
    assert one["max_abs"] <= 1e-4
    print("STEP0 split max_abs", c["max_abs"], "single-pass max_abs", one["max_abs"])


def test_step0_mutation_candidate_rows_permuted_goes_red(real):
    dec, cap = real
    rec = cap.last
    sd = SD.ScoreDec.from_decoder(dec)
    nb = int(dec.anchors.shape[0])
    x = rec["x_path"].roll(1, dims=1)
    with torch.no_grad():
        bad = sd.forward_split(x, rec["kv"], rec["cond"], rec["agents"], rec["agent_pad"], rec["bev"], rec["phi"], rec["t"], nb)
    assert not RB.c_step0(bad.numpy(), rec["q"].numpy())["pass"]


def test_copy_is_deep_and_source_is_untouched_by_training(real):
    dec, _ = real
    before = SD.digest_tensors(SD.pinned_source_state(dec))
    sd = SD.ScoreDec.from_decoder(dec)
    with torch.no_grad():
        for p in sd.parameters():
            p.add_(1.0)
    assert SD.digest_tensors(SD.pinned_source_state(dec)) == before


def test_frozen_mutation_aliasing_copy_goes_red(real):
    """C-FROZEN deliberate regression: a copy that SHARES storage with the source moves the source's digest."""
    dec, _ = real
    alias = SD.ScoreDec(dec.traj_proj, dec.time_mlp, dec.layers, dec.r8_mod, dec.adaln)      # no deepcopy
    before = SD.digest_tensors(SD.pinned_source_state(dec))
    w0 = alias.traj_proj.weight.detach().clone()
    with torch.no_grad():
        alias.traj_proj.weight.add_(1.0)
    after = SD.digest_tensors(SD.pinned_source_state(dec))
    with torch.no_grad():
        alias.traj_proj.weight.copy_(w0)
    assert not RB.c_frozen(before, after)["pass"]
    assert RB.c_frozen(before, SD.digest_tensors(SD.pinned_source_state(dec)))["pass"]


def test_module_list_pin_is_exactly_the_emitting_pass(real):
    dec, _ = real
    sd = SD.ScoreDec.from_decoder(dec)
    assert set(sd._modules) == set(SD.PIN_MODULES)
    names = {n.split(".")[0] for n, _ in sd.named_parameters()}
    assert names == set(SD.PIN_MODULES)
    for banned in ("conf_head", "offset_head", "control_head", "cascade", "feat_proj", "cond_proj"):
        assert not any(n.startswith(banned) for n, _ in sd.named_parameters())


def test_refuses_a_decoder_with_wp_index_or_box_gate():
    sd = GB.tiny_scoredec()
    layers = copy.deepcopy(sd.layers)
    layers[0].box_gate = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError):
        SD.ScoreDec(sd.traj_proj, sd.time_mlp, layers, sd.r8_mod, sd.adaln)


def test_from_state_equals_from_module_state():
    from tanitad.data.bev_raster import BEVGrid
    a = GB.tiny_scoredec(1)
    b = SD.ScoreDec.from_state(a.state_dict(), d=16, n_layers=2, ff_mult=2, n_steps=4, d_phi=5, d_bev=6, n_points=4, n_heads=2, bev_grid=BEVGrid(x_fwd_m=6, y_half_m=2, cell_m=0.5))
    rd = GB.SynthReader()
    s = rd.get(np.arange(4))
    f = lambda m: m(s["x32"], s["kv"], s["cond"], s["agents"], s["agent_pad"], s["bev"], s["phi32"], s["t"].reshape(-1))  # noqa: E731
    with torch.no_grad():
        assert torch.equal(f(a), f(b))
    bad = a.state_dict()
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError):
        SD.ScoreDec.from_state(bad, d=16, n_layers=2, ff_mult=2, n_steps=4, d_phi=5, d_bev=6, n_points=4, n_heads=2, bev_grid=BEVGrid(x_fwd_m=6, y_half_m=2, cell_m=0.5))


def test_every_group_has_a_nonzero_gradient_without_detach_and_detach_mutation_goes_red():
    sd = GB.tiny_scoredec(2)
    s = GB.SynthReader().get(np.arange(4))

    def grads(detach):
        sd.zero_grad(set_to_none=True)
        q = sd(s["x32"], s["kv"], s["cond"], s["agents"], s["agent_pad"], s["bev"], s["phi32"], s["t"].reshape(-1), detach_between_layers=detach)
        q.pow(2).sum().backward()
        gz = lambda n: 0.0 if sd.get_parameter(n).grad is None else float(sd.get_parameter(n).grad.abs().sum())  # noqa: E731
        return {g: min(gz(n) for n in ns) for g, ns in sd.groups().items()}

    ok = grads(False)
    assert all(v > 0 for v in ok.values()), ok
    red = grads(True)
    assert red["traj_proj"] == 0.0 and red["layers.0"] == 0.0 and red["adaln.0"] == 0.0         # A1's cascade cut: the earlier groups would be dead
    assert red["layers.1"] > 0


def test_candidates_are_independent_subset_equals_full():
    sd = GB.tiny_scoredec(3)
    s = GB.SynthReader().get(np.arange(4))
    a = lambda x, p: sd(x, s["kv"], s["cond"], s["agents"], s["agent_pad"], s["bev"], p, s["t"].reshape(-1))  # noqa: E731
    with torch.no_grad():
        full = a(s["x32"], s["phi32"])
        sub = a(s["x32"][:, [1, 4]], s["phi32"][:, [1, 4]])
    assert float((full[:, [1, 4]] - sub).abs().max()) <= 1e-6
