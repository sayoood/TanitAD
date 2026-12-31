"""X3 gate knockout: tiny CPU-built refc decoder (2 layers, d=16), no checkpoint.  Run the WHOLE file.

PYTHONPATH must put <tree>/stack and <this folder>/code first (Windows ';').
(a) knockout ON -> every bev_wp.gate reads exactly 0.0 and the decoder pass equals the bev=None pass bit-for-bit;
(b) control: knockout OFF with a non-zero gate DIFFERS from the bev=None pass (the probe can see the branch);
(c) mutation: the line that zeroes the gate is neutralised in the SOURCE -> the (a) check goes RED;
(d) a model / checkpoint without bev_wp is REFUSED; (e) the loader wrapper is a drop-in and verifies at the end.
"""
import copy
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
import gate_knockout as GK  # noqa: E402
from tanitad.models import refc_bev_coupling as bevc  # noqa: E402
from tanitad.refs import refc  # noqa: E402

S, N, B, D, DBEV = 8, 5, 2, 16, 6


def make_decoder(with_bev=True, gate_value=0.7, seed=0):
    torch.manual_seed(seed)
    cfg = refc.DecoderConfig(d=D, n_heads=2, layers=2, ff_mult=2, aux_hidden=16, diffusion_steps=2)
    dec = refc.AnchoredDiffusionDecoder(feat_dim=12, n_steps=S, d_meas=4, d_ctx=4, tac_latent_dim=4, anchors=torch.randn(N, S, 2),
                                        cfg=cfg, hierarchy=False, graft_maneuver=False, graft_target_latent=False,
                                        grounded_selector=False)
    if with_bev:
        assert dec.attach_bev_coupling(bevc.BEVCouplingConfig(enable=True), d_bev=DBEV) > 0
        with torch.no_grad():
            for ly in dec.layers:
                ly.bev_wp.gate.fill_(gate_value)      # trained-like non-zero gate
    return dec.eval()


def inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    gh, gw = bevc.BEVCouplingConfig().grid.shape
    return dict(kv=torch.randn(B, 7, D, generator=g), cond=torch.randn(B, D, generator=g),
                x_est=torch.randn(B, N, S, 2, generator=g) * 5 + torch.tensor([10.0, 0.0]),
                bev=torch.randn(B, DBEV, gh, gw, generator=g))


def run(dec, inp, use_bev):
    with torch.no_grad():
        conf, off = dec._decode(inp["kv"], inp["cond"], inp["x_est"], 0, bev=(inp["bev"] if use_bev else None))
    return conf, off


def check_a(dec, inp, gk=GK):
    """The (a) assertions as a function, so the mutation test can re-run it against a mutated module."""
    rec = gk.knock_out(dec, expect_layers=2)
    for n, p in gk.find_bev_gates(dec):
        assert float(p.detach()) == 0.0, (n, float(p.detach()))
    assert rec["n_gates"] == 2
    c1, o1 = run(dec, inp, True)
    c0, o0 = run(dec, inp, False)
    assert torch.equal(c1, c0) and torch.equal(o1, o0), "knocked-out decoder differs from the bev=None path"
    return rec


def test_a_knockout_on_is_exactly_the_bev_none_path():
    dec, inp = make_decoder(), inputs()
    rec = check_a(dec, inp)
    assert all(v == [0.0] for v in rec["gates_after"].values())
    assert all(v == [0.7] or abs(v[0] - 0.7) < 1e-6 for v in rec["gates_before"].values())


def test_b_control_gate_nonzero_differs_from_bev_none():
    dec, inp = make_decoder(gate_value=0.7), inputs()
    rec = GK.observe(dec, expect_layers=2)                # OFF arm: read only
    assert rec["mode"] == "observe" and all(v == [pytest.approx(0.7)] for v in rec["gates_after"].values())
    c1, o1 = run(dec, inp, True)
    c0, o0 = run(dec, inp, False)
    assert not torch.equal(o1, o0), "a gate of 0.7 must move the output: otherwise the probe is blind to the branch"
    assert float((o1 - o0).abs().max()) > 1e-4


def test_c_mutation_neutralised_zero_line_turns_a_red():
    src = open(os.path.join(os.path.dirname(HERE), "code", "gate_knockout.py"), encoding="utf-8").read()
    marker = "param.zero_()  # X3-ZERO-LINE"
    assert src.count(marker) == 1
    mut = types.ModuleType("gate_knockout_mut")
    exec(compile(src.replace(marker, "pass  # MUTATED"), "gate_knockout_mut", "exec"), mut.__dict__)
    with pytest.raises(mut.KnockoutRefused):              # the module's own post-condition already catches it ...
        mut.knock_out(make_decoder(), expect_layers=2)
    # ... and with the post-condition ALSO removed, the (a) assertions themselves go red:
    mut.knock_out = lambda m, expect_layers=None: {"n_gates": len(mut.find_bev_gates(m))}
    with pytest.raises(AssertionError):
        check_a(make_decoder(), inputs(), gk=mut)


def test_d_refuses_model_without_bev_wp():
    dec = make_decoder(with_bev=False)
    with pytest.raises(GK.KnockoutRefused):
        GK.knock_out(dec)
    with pytest.raises(GK.KnockoutRefused):
        GK.observe(dec)
    assert GK.ckpt_has_bev_wp(["core.decoder.layers.0.bev_wp.gate", "x"]) is True
    assert GK.ckpt_has_bev_wp(["core.decoder.layers.0.agent_gate", "bev_wp_other"]) is False
    with pytest.raises(GK.KnockoutRefused):
        GK.knock_out(make_decoder(), expect_layers=4)     # wrong layer count


def test_e_loader_wrapper_dropin_and_end_verification():
    for enabled in (True, False):
        model = make_decoder()
        orig = lambda ckpt, config, device="cpu", precision="auto": (model, "cfg", "args", "rec", "meta")
        holder = {}
        fn = GK.wrap_loader(orig, enabled=enabled, expect_layers=2, holder=holder)
        out = fn("c.pt", "cfg.json", "cpu", "auto")
        assert out == (model, "cfg", "args", "rec", "meta")
        GK.verify_at_end(holder, enabled)
        if enabled:
            with torch.no_grad():
                GK.find_bev_gates(model)[0][1].fill_(0.1)  # a reload that undoes the knockout must be caught
            with pytest.raises(GK.KnockoutRefused):
                GK.verify_at_end(holder, enabled)
    with pytest.raises(GK.KnockoutRefused):
        GK.verify_at_end({}, True)


def test_f_cli_requires_explicit_flag():
    assert GK.main(["pkg", "--", "--out", "x"]) == 2
    assert GK.main(["pkg", "--x3-knockout", "maybe", "--", "--out", "x"]) == 2
    assert GK.main(["pkg"]) == 2
