"""refcv10 P3 (part 1: `--wp-index`) -- BUILT, TESTED, AND REACHABLE FROM THIS CALLER.

CLAUDE.md "built, tested, and unreachable from its caller": `--wp-index` shipped with a clean unit-test file
(`test_wp_index.py`, 46 tests with the agent-gt file) and had NEVER been run in an arm. This file asks the reachability question
from the NAVSIM line's own argv shape (`--sampler ddim` + F1-F6 + `--agents head`, the A1X-C route), on the trainer's real
parser / `_pin_trainer_cfg` / `compute_losses_v3`, at smoke width, on CPU.

Hops, each with a literal: argparse -> namespace (`refc_v3_train.py` `--wp-index`) -> `_pin_trainer_cfg` builds
`WaypointIndexConfig` (`:1769`) -> `RefCModel.__init__` calls `attach_wp_index` (`refc.py:4491-4493`) -> 4 (smoke: 2) per-layer
`WaypointIndexBias` -> forward: `_agent_index` (`refc.py:2835` classifier pass, `:2879` sampler pass) -> `CrossAttnLayer._agent_bias`
(`refc.py:1652`) -> `attn_mask` of `cross_agent` (`refc.py:1693`) -> loss -> backward -> the head's parameters.

EVERY EXPECTATION IS A LITERAL. Two findings are pinned as properties, not hidden:
  * at the A1 warm-restart state (agent_gate trained, bias head's output layer at its ZERO init) the head's FIRST layer reads EXACTLY
    0.0 gradient (analytic: d(loss)/d(hidden) = W_out^T . g = 0), and the output layer's BIAS reads ~0 (softmax is invariant to a
    per-head constant added over the key axis) -- so G-LIVE's "every leaf group gets a non-zero gradient" is a multi-step property.
"""
from __future__ import annotations

import inspect

import pytest

from _p3_rig import (AGENTS, CORE, F1_F6, REFC_PY, WPI, batch_for, build, gmax, load_trainer, loss_backward, open_gates,
                     torch, wp_params)

ARGV_ON = CORE + F1_F6 + AGENTS + WPI
ARGV_OFF = CORE + F1_F6 + AGENTS
N_LAYERS_SMOKE = 2
PER_LAYER = 552            # 8*32 + 32 + 32*8 + 8


@pytest.fixture(scope="module")
def T():
    return load_trainer()


def _fresh(T, argv=ARGV_ON, gate=0.5):
    args, cfg, model = build(T, argv)
    if gate is not None:
        open_gates(model, gate)
    return args, cfg, model


# ---- 1. flag -> namespace -> model ----------------------------------------------------------------- #
def test_1_flag_reaches_namespace_and_builds_one_head_per_decoder_layer(T):
    args, _cfg, model = _fresh(T)
    assert args.wp_index == "on"
    wp = wp_params(model)
    assert len(wp) == 4 * N_LAYERS_SMOKE                                   # (mlp.0 w/b, mlp.2 w/b) x layers
    n_h = int(model.core.decoder.cfg.n_heads)                              # smoke: 4 heads; the A1 line (`--size small`): 8
    per_layer = 8 * 32 + 32 + 32 * n_h + n_h                               # `8h + h + h*H + H` at h = 32
    assert (n_h, per_layer) == (4, 420) and PER_LAYER == 8 * 32 + 32 + 32 * 8 + 8
    assert sum(p.numel() for p in wp.values()) == N_LAYERS_SMOKE * per_layer == 840
    assert model.core.decoder.wp_index_params() == 840
    assert all(ly.wp_index is not None for ly in model.core.decoder.layers)


def test_1b_off_builds_nothing_and_is_the_default(T):
    args, _cfg, model = build(T, ARGV_OFF)
    assert args.wp_index == "off" and wp_params(model) == {}
    assert all(ly.wp_index is None for ly in model.core.decoder.layers)
    assert model.core.decoder.wp_index_cfg is None


def test_1c_the_A1X_C_argv_parses_with_the_flag_and_passes_the_effective_weights_check(T):
    import json
    import os
    argv = json.load(open(os.path.join(os.path.dirname(REFC_PY), "..", "..", "ops", "runs.d", "nt-a1x-cont-s0.argv.json"), encoding="utf-8"))["argv"]
    base = T.build_parser().parse_args(argv)
    assert base.wp_index == "off" and base.agents == "head" and base.r9_plan_box_tokens is False    # the W-BOX mix is the one refused combination
    a = T.build_parser().parse_args(argv + ["--wp-index", "on"])
    a._ew_parser, a._ew_argv = T.build_parser(), argv + ["--wp-index", "on"]
    T.check_effective_weights(a)                                                                      # does not raise
    assert (a.wp_index, a.wp_index_mode, a.wp_index_detach, a.wp_index_radius_m) == ("on", "geom", False, 0.0)


# ---- 2. the forward ------------------------------------------------------------------------------- #
def test_2_every_hop_of_the_forward_fires_on_BOTH_decoder_passes(T):
    from tanitad.refs import refc, refc_wp_index as wpi
    _a, cfg, model = _fresh(T)
    calls: dict = {}
    orig_ai, orig_ab, orig_bf = (refc.AnchoredDiffusionDecoder._agent_index, refc.CrossAttnLayer._agent_bias,
                                 wpi.WaypointIndexBias.forward)

    def ai(self, x, pos):
        r = orig_ai(self, x, pos)
        k = ("_agent_index", inspect.stack()[1].function, r is not None)
        calls[k] = calls.get(k, 0) + 1
        return r

    def ab(self, idx, pad):
        r = orig_ab(self, idx, pad)
        calls["_agent_bias_nonnull"] = calls.get("_agent_bias_nonnull", 0) + int(r is not None)
        return r

    def bf(self, rel):
        calls["bias_head"] = calls.get("bias_head", 0) + 1
        return orig_bf(self, rel)
    refc.AnchoredDiffusionDecoder._agent_index, refc.CrossAttnLayer._agent_bias, wpi.WaypointIndexBias.forward = ai, ab, bf
    try:
        loss_backward(T, model, batch_for(T, cfg))
    finally:
        refc.AnchoredDiffusionDecoder._agent_index, refc.CrossAttnLayer._agent_bias, wpi.WaypointIndexBias.forward = orig_ai, orig_ab, orig_bf
    assert calls[("_agent_index", "_decode", True)] == 1                    # the classifier pass
    assert calls[("_agent_index", "_decode_ctrl", True)] == 1               # the sampler pass (the F1-F6 training route)
    assert calls["bias_head"] == 4 == 2 * N_LAYERS_SMOKE                    # 2 passes x 2 layers
    assert calls["_agent_bias_nonnull"] == 4


# ---- 3. the backward: gradient on the NEW parameters, with controls ---------------------------------- #
def test_3_warm_restart_state_gradients__output_layer_live__first_layer_and_out_bias_have_analytic_values(T):
    _a, cfg, model = _fresh(T, gate=0.5)
    losses = loss_backward(T, model, batch_for(T, cfg))
    assert bool(torch.isfinite(losses["loss"]))
    wp = wp_params(model)
    for ly in range(N_LAYERS_SMOKE):
        pre = f"core.decoder.layers.{ly}.wp_index.mlp."
        assert gmax(wp[pre + "2.weight"]) > 1e-8, ly                        # LIVE (measured ~1.6e-5 / 3.1e-5)
        assert gmax(wp[pre + "0.weight"]) == 0.0 and gmax(wp[pre + "0.bias"]) == 0.0   # ZERO-INIT output layer => EXACTLY 0.0
        assert 0.0 <= gmax(wp[pre + "2.bias"]) < 1e-8                       # softmax shift-invariance: ~0, float noise only
    # positive control: the backward did reach this decoder -- the gate it multiplies by carries gradient
    assert all(gmax(ly.agent_gate) > 0.0 for ly in model.core.decoder.layers)


def test_3b_CONTROL_shipped_gate_zero_init_means_EXACTLY_zero_on_every_new_parameter(T):
    _a, cfg, model = _fresh(T, gate=None)                                   # agent_gate at its zero init
    loss_backward(T, model, batch_for(T, cfg))
    assert all(gmax(p) == 0.0 for p in wp_params(model).values())           # the probe's known zero
    assert all(gmax(ly.agent_gate) > 0.0 for ly in model.core.decoder.layers)   # ...and the gate itself learns


def test_3c_once_the_output_layer_has_moved_every_new_weight_is_live(T):
    _a, cfg, model = _fresh(T, gate=0.5)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():                                                   # = the state after the first optimiser steps
        for ly in model.core.decoder.layers:
            ly.wp_index.mlp[2].weight.copy_(torch.randn(ly.wp_index.mlp[2].weight.shape, generator=g) * 0.05)
    loss_backward(T, model, batch_for(T, cfg))
    for n, p in wp_params(model).items():
        if n.endswith("mlp.2.bias"):
            assert gmax(p) < 1e-8, n
        else:
            assert gmax(p) > 0.0, n


def test_3d_trunk_gradient_through_the_index_path_is_zero_ONLY_for_the_detached_control(T):
    # the box head that supplies the agent centres sits in the trunk's graph; --wp-index-detach must cut exactly that edge
    def trunk_grad(argv):
        _a, cfg, m = _fresh(T, argv)
        with torch.no_grad():
            for ly in m.core.decoder.layers:
                ly.wp_index.mlp[2].weight.normal_(0, 0.05)
        loss_backward(T, m, batch_for(T, cfg))
        return {n: gmax(p) for n, p in m.named_parameters() if "agent_head" in n}
    live, det = trunk_grad(ARGV_ON), trunk_grad(ARGV_ON + ["--wp-index-detach"])
    assert set(live) == set(det) and len(live) > 0
    assert any(v != det[k] for k, v in live.items())                       # the index path adds gradient into the agent head
    assert max(live.values()) > 0.0


def test_4_the_new_parameters_are_in_the_dd_optimiser_head_group(T):
    args, _cfg, model = build(T, ARGV_ON + ["--opt", "dd", "--lr", "1e-4"])
    opt = T.build_optimizer(model, args)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(p) in in_opt for p in wp_params(model).values())
    head = {id(p) for p in opt.param_groups[1]["params"]}
    assert all(id(p) in head for p in wp_params(model).values())            # the head group (full lr), not the 0.5x encoder group


# ---- 5. default OFF is bit-unchanged ---------------------------------------------------------------- #
def test_5_default_off_is_bitwise_the_same_model_as_an_explicit_off(T):
    def run(extra):
        _a, cfg, model = build(T, ARGV_OFF + extra)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        losses = loss_backward(T, model, batch_for(T, cfg))
        return sd, {k: v.detach().clone() for k, v in losses.items() if torch.is_tensor(v)}
    sd0, l0 = run([])
    sd1, l1 = run(["--wp-index", "off"])
    assert list(sd0) == list(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
    assert set(l0) == set(l1) and all(torch.equal(l0[k], l1[k]) for k in l0)
    assert not any(".wp_index." in k for k in sd0)


def test_5b_on_at_the_shipped_init_adds_only_the_new_keys_and_the_shared_weights_are_bit_identical(T):
    _a, _c, off = build(T, ARGV_OFF)
    _a, _c, on = build(T, ARGV_ON)
    so, sn = off.state_dict(), on.state_dict()
    new = sorted(set(sn) - set(so))
    assert len(new) == 4 * N_LAYERS_SMOKE and all(".wp_index." in k for k in new) and not (set(so) - set(sn))
    core_moved = [k for k in so if k.startswith("core.") and not torch.equal(so[k], sn[k])]
    assert core_moved == []                                                 # RefCModel attaches the heads LAST: no `core.*` init moved
    # FINDING (pinned, not hidden): RefCV3Model builds MORE modules AFTER `core`, so a FRESH `on` build is NOT the `off` build plus the
    # heads -- the v3-level modules draw from a shifted RNG stream. Harmless for the P3 arm (a warm restart loads every one of them
    # from the checkpoint; only the new heads keep their own init), but it means `on` vs `off` is NOT seed-matched on a fresh build.
    moved = sorted(k.split(".")[0] for k in so if not k.startswith("core.") and not torch.equal(so[k], sn[k]))
    assert moved and "phi_tac" in moved


# ---- 6. MUTATION: delete the line that feeds the term, the check must go RED ------------------------- #
def _mutated_decoder_fns(tmp_path, old: str, new: str, expect: int):
    import importlib.util
    src = open(REFC_PY, "rb").read().decode("utf-8")
    assert src.count(old) == expect, (src.count(old), old)                  # an unarmed mutation is a green test that proves nothing
    p = tmp_path / "refc_p3mut.py"
    p.write_bytes(src.replace(old, new).encode("utf-8"))
    import sys
    spec = importlib.util.spec_from_file_location("tanitad.refs._refc_p3mut", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tanitad.refs._refc_p3mut"] = mod                           # dataclass resolution needs the module registered
    spec.loader.exec_module(mod)
    return mod.AnchoredDiffusionDecoder._decode, mod.AnchoredDiffusionDecoder._decode_ctrl


def _out_grad(T):
    _a, cfg, model = _fresh(T, gate=0.5)
    loss_backward(T, model, batch_for(T, cfg))
    return max(gmax(p) for n, p in wp_params(model).items() if n.endswith("mlp.2.weight"))


def test_6_MUTATION_dropping_either_address_line_turns_the_gradient_check_RED(T, tmp_path):
    from tanitad.refs import refc
    live = _out_grad(T)
    assert live > 1e-8                                                      # the check is GREEN on the shipped source
    dec0, ctrl0 = refc.AnchoredDiffusionDecoder._decode, refc.AnchoredDiffusionDecoder._decode_ctrl
    # (a) BOTH sites removed: nothing reaches the head -> the same check reads exactly 0.0 (RED)
    m_dec, m_ctrl = _mutated_decoder_fns(tmp_path, "index = self._agent_index(x_est, agent_pos)", "index = None", 1)
    _, m_ctrl2 = _mutated_decoder_fns(tmp_path, "index = self._agent_index(x_path, agent_pos)", "index = None", 1)
    try:
        refc.AnchoredDiffusionDecoder._decode, refc.AnchoredDiffusionDecoder._decode_ctrl = m_dec, m_ctrl2
        assert _out_grad(T) <= 0.0                                            # None (-1.0) or exactly 0.0: the head is never reached
        # (b) the sampler site alone: the classifier pass still feeds it, so the gradient is only PARTIAL -- both sites are load-bearing
        refc.AnchoredDiffusionDecoder._decode, refc.AnchoredDiffusionDecoder._decode_ctrl = dec0, m_ctrl2
        part_ctrl_off = _out_grad(T)
        refc.AnchoredDiffusionDecoder._decode, refc.AnchoredDiffusionDecoder._decode_ctrl = m_dec, ctrl0
        part_dec_off = _out_grad(T)
    finally:
        refc.AnchoredDiffusionDecoder._decode, refc.AnchoredDiffusionDecoder._decode_ctrl = dec0, ctrl0
    assert part_ctrl_off > 0.0 and part_dec_off > 0.0 and part_ctrl_off != live and part_dec_off != live   # each site alone feeds the head; the two contributions differ
    assert _out_grad(T) == pytest.approx(live, rel=0, abs=0)                # restored: bitwise the original reading


def test_6b_MUTATION_the_trainer_not_attaching_the_head_turns_the_built_check_RED(T, tmp_path):
    src = open(__import__("_p3_rig").TRAINER_PY, "rb").read().decode("utf-8")
    old = '_wpx = str(getattr(args, "wp_index", "off"))'
    assert src.count(old) == 1
    p = tmp_path / "trainer_nowpx.py"
    p.write_bytes(src.replace(old, '_wpx = "off"').encode("utf-8"))
    M = load_trainer(str(p), "refc_v3_train_p3_nowpx")
    args, _cfg, model = build(M, ARGV_ON)
    assert args.wp_index == "on" and wp_params(model) == {}                 # declared on, built off: the defect
    from tanitad.train import declared_vs_built as dvb
    _a, _c, good = build(T, ARGV_ON)
    assert "--wp-index" not in [m.lever for m in dvb.check(good, args)]       # control: the real build satisfies G-DVB
    assert "--wp-index" in [m.lever for m in dvb.check(model, args)]          # the mutant is NAMED by G-DVB


# ---- 7. information-disjoint: the address reads waypoints and agent centres, nothing else ------------- #
def test_7_the_address_is_a_function_of_metres_only__no_situation_or_goal_signal_can_enter():
    from tanitad.refs import refc, refc_wp_index as wpi
    assert list(inspect.signature(wpi.waypoint_agent_geometry).parameters) == ["wp", "pos"]
    assert list(inspect.signature(wpi.waypoint_agent_relation).parameters) == ["wp", "pos", "scale_m"]
    assert list(inspect.signature(wpi.build_relation).parameters) == ["wp", "pos", "cfg"]
    assert list(inspect.signature(refc.AnchoredDiffusionDecoder._agent_index).parameters) == ["self", "x_est", "agent_pos"]


# ---- 8. the INFERENCE-TIME knockouts the pre-registration relies on (no retraining) ------------------- #
def test_8_the_trained_arms_address_can_be_knocked_out_at_inference_by_switching_the_cfg_mode(T):
    _a, cfg, model = _fresh(T, gate=0.5)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for ly in model.core.decoder.layers:
            ly.wp_index.mlp[2].weight.copy_(torch.randn(ly.wp_index.mlp[2].weight.shape, generator=g) * 0.5)
    batch = batch_for(T, cfg)
    model.eval()

    seen = []                         # the last decoder layer's AGENT CROSS-ATTENTION output, every call: WP-B's address enters there (refc.py _attend_agents)
    hook = model.core.decoder.layers[-1].cross_agent.register_forward_hook(
        lambda m, i, o: seen.append(torch.cat([t.detach().reshape(-1).float() for t in (o if isinstance(o, (tuple, list)) else (o,))
                                               if torch.is_tensor(t)])))

    def loss(mode=None, zero_bias=False):
        seen.clear()
        saved = [p.detach().clone() for ly in model.core.decoder.layers for p in ly.wp_index.mlp[2].parameters()]
        if mode:
            model.core.decoder.wp_index_cfg.mode = mode                      # ONE shared cfg object: every layer follows
        if zero_bias:
            with torch.no_grad():
                for ly in model.core.decoder.layers:
                    ly.wp_index.mlp[2].weight.zero_()
                    ly.wp_index.mlp[2].bias.zero_()
        torch.manual_seed(11)
        with torch.no_grad():
            v = T.compute_losses_v3(model, batch, "cpu", mode="diffusion")["loss"].clone()
        model.core.decoder.wp_index_cfg.mode = "geom"
        i = 0
        with torch.no_grad():
            for ly in model.core.decoder.layers:
                for p in ly.wp_index.mlp[2].parameters():
                    p.copy_(saved[i])
                    i += 1
        return v, torch.cat(seen)
    (geom, gp), (shuf, sp), (const, cp), (zero, zp) = loss(), loss("shuffle"), loss("const"), loss(zero_bias=True)
    (geom2, gp2) = loss()
    hook.remove()
    # MM 2026-12-06: the observable is the DECODER STATE (the agent cross-attention the address biases), element-wise. The scalar loss was not robust: MEASURED on Thor
    # (aarch64, torch 2.13) the shuffle knockout moved it by < 1 float32 ulp (23.398146 both), const by 5.7e-6, zero by 4.0e-5 (at this test's
    # weights); x86 passed the old exact-inequality by rounding luck. CONTROL: the same mode twice is bit-identical, so an inequality below is the
    # knockout and not nondeterminism.
    assert gp.numel() > 0 and gp.shape == sp.shape == cp.shape == zp.shape and torch.equal(gp, gp2) and torch.equal(geom, geom2)
    assert not torch.equal(gp, sp) and not torch.equal(gp, cp) and not torch.equal(gp, zp)     # each knockout moves the decoder state
    assert not torch.equal(geom, zero)                                  # and the address reaches the plan's loss (zero: ~20 ulp on Thor)
    assert torch.equal(geom2, geom) and torch.equal(gp2, gp)            # and the switch restores bitwise (geom2 / gp2 ran AFTER every knockout)
