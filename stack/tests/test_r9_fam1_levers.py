"""FAM-1 lateral levers FL1 (``--r9-map-hires-detach-trunk``) and FL2 (``--w-trunk-l2sp`` + ``--r9-trunk-l2sp-ref``) -- hold_r9_fam1_build.

The class this file exists for is "built, tested, and UNREACHABLE FROM ITS CALLER" (CLAUDE.md 2026-09-10/11), so each lever is proved REACHABLE and then MUTATED:

  FL1  1. the trunk gradient of the MAP loss is EXACTLY 0.0 with the flag, non-zero without (control), and the map head keeps its full gradient; another term (``traj``) is untouched;
       2. MUTATION: with the op replaced by identity, or the alias line removed from ``map_trunk_gs.scale_for``, test 1 goes RED;
       3. argv / hops / refusals (detach + share target, detach + another scale, an unfilled placeholder); the gate reads the flag as the stop-gradient (SHARE-ALARM exact-zero row).
  FL2  1. the term's gradient is non-zero on ``core.encoder`` ONLY and equals 2 * lambda * (theta - theta_0) EXACTLY; theta_0 is not in the state_dict, not a parameter;
       2. lambda 0 (or the flag absent) => the term is ABSENT: same loss bit for bit, same gradients bit for bit, no loss key;
       3. ON: the trainer's own ``compute_losses_v3`` loss = the OFF loss + lambda * ||theta - theta_0||^2, with its two log keys; an eval forward adds nothing;
       4. MUTATION: with the sum of squares zeroed, or the call removed from the loss, the tests go RED;
       5. the refusals (weight without ref, ref without weight, a missing key, a wrong shape, a missing file);
       6. the CALIBRATION: the closed-form lambda reproduces a known answer, and on the tiny REAL model the grad_share ``proj`` of the anchor term at the solved lambda is the target.
  BOTH G-DVB entries (both ways), the coupled G-LIVE rule and the trainer's REFC_WEIGHT_GATES entry, the two generated argv docs (the diff against D1, the placeholder refusals) and the gate's
  profiles (a filled argv adds NO refusal beyond D1's; the lever hops are mutation-checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import r9_fam1_make_argv as MK  # noqa: E402
import r9_l2sp_calibrate as CAL  # noqa: E402
import refc_v3_train as T  # noqa: E402
import test_map_banded_wiring as W  # noqa: E402  (the tiny REAL RefCV3Model with the banded branch + the trainer's loss)
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import fam1_levers as F  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402
from tanitad.train import map_trunk_gs as G  # noqa: E402

TRUNK = "core.encoder."
MAPHEAD = ("_map_hires.banded.", "_map_hires.refine.", "_map_hires.near.", "_map_hires.near_refine.")
RUNS = ROOT / "ops" / "runs.d"


def _a(**over):
    a = dict(r9_map_banded=True, map_hires="on", w_map_hires=1.0)
    a.update(over)
    return argparse.Namespace(**a)


# =========================================================================== #
# FL1 -- the detach                                                            #
# =========================================================================== #
def _fl1_model(detach: bool):
    model, cfg = W._build(banded=True)
    G.attach(model, _a(r9_map_hires_detach_trunk=detach))
    return model, cfg


def _grads(detach: bool, term: str):
    model, cfg = _fl1_model(detach)
    losses = W._losses(model, cfg)
    model.zero_grad(set_to_none=True)
    losses[term].backward()
    return {n: (torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}


def _sel(g, prefixes):
    return {n: v for n, v in g.items() if n.startswith(prefixes)}


def _fl1_identity():
    on, off = _grads(True, "map_hires"), _grads(False, "map_hires")
    t_off, t_on = _sel(off, TRUNK), _sel(on, TRUNK)
    assert t_off and sum(float(v.abs().sum()) for v in t_off.values()) > 0.0                    # the control: WITHOUT the flag the map loss DOES reach the trunk
    assert [n for n in t_on if not torch.equal(t_on[n], torch.zeros_like(t_on[n]))] == []         # WITH it: EXACTLY 0.0 on every trunk parameter
    h_off, h_on = _sel(off, MAPHEAD), _sel(on, MAPHEAD)
    assert h_off and sum(float(v.abs().sum()) for v in h_off.values()) > 0.0
    assert [n for n in h_off if not torch.equal(h_on[n], h_off[n])] == []                         # the map head keeps its FULL gradient, bit for bit


def test_FL1_map_loss_gives_the_trunk_exactly_zero_gradient_and_the_control_does_not():
    _fl1_identity()


def test_FL1_another_loss_term_is_untouched_by_the_detach():
    ref, on = _grads(False, "traj"), _grads(True, "traj")
    assert sum(float(v.abs().sum()) for v in _sel(ref, TRUNK).values()) > 0.0
    assert [n for n in _sel(ref, TRUNK) if not torch.equal(_sel(on, TRUNK)[n], _sel(ref, TRUNK)[n])] == []


def test_FL1_MUTATION_without_the_op_or_without_the_alias_the_identity_goes_RED(monkeypatch):
    monkeypatch.setattr(G, "grad_scale", lambda x, s: x)                                          # delete the one line that applies the stop-gradient
    with pytest.raises(AssertionError):
        _fl1_identity()
    monkeypatch.undo()
    _fl1_identity()                                                                               # restored: GREEN
    monkeypatch.setattr(G, "scale_for", lambda args: 1.0)                                         # delete the alias: the new flag no longer reaches the scale
    with pytest.raises(AssertionError):
        _fl1_identity()


def test_FL1_the_alias_is_the_one_stop_gradient_value():
    assert G.scale_for(_a()) == 1.0 and G.scale_for(_a(r9_map_hires_detach_trunk=False)) == 1.0
    assert G.scale_for(_a(r9_map_hires_detach_trunk=True)) == 0.0 and G.scale_for(_a(map_hires_trunk_grad_scale=0.0)) == 0.0
    m, _ = _fl1_model(True)
    assert m._map_hires.trunk_grad_scale == 0.0 and getattr(m, G.MODEL_ATTR) == 0.0
    off, _ = _fl1_model(False)
    assert not hasattr(off, G.MODEL_ATTR) and off._map_hires.trunk_grad_scale == 1.0


def test_FL1_refusals():
    F.pin_args(argparse.Namespace())                                                              # no attribute at all
    F.pin_args(_a(r9_map_hires_detach_trunk=True))                                                # fixed weight, no controller: fine
    with pytest.raises(SystemExit, match="map-hires-share-target"):
        F.pin_args(_a(r9_map_hires_detach_trunk=True, map_hires_share_target=0.02))
    with pytest.raises(SystemExit, match="one stop-gradient, two values"):
        F.pin_args(_a(r9_map_hires_detach_trunk=True, map_hires_trunk_grad_scale=0.5))
    for bad, why in ((dict(r9_map_banded=False), "r9-map-banded"), (dict(map_hires="off"), "map-hires is not"), (dict(w_map_hires=0.0), "w-map-hires is 0")):
        with pytest.raises(SystemExit, match=why):
            G.pin_args(_a(r9_map_hires_detach_trunk=True, **bad))                                 # the alias is held to the scale's own refusals
    with pytest.raises(SystemExit, match="unfilled placeholder"):
        F.pin_args(_a(wsd_branch_from="@@FILL:E3_BRANCH_CKPT@@"))


def test_FL1_G_DVB_reads_the_stop_gradient_both_ways():
    chk = D.REGISTRY["r9_map_hires_detach_trunk"].check
    on, off = _fl1_model(True)[0], _fl1_model(False)[0]
    assert D.REGISTRY["r9_map_hires_detach_trunk"].kind == "built"
    assert chk(on, _a(r9_map_hires_detach_trunk=True)) == [] and chk(off, _a()) == []
    lost = chk(off, _a(r9_map_hires_detach_trunk=True))                                           # declared, never built (a build that lost the attach hop)
    assert [m.read_from for m in lost] == ["model._map_hires.trunk_grad_scale", "model._map_trunk_gs"]
    on._map_hires.trunk_grad_scale = 1.0                                                          # the forward's own read lost
    assert [m.read_from for m in chk(on, _a(r9_map_hires_detach_trunk=True))] == ["model._map_hires.trunk_grad_scale"]


def test_FL1_the_gate_reads_the_flag_as_the_stop_gradient():
    assert LG._FAM1_DETACH_FLAG == F.FLAG_DETACH and LG._FAM1_L2SP_FLAG == F.FLAG_L2SP and LG._FAM1_L2SP_REF_FLAG == F.FLAG_REF
    assert LG._FAM1_SHARE_FLAGS == ("--map-hires-share-target", "--map-hires-share-every", "--map-hires-share-group", "--map-hires-w-bounds")
    assert LG._map_trunk_gs_scale([F.FLAG_DETACH]) == (0.0, None)
    assert LG._map_trunk_gs_scale([F.FLAG_DETACH, "--map-hires-trunk-grad-scale", "0.0"]) == (0.0, None)
    s, why = LG._map_trunk_gs_scale([F.FLAG_DETACH, "--map-hires-trunk-grad-scale", "0.5"])
    assert s != s and "one stop-gradient" in why
    assert LG._map_trunk_gs_scale(["--w-map-hires", "1"]) == (1.0, None)                          # absent: untouched


# =========================================================================== #
# FL2 -- the L2-SP anchor                                                      #
# =========================================================================== #
LAM = 0.37


def _ref_file(model, tmp_path, drop=None, reshape=None, seed=3):
    g = torch.Generator().manual_seed(seed)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for k, v in sd.items():
        if k.startswith(TRUNK) and v.is_floating_point():
            sd[k] = v + 0.05 * torch.randn(v.shape, generator=g, dtype=v.dtype)
    if drop:
        sd.pop(drop)
    if reshape:
        sd[reshape] = torch.zeros(1)
    p = tmp_path / "ref.pt"
    torch.save({"model": sd, "kind": "ema_model_only"}, p)
    return p, sd


def _l2sp_args(path, lam=LAM, **over):
    return _a(w_trunk_l2sp=lam, r9_trunk_l2sp_ref=str(path), **over)


def _l2sp_model(tmp_path, lam=LAM):
    model, cfg = W._build(banded=True)
    p, sd = _ref_file(model, tmp_path)
    a = _l2sp_args(p, lam)
    F.attach_weight(model, a)
    F.attach_anchor(model, a)
    F.anchor_check(model, a)
    return model, cfg, a, sd


def _term_grad_identity(model, sd):
    for p in model.parameters():
        p.grad = None
    t = F.loss_term(model, {})
    assert t is not None
    t.backward()
    enc = F.trainable_encoder_params(model)
    assert enc and all(p.grad is not None for p in enc.values())
    assert sum(float(p.grad.abs().sum()) for p in enc.values()) > 0.0                             # NON-ZERO on core.encoder ...
    assert [n for n, p in model.named_parameters() if n not in enc and p.grad is not None] == []  # ... and on core.encoder ONLY
    for n, p in enc.items():                                                                      # exactly 2 lambda (theta - theta_0)
        want = 2.0 * LAM * (p.detach() - sd[n].to(p.dtype))
        assert torch.allclose(p.grad, want, rtol=1e-5, atol=1e-7), n


def test_FL2_the_term_gradient_is_nonzero_on_the_encoder_only_and_is_2_lambda_dtheta(tmp_path):
    model, _cfg, _a_, sd = _l2sp_model(tmp_path)
    _term_grad_identity(model, sd)


def test_FL2_theta0_is_frozen_and_never_a_trainable_or_a_state_dict_key(tmp_path):
    model, _cfg, _a_, sd = _l2sp_model(tmp_path)
    anc = getattr(model, F.MODEL_ATTR_ANCHOR)
    assert all(not r.requires_grad for r in anc.refs.values())
    assert not any("l2sp" in k for k in model.state_dict()) and not any("l2sp" in n for n, _ in model.named_parameters())
    ids = {id(p) for p in model.parameters()}
    assert not any(id(r) in ids for r in anc.refs.values())
    assert set(anc.refs) == set(F.trainable_encoder_params(model))
    assert sorted(model.state_dict()) == sorted(W._build(banded=True)[0].state_dict())            # the state_dict is the tip's, key for key
    snap = {n: r.clone() for n, r in anc.refs.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(2):                                                                            # training the model never moves theta_0
        opt.zero_grad()
        F.loss_term(model, {}).backward()
        opt.step()
    assert [n for n in snap if not torch.equal(snap[n], anc.refs[n])] == []


def test_FL2_lambda_zero_or_flag_absent_means_the_term_is_absent_bit_for_bit(tmp_path):
    off, cfg = W._build(banded=True)
    lo = W._losses(off, cfg)
    off.zero_grad(set_to_none=True)
    lo["loss"].backward()
    g_off = {n: p.grad.clone() for n, p in off.named_parameters() if p.grad is not None}
    zero, cfg0 = W._build(banded=True)
    F.attach_weight(zero, _a(w_trunk_l2sp=0.0))                                                   # the default: nothing is attached
    F.attach_anchor(zero, _a(w_trunk_l2sp=0.0))
    assert not hasattr(zero, F.MODEL_ATTR_W) and not hasattr(zero, F.MODEL_ATTR_ANCHOR) and not hasattr(zero, F.MODEL_ATTR_REF)
    lz = W._losses(zero, cfg0)
    assert F.LOSS_KEY not in lz and F.LOSS_KEY_W not in lz and sorted(lz) == sorted(lo)
    zero.zero_grad(set_to_none=True)
    lz["loss"].backward()
    g_z = {n: p.grad.clone() for n, p in zero.named_parameters() if p.grad is not None}
    assert torch.equal(lz["loss"], lo["loss"]) and sorted(g_z) == sorted(g_off) and [n for n in g_off if not torch.equal(g_z[n], g_off[n])] == []
    # weight attribute present but 0.0: still absent (exactly 0 contribution)
    setattr(zero, F.MODEL_ATTR_W, 0.0)
    assert F.loss_term(zero, {}) is None


def _on_off(tmp_path):
    off, cfg = W._build(banded=True)
    lo = W._losses(off, cfg)
    on, cfg2, a, sd = _l2sp_model(tmp_path)
    ln = W._losses(on, cfg2)
    return lo, ln, on


def _l2sp_in_loss(lo, ln, on):
    sq = float(getattr(on, F.MODEL_ATTR_ANCHOR).sq_dist())
    assert sq > 0.0
    assert float(ln[F.LOSS_KEY]) == pytest.approx(sq, rel=1e-6) and float(ln[F.LOSS_KEY_W]) == pytest.approx(LAM * sq, rel=1e-6)
    assert float(ln["loss"]) - float(lo["loss"]) == pytest.approx(LAM * sq, rel=1e-4)             # the trainer's OWN loss = OFF loss + lambda * ||theta - theta_0||^2
    assert torch.isfinite(ln[F.LOSS_KEY])


def test_FL2_compute_losses_v3_adds_lambda_times_the_squared_distance_with_its_own_keys(tmp_path):
    lo, ln, on = _on_off(tmp_path)
    assert F.LOSS_KEY not in lo
    _l2sp_in_loss(lo, ln, on)


def test_FL2_an_eval_forward_adds_nothing(tmp_path):
    model, _cfg, _a_, _sd = _l2sp_model(tmp_path)
    model.eval()
    assert F.loss_term(model, {}) is None


def test_FL2_MUTATION_without_the_sum_of_squares_or_without_the_call_the_tests_go_RED(tmp_path, monkeypatch):
    model, _cfg, _a_, sd = _l2sp_model(tmp_path)
    orig = F.Anchor.sq_dist
    monkeypatch.setattr(F.Anchor, "sq_dist", lambda self: 0.0 * orig(self))                       # remove the term's value
    with pytest.raises(AssertionError):
        _term_grad_identity(model, sd)
    monkeypatch.undo()
    _term_grad_identity(model, sd)                                                                # restored: GREEN
    lo, ln, on = _on_off(tmp_path)
    monkeypatch.setattr(T._fam1, "loss_term", lambda model, extra: None)                          # remove the call's effect from compute_losses_v3
    lo2 = W._losses(on, W._build(banded=True)[1])
    with pytest.raises((AssertionError, KeyError)):
        _l2sp_in_loss(lo, lo2, on)
    monkeypatch.undo()
    _l2sp_in_loss(lo, ln, on)


def test_FL2_the_single_hop_lines_exist_once_in_every_caller():
    tr = (ROOT / "scripts" / "refc_v3_train.py").read_text(encoding="utf-8")
    for needle in ("_fam1.register_dvb_levers(_dvb.register)", "_fam1.pin_args(args)", "_fam1.add_arguments(g8)", "_fam1.attach_weight(model, args)",
                   "_fam1.attach_anchor(model, args)", "_fam1.anchor_check(model, args)", "_l2sp_term = _fam1.loss_term(model, extra)", "loss = loss + _l2sp_term"):
        assert tr.count(needle) == 1, needle
    assert tr.index("_fam1.attach_weight(model, args)") < tr.index("_dvb.refuse_on_mismatch(model, args, build_parser(), where=\"train\")")        # before G-DVB reads it
    assert tr.index("_fam1.attach_anchor(model, args)") < tr.index("_dvb.refuse_on_mismatch(model, args, build_parser(), where=\"train\")")
    assert tr.index("_l2sp_term = _fam1.loss_term(model, extra)") < tr.index('    return {"loss": loss, "traj": loss_traj')                  # after every other term, before the return
    assert (ROOT / "tanitad" / "eval" / "refcv7_loader.py").read_text(encoding="utf-8").count("tr._fam1.attach_weight(model, args)") == 1
    assert (ROOT / "scripts" / "g_box_overfit.py").read_text(encoding="utf-8").count("tr._fam1.attach_weight(m, a)") == 1
    p = T.build_parser()
    d = p.parse_args(["--arm", "hier", "--out", "z"])
    assert d.w_trunk_l2sp == 0.0 and d.r9_trunk_l2sp_ref is None and d.r9_map_hires_detach_trunk is False                           # every default OFF
    n = p.parse_args(["--arm", "hier", "--out", "z", "--w-trunk-l2sp", "0.5", "--r9-trunk-l2sp-ref", "x.pt", "--r9-map-hires-detach-trunk"])
    assert (n.w_trunk_l2sp, n.r9_trunk_l2sp_ref, n.r9_map_hires_detach_trunk) == (0.5, "x.pt", True)


def test_FL2_refusals(tmp_path):
    F.pin_args(argparse.Namespace())
    F.pin_args(_l2sp_args("x.pt"))
    with pytest.raises(SystemExit, match="without --r9-trunk-l2sp-ref"):
        F.pin_args(_a(w_trunk_l2sp=0.5))
    with pytest.raises(SystemExit, match="without --w-trunk-l2sp > 0"):
        F.pin_args(_a(r9_trunk_l2sp_ref="x.pt"))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(SystemExit, match="finite number >= 0"):
            F.pin_args(_l2sp_args("x.pt", bad))
    with pytest.raises(SystemExit, match="perc-rig"):
        F.pin_args(_l2sp_args("x.pt", r9_perc_rig=True))
    with pytest.raises(SystemExit, match="unfilled placeholder"):
        F.pin_args(_l2sp_args("@@FILL:REF@@"))
    model, _cfg = W._build(banded=True)
    with pytest.raises(SystemExit, match="no such file"):
        F.attach_anchor(model, _l2sp_args(tmp_path / "absent.pt"))
    enc = sorted(F.trainable_encoder_params(model))
    p, _ = _ref_file(model, tmp_path, drop=enc[0])
    with pytest.raises(SystemExit, match="absent from the ref"):
        F.attach_anchor(model, _l2sp_args(p))
    p, _ = _ref_file(model, tmp_path, reshape=enc[0])
    with pytest.raises(SystemExit, match="shape"):
        F.attach_anchor(model, _l2sp_args(p))
    model.zero_grad()
    setattr(model, F.MODEL_ATTR_W, 0.5)                                                           # a weight with no anchor built: the loss refuses, never silently skips
    with pytest.raises(SystemExit, match="no anchor was built"):
        F.loss_term(model, {})


def test_FL2_G_DVB_registered_and_reads_the_build_both_ways(tmp_path):
    assert D.coverage(T.build_parser()) == []
    assert D.REGISTRY["w_trunk_l2sp"].kind == "loss" and D.REGISTRY["r9_trunk_l2sp_ref"].kind == "built" and D.REGISTRY["r9_map_hires_detach_trunk"].kind == "built"
    model, _cfg, a, _sd = _l2sp_model(tmp_path)
    plain, _ = W._build(banded=True)
    cw, cr = D.REGISTRY["w_trunk_l2sp"].check, D.REGISTRY["r9_trunk_l2sp_ref"].check
    assert cw(model, a) == [] and cr(model, a) == [] and cw(plain, _a()) == [] and cr(plain, _a()) == []
    assert cw(plain, a) and cr(plain, a)                                                          # declared, never built (a replay that lost the attach hop)
    assert cw(model, _a()) and cr(model, _a())                                                    # built, never declared
    assert cw(model, _l2sp_args(a.r9_trunk_l2sp_ref, 0.9))                                        # the weight the loss reads != argv's
    assert cr(model, _l2sp_args("other.pt"))


def test_FL2_G_LIVE_rule_is_coupled_to_the_trainers_weight_registry():
    assert "w_trunk_l2sp" in T.REFC_WEIGHT_GATES and "w_trunk_l2sp" in LG.LIVE_WEIGHT_RULES
    ns = T.build_parser().parse_args(["--arm", "hier", "--out", "z", "--w-trunk-l2sp", "0.5", "--r9-trunk-l2sp-ref", "x.pt"])
    terms, problems = LG.declared_terms(T, ns)
    assert problems == [] and [t["keys"] for t in terms if t["id"] == "w_trunk_l2sp"] == [["trunk_l2sp"]]
    off, problems0 = LG.declared_terms(T, T.build_parser().parse_args(["--arm", "hier", "--out", "z"]))
    assert problems0 == [] and not [t for t in off if t["id"] == "w_trunk_l2sp"]
    ok, _why = T.REFC_WEIGHT_GATES["w_trunk_l2sp"]["gate"](ns)
    assert ok
    assert not T.REFC_WEIGHT_GATES["w_trunk_l2sp"]["gate"](argparse.Namespace(w_trunk_l2sp=0.5, r9_trunk_l2sp_ref=None))[0]


# =========================================================================== #
# the calibration tool                                                         #
# =========================================================================== #
def _vec_share(lam, a, go):
    g = go + lam * a
    return float((lam * a).dot(g) / g.dot(g))


def test_CAL_orthogonal_case_has_the_closed_form_answer():
    A, B, G_ = 4.0, 0.0, 9.0                                                                      # a = [2, 0], g_o = [0, 3]
    lam = CAL.solve_lambda(A, B, G_, 0.02)
    assert lam == pytest.approx((0.02 * 9.0 / (0.98 * 4.0)) ** 0.5, rel=1e-12)
    assert CAL.share_at(lam, A, B, G_) == pytest.approx(0.02, abs=1e-13)
    assert _vec_share(lam, torch.tensor([2.0, 0.0], dtype=torch.float64), torch.tensor([0.0, 3.0], dtype=torch.float64)) == pytest.approx(0.02, abs=1e-13)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_CAL_general_vectors_including_an_opposing_gradient(seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(50, generator=g, dtype=torch.float64)
    go = torch.randn(50, generator=g, dtype=torch.float64) * 3.0 + (-0.7 * a if seed % 2 else 0.4 * a)         # B < 0 for odd seeds
    A, B, G_ = float(a.dot(a)), float(a.dot(go)), float(go.dot(go))
    for t in (0.02, 0.1, 0.5):
        lam = CAL.solve_lambda(A, B, G_, t)
        assert lam > 0.0 and _vec_share(lam, a, go) == pytest.approx(t, abs=1e-10)


def test_CAL_tensors_to_record_and_cli(tmp_path, capsys):
    theta = {"core.encoder.w": torch.tensor([[1.0, 0.0]]), "core.encoder.b": torch.tensor([3.0])}
    ref = {"core.encoder.w": torch.tensor([[0.0, 0.0]]), "core.encoder.b": torch.tensor([3.0])}
    grads = {"core.encoder.w": torch.tensor([[0.0, 3.0]]), "core.encoder.b": torch.tensor([0.0])}
    rec = CAL.calibrate(theta, ref, grads, 0.02)
    assert (rec["A"], rec["B"], rec["G"], rec["n_tensors"], rec["n_elements"]) == (4.0, 0.0, 9.0, 2, 3)
    assert rec["lambda"] == pytest.approx(0.2142857142857, abs=1e-9) and rec["share_at_literal"] == pytest.approx(0.02, abs=2e-4) and rec["literal_text"] == "0.2143"
    torch.save({"model": theta}, tmp_path / "m.pt")
    torch.save({"model": ref}, tmp_path / "r.pt")
    torch.save(grads, tmp_path / "g.pt")
    assert CAL.main(["--model-ckpt", str(tmp_path / "m.pt"), "--ref-ckpt", str(tmp_path / "r.pt"), "--grads", str(tmp_path / "g.pt"), "--out", str(tmp_path / "o.json")]) == 0
    assert "LITERAL --w-trunk-l2sp 0.2143" in capsys.readouterr().out
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["lambda"] == rec["lambda"]
    with pytest.raises(ValueError, match="outside"):
        CAL.calibrate(theta, ref, {"x.w": torch.ones(1)}, 0.02)
    with pytest.raises(ValueError, match="absent"):
        CAL.calibrate(theta, ref, {"core.encoder.zz": torch.ones(1)}, 0.02)
    with pytest.raises(ValueError, match="no gradient at this state"):
        CAL.solve_lambda(0.0, 0.0, 1.0)                                                           # theta == theta_0: step 0 of a fresh run
    with pytest.raises(ValueError, match="nothing to take a share of"):
        CAL.solve_lambda(1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="target"):
        CAL.solve_lambda(1.0, 0.0, 1.0, 1.0)


def test_CAL_on_the_tiny_real_model_the_grad_share_of_the_anchor_term_at_the_solved_lambda_is_the_target(tmp_path):
    model, cfg, _a_, sd = _l2sp_model(tmp_path)
    delattr(model, F.MODEL_ATTR_W)                                                                # the non-anchor loss only
    losses = W._losses(model, cfg)
    g_o = CAL.encoder_grads(model, losses["loss"])
    theta = {n: p.detach() for n, p in model.named_parameters() if n.startswith(TRUNK)}
    rec = CAL.calibrate(theta, sd, g_o, 0.02, digits=12)
    lam = rec["lambda"]
    losses2 = W._losses(model, cfg)                                                               # the same forward (seeded): total = non-anchor loss + lambda * sq
    anchor = getattr(model, F.MODEL_ATTR_ANCHOR)
    term = lam * anchor.sq_dist()
    total = losses2["loss"] + term
    groups = {"trunk": list(F.trainable_encoder_params(model).values())}
    row = GS.measure({"l2sp": term}, total, groups)
    assert row["gs_trunk_proj_l2sp"] == pytest.approx(0.02, abs=2e-4)                              # the programme's own statistic, on the real model, at the solved lambda
    assert rec["share_at_lambda"] == pytest.approx(0.02, abs=1e-12)


# =========================================================================== #
# the generated arm docs and the gate                                         #
# =========================================================================== #
def _docs():
    d1b = (RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes()
    return json.loads(d1b.decode("utf-8")), json.loads((RUNS / "r9e3_K2DC02_fl1.argv.json").read_text(encoding="utf-8")), json.loads((RUNS / "r9e3_K2DC02_fl2.argv.json").read_text(encoding="utf-8")), d1b


def test_ARMS_regenerate_byte_equal_and_differ_from_D1_by_exactly_the_lever():
    d1, fl1, fl2, d1b = _docs()
    a, b = MK.build(d1, d1b)
    assert MK.E3.dump(a).encode("utf-8") == (RUNS / "r9e3_K2DC02_fl1.argv.json").read_bytes() and MK.E3.dump(b).encode("utf-8") == (RUNS / "r9e3_K2DC02_fl2.argv.json").read_bytes()
    assert fl1["base_sha256"] == fl2["base_sha256"] == hashlib.sha256(d1b).hexdigest()
    pd = dict(MK.E3.pairs(d1["argv"]))
    p1, p2 = dict(MK.E3.pairs(fl1["argv"])), dict(MK.E3.pairs(fl2["argv"]))
    diff1 = sorted(f for f in set(pd) | set(p1) if pd.get(f) != p1.get(f))
    diff2 = sorted(f for f in set(pd) | set(p2) if pd.get(f) != p2.get(f))
    rig = ["--out", "--wsd-branch-from", "--wsd-branch-decay", "--steps"]                                                     # PREREG s3a: the rig flags
    assert diff1 == sorted([*rig, "--w-map-hires", F.FLAG_DETACH, *LG._FAM1_SHARE_FLAGS])
    assert diff2 == sorted([*rig, F.FLAG_L2SP, F.FLAG_REF])
    for p in (p1, p2):
        assert p["--wsd-branch-from"] == [LG._FAM1_SRC_CKPT] == [MK.SRC_CKPT] and p["--wsd-branch-decay"] == ["12780"] and p["--steps"] == ["73280"]
    assert p1["--w-map-hires"] == ["@@FILL:W_MAP_HIRES_AT_60500@@"] and F.FLAG_DETACH in p1
    assert p2[F.FLAG_L2SP] == ["@@FILL:L2SP_LAMBDA@@"] and p2[F.FLAG_REF] == p2["--init-from"] == ["/home/nvidia/r8ns/ckpt/ckpt_ema_48852.pt"] and "--w-map-hires" in p2
    assert all(f not in p1 for f in LG._FAM1_SHARE_FLAGS) and all(f in p2 for f in LG._FAM1_SHARE_FLAGS)                       # FL1 drops the controller, FL2 keeps it
    assert fl1["profile"] == "refcv9-full-fl1" and fl2["profile"] == "refcv9-full-fl2" and fl1["steps"] == fl2["steps"] == 73280 and d1["steps"] == 36000
    assert fl1["placeholders"] == ["@@FILL:W_MAP_HIRES_AT_60500@@"] and fl2["placeholders"] == ["@@FILL:L2SP_LAMBDA@@"]
    for doc, other_out in ((fl1, "fl1"), (fl2, "fl2")):
        assert MK.E3.flag_value(doc["argv"], "--out").endswith("-" + other_out)


def _fl_src(tmp_path, with_sha=True, sha=None):
    """A tiny stand-in for the capture dir (fl_src/e3_s60500): ckpt.pt, E3's config.json and (when captured) the SHA256 file the capture script writes."""
    src = tmp_path / "flsrc"
    src.mkdir(exist_ok=True)
    (src / "ckpt.pt").write_bytes(b"captured-step-60500")
    e3 = json.loads((RUNS / "r9e3_K2DC02.argv.json").read_text(encoding="utf-8"))
    (src / "config.json").write_text(json.dumps({"argv_effective": e3["argv"]}), encoding="utf-8")
    if with_sha:
        h = sha or hashlib.sha256(b"captured-step-60500").hexdigest()
        (src / "SHA256").write_text(f"{h}  ckpt.pt\n{hashlib.sha256((src / 'config.json').read_bytes()).hexdigest()}  config.json\n", encoding="utf-8")
    return src


def _filled(doc, w_map="3.17", lam="0.2143", branch=None):
    return [{"@@FILL:W_MAP_HIRES_AT_60500@@": w_map, "@@FILL:L2SP_LAMBDA@@": lam}.get(t, branch if (branch is not None and t == LG._FAM1_SRC_CKPT) else t) for t in doc["argv"]]


@pytest.mark.parametrize("which", ["fl1", "fl2"])
def test_ARMS_PLACEHOLDERS_the_gate_and_the_trainer_REFUSE_until_filled(which):
    d1, fl1, fl2, _ = _docs()
    doc = fl1 if which == "fl1" else fl2
    prof = LG.PROFILES[doc["profile"]]
    refusals, _pend = LG.profile_argv_rules(prof, doc["argv"])
    if which == "fl1":
        assert any("W-MAP-HIRES" in r and "not a number" in r for r in refusals), refusals        # the weight placeholder: the GATE refuses it
    with pytest.raises(SystemExit):
        T.build_parser().parse_args(doc["argv"])                                                   # a numeric placeholder: the trainer's argparse refuses it (float parse)
    ns = T.build_parser().parse_args(_filled(doc))                                                 # fully filled: parses ...
    F.pin_args(ns)                                                                                 # ... and passes the FAM-1 pins
    # a path placeholder that survives to the trainer is refused by name (the rig itself has none; the guard stays for a hand-edited argv)
    ns2 = T.build_parser().parse_args(_filled(doc, branch="@@FILL:SRC@@"))
    with pytest.raises(SystemExit, match="unfilled placeholder"):
        F.pin_args(ns2)


@pytest.mark.parametrize("which", ["fl1", "fl2"])
def test_ARMS_filled_argv_adds_no_static_gate_refusal_beyond_D1s(which, tmp_path):
    d1, fl1, fl2, _ = _docs()
    doc = fl1 if which == "fl1" else fl2
    src = _fl_src(tmp_path)
    d1src = tmp_path / "d1src"
    d1src.mkdir()
    (d1src / "ckpt_full_30000.pt").write_bytes(b"x")
    e3 = json.loads((RUNS / "r9e3_K2DC02.argv.json").read_text(encoding="utf-8"))
    (d1src / "config.json").write_text(json.dumps({"argv_effective": e3["argv"]}), encoding="utf-8")
    ctl, _ = LG.profile_argv_rules(LG.PROFILES["refcv9-full-d1"], d1["argv"], pmap=[("/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02", str(d1src))])
    pmap = [("/home/nvidia/r8ns/r9e3/fl_src/e3_s60500", str(src))]
    got, _ = LG.profile_argv_rules(LG.PROFILES[doc["profile"]], _filled(doc), pmap=pmap)
    assert [r for r in got if r not in ctl] == [], [r for r in got if r not in ctl]                  # on the FL rig the filled argv adds NOTHING beyond D1's (the D1 rig's own D1-BRANCH rows are not in `got`)
    # MUTATION of the rule: a branch that changes another flag is still refused (the delta is exactly the lever's)
    mut = list(_filled(doc))
    mut[mut.index("--lr") + 1] = "2e-4"
    refused, _ = LG.profile_argv_rules(LG.PROFILES[doc["profile"]], mut, pmap=pmap)
    assert any("D1-BRANCH" in r and "--lr" in r for r in refused)
    # a FL lever flag on the OTHER arm's profile is refused (FL2's flags are not an admitted delta of FL1)
    other = LG.PROFILES["refcv9-full-fl2" if which == "fl1" else "refcv9-full-fl1"]
    cross, _ = LG.profile_argv_rules(other, _filled(doc), pmap=pmap)
    assert any("D1-BRANCH" in r for r in cross), cross


def test_ARMS_open_items_are_classified_on_the_FL_profiles_only_and_fail_closed_elsewhere():
    d1, fl1, fl2, _ = _docs()
    for doc, flag in ((fl1, F.FLAG_DETACH), (fl2, F.FLAG_REF)):
        on_d1 = [r for r in LG.open_item_reasons(LG.PROFILES["refcv9-full-d1"], doc["argv"]) if flag in r]
        on_fl = [r for r in LG.open_item_reasons(LG.PROFILES[doc["profile"]], doc["argv"]) if flag in r]
        assert on_d1 and not on_fl, (flag, on_d1, on_fl)
    ctl = set(LG.open_item_reasons(LG.PROFILES["refcv9-full-d1"], d1["argv"]))
    for doc in (fl1, fl2):
        assert set(LG.open_item_reasons(LG.PROFILES[doc["profile"]], doc["argv"])) <= ctl


def test_ARMS_the_gate_lever_hops_are_mutation_checked():
    d1, fl1, fl2, _ = _docs()
    src = (ROOT / "scripts" / "refc_v3_train.py").read_bytes().decode("utf-8")
    for doc in (fl1, fl2):
        assert LG.lever_attach_reasons(LG.PROFILES[doc["profile"]], doc["argv"], src)[0] == []
    mut = src.replace("_fam1.attach_anchor(model, args)", "pass", 1)
    assert LG.lever_attach_reasons(LG.PROFILES["refcv9-full-fl2"], fl2["argv"], mut)[0]               # delete the attach hop: DECLARED and never BUILT
    mut2 = src.replace("_mgs.attach(model, args)", "pass")
    assert LG.lever_attach_reasons(LG.PROFILES["refcv9-full-fl1"], fl1["argv"], mut2)[0]


def test_ARMS_the_gate_SHARE_ALARM_reads_FL1_as_the_exact_zero_stop_gradient():
    d1, fl1, fl2, _ = _docs()
    argv = _filled(fl1)
    prof = LG.PROFILES["refcv9-full-fl1"]
    sh = prof["map_share_alarm"]
    rows = [{"step": 50, sh["row_key"]: 0.0}, {"step": 100, sh["row_key"]: 0.0}]
    reasons, det = LG.full_profile_live_reasons(prof, argv, argv, rows, None)
    assert not any("SHARE-ALARM" in r for r in reasons), reasons
    assert det["share_alarm"]["mode"].startswith("stop-gradient")
    bad, _ = LG.full_profile_live_reasons(prof, argv, argv, [{"step": 50, sh["row_key"]: 0.0123}], None)
    assert any("OP-VOID" in r for r in bad)


def test_PROFILES_the_two_FL_profiles_are_registered_and_inherit_D1():
    for n in ("refcv9-full-fl1", "refcv9-full-fl2"):
        p, d1 = LG.PROFILES[n], LG.PROFILES["refcv9-full-d1"]
        assert p["name"] == n and p["required_flags"] == d1["required_flags"] and p["refuse_fill_placeholders"] and "refuse_fill_placeholders" not in d1
        assert {k: v for k, v in p["required_values"].items() if k not in ("--steps", "--wsd-branch-decay")} == {k: v for k, v in d1["required_values"].items() if k not in ("--steps", "--wsd-branch-decay")}
        assert (p["required_values"]["--steps"], p["required_values"]["--wsd-branch-decay"]) == ("73280", "12780") and p["lr_schedule_rule"]["probe_literal"] == LG._FAM1_PROBE   # the rig (s3a), not D1's
        assert p["wsd_branch_rule"]["delta"] == d1["wsd_branch_rule"]["delta"] and p["wsd_branch_rule"]["optional_delta"]
        assert n in LG._R9F_WCOST_PROFILES and "--wsd-branch-from" in LG.BUILD_INPUT_EXTRA[n]
    assert "--r9-trunk-l2sp-ref" in LG.BUILD_INPUT_EXTRA["refcv9-full-fl2"]


# =========================================================================== #
# BRIEF2 item 1 -- the trainer's own branch preflight must ADMIT the active lever (reachability from the caller)          #
# =========================================================================== #
from tanitad.train import lr_schedule as LRS  # noqa: E402


def _branch_world(tmp_path):
    """A tiny source run: its config.json carries argv_effective = E3's real argv (so the trainer's REAL parser reads it), and a stub ckpt beside it."""
    e3 = json.loads((RUNS / "r9e3_K2DC02.argv.json").read_text(encoding="utf-8"))
    src = tmp_path / "e3src"
    src.mkdir()
    (src / "ckpt.pt").write_bytes(b"x")
    (src / "config.json").write_text(json.dumps({"argv_effective": e3["argv"]}), encoding="utf-8")
    return e3, src, T.build_parser()


def _branch_args(e3, src, p, drop=(), set_=(), add=()):
    """E3's argv -> the branch's argv: --out / --steps / --wsd-branch-from / --wsd-branch-decay (the 4-flag delta) + the given flag edits."""
    pairs = MK.E3.pairs(e3["argv"])
    sets = {"--out": [str(src.parent / "br")], "--steps": ["73280"], "--wsd-branch-from": [str(src / "ckpt.pt")], "--wsd-branch-decay": ["12780"]}
    sets.update(dict(set_))
    have = {f for f, _ in pairs}
    res = [(f, sets.get(f, v)) for f, v in pairs if f not in drop]
    res += [(f, v) for f, v in sets.items() if f not in have]                                           # the branch flags E3's argv does not carry
    res += [(f, v) for f, v in add]
    return p.parse_args(MK.E3.E2.flat(res))


FL1_EDIT = dict(drop=tuple(MK.SHARE_FLAGS), set_=[("--w-map-hires", ["3.17"])], add=[(F.FLAG_DETACH, [])])
FL2_EDIT = dict(set_=[], add=[(F.FLAG_L2SP, ["0.2143"]), (F.FLAG_REF, ["/x/ref.pt"])])


@pytest.mark.parametrize("which,edit", [("FL1", FL1_EDIT), ("FL2", FL2_EDIT)])
def test_EXEMPT_the_trainers_branch_preflight_admits_exactly_the_active_levers_keys(tmp_path, which, edit):
    e3, src, p = _branch_world(tmp_path)
    plain = _branch_args(e3, src, p)
    assert LRS.branch_preflight(plain, p)["ckpt"] == src / "ckpt.pt"                                     # the plain branch (today's behaviour) passes, extra_exempt defaulted
    assert F.branch_exempt(plain) == frozenset()                                                         # no lever on => nothing exempted
    on = _branch_args(e3, src, p, **edit)
    ex = F.branch_exempt(on)
    assert ex
    with pytest.raises(SystemExit, match="differs from the source run"):
        LRS.branch_preflight(on, p)                                                                      # the DEFECT the MM found: WITHOUT the exemption the lever argv is refused
    assert LRS.branch_preflight(on, p, ex)["ckpt"] == src / "ckpt.pt"                                    # WITH it: admitted
    # the lever argv + ONE other changed key still REFUSES, and the refusal names that key
    other = _branch_args(e3, src, p, **dict(edit, set_=list(edit["set_"]) + [("--lr", ["2e-4"])]))
    with pytest.raises(SystemExit, match="--lr"):
        LRS.branch_preflight(other, p, F.branch_exempt(other))
    # CONTROL: the same lever KEYS with the lever OFF refuse (the exemption is computed from the lever being ON)
    if which == "FL1":
        off = _branch_args(e3, src, p, **dict(edit, add=[]))                                             # fixed weight + dropped controller but NO detach
    else:
        off = _branch_args(e3, src, p, set_=[], add=[(F.FLAG_REF, ["/x/ref.pt"])])                       # a ref without a weight
    assert F.branch_exempt(off) == frozenset()
    with pytest.raises(SystemExit, match="differs from the source run"):
        LRS.branch_preflight(off, p, F.branch_exempt(off))


def test_EXEMPT_the_exemption_sets_are_exactly_the_levers_keys():
    assert F.branch_exempt(_a(r9_map_hires_detach_trunk=True)) == {"r9_map_hires_detach_trunk", "w_map_hires", *F.SHARE_DESTS}
    assert F.branch_exempt(_a(w_trunk_l2sp=0.5, r9_trunk_l2sp_ref="/x")) == {"w_trunk_l2sp", "r9_trunk_l2sp_ref"}
    assert F.branch_exempt(_a()) == frozenset() and F.branch_exempt(_a(w_trunk_l2sp=0.0, r9_trunk_l2sp_ref="/x")) == frozenset()
    assert tuple(F.SHARE_DESTS) == tuple(f[2:].replace("-", "_") for f in LG._FAM1_SHARE_FLAGS) == tuple(f[2:].replace("-", "_") for f in MK.SHARE_FLAGS)
    assert LRS.BRANCH_EXEMPT == frozenset({"out", "steps", "wsd_branch_from", "wsd_branch_decay", "save_at"})  # the standing set is NOT widened


def test_EXEMPT_MUTATION_the_trainers_call_passes_the_exemption_and_without_it_the_FL1_argv_is_refused(tmp_path):
    """The call site: the trainer must hand the lever's keys to branch_preflight. Mutate the call in a COPY of the source and the structural check goes RED."""
    src = (ROOT / "scripts" / "refc_v3_train.py").read_bytes().decode("utf-8").replace("\r\n", "\n")
    good = "_lrs.branch_preflight(args, build_parser(), _fam1.branch_exempt(args) | _r9p.branch_exempt(args))"
    assert src.count(good) == 1
    assert good not in src.replace(good, "_lrs.branch_preflight(args, build_parser())")                  # the mutated copy no longer contains the hop
    e3, s, p = _branch_world(tmp_path)
    on = _branch_args(e3, s, p, **FL1_EDIT)
    with pytest.raises(SystemExit):
        LRS.branch_preflight(on, p)                                                                      # the behavioural mutation: no exemption => refused


def test_EXEMPT_the_dose_resume_guard_lets_FL1_resume_a_controller_ON_checkpoint():
    """FL1 drops the controller, but its source ckpt.pt was written by a controller-ON run: `map_dose_ctl.resume_guard` refuses 'OFF + a state-carrying ckpt'."""
    from tanitad.train import map_dose_ctl as MDC
    state = {"model": {}, "step": 60500, MDC.STATE_KEY: {"w_eff": 3.17}}
    fl1 = _a(r9_map_hires_detach_trunk=True, map_hires_share_target=None)
    with pytest.raises(SystemExit, match="resume REFUSED"):
        MDC.resume_guard(state, None)                                                                    # the unhandled case: the defect
    ctl = dict(state)
    assert F.drop_dose_state(dict(state), _a(r9_map_hires_detach_trunk=False, map_hires_share_target=None)) is False
    with pytest.raises(SystemExit, match="resume REFUSED"):
        MDC.resume_guard(ctl, None)                                                                      # control: no detach => the key stays, still refused
    assert F.drop_dose_state(ctl, _a(r9_map_hires_detach_trunk=True, map_hires_share_target=0.02)) is False and MDC.STATE_KEY in ctl   # detach WITH a controller: untouched (pin_args refuses that pair)
    assert F.drop_dose_state(state, fl1) is True
    MDC.resume_guard(state, None)                                                                        # FL1: admitted (and a controller-OFF ckpt without the key is fine)
    src = (ROOT / "scripts" / "refc_v3_train.py").read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert src.count("        _fam1.drop_dose_state(state, args)") == 1 and src.index("_fam1.drop_dose_state(state, args)") < src.index("_mdc.resume_guard(state, _dose)")   # the hop, BEFORE the guard


# =========================================================================== #
# BRIEF2 item 2 -- the rig (PREREG s3a): the source is bound by CONTENT, and any @@FILL refuses                          #
# =========================================================================== #
@pytest.mark.parametrize("which", ["fl1", "fl2"])
def test_RIG_the_gate_refuses_while_the_capture_SHA256_is_absent_wrong_or_the_file_changed(which, tmp_path):
    d1, fl1, fl2, _ = _docs()
    doc = fl1 if which == "fl1" else fl2
    prof = LG.PROFILES[doc["profile"]]
    argv = _filled(doc)

    def pm(s):
        return [("/home/nvidia/r8ns/r9e3/fl_src/e3_s60500", str(s))]

    for n in "abcd":
        (tmp_path / n).mkdir()
    good, _ = LG.profile_argv_rules(prof, argv, pmap=pm(_fl_src(tmp_path / "a")))
    assert not [r for r in good if "D1-BRANCH" in r], good                                              # captured: bound
    absent, _ = LG.profile_argv_rules(prof, argv, pmap=pm(_fl_src(tmp_path / "b", with_sha=False)))
    assert any("no SHA256 file" in r for r in absent), absent                                           # the capture never completed
    wrong, _ = LG.profile_argv_rules(prof, argv, pmap=pm(_fl_src(tmp_path / "c", sha="0" * 64)))
    assert any("has sha256" in r and "capture recorded" in r for r in wrong), wrong                     # the bytes are not the captured ones
    s = _fl_src(tmp_path / "d")
    (s / "ckpt.pt").write_bytes(b"a different file")
    changed, _ = LG.profile_argv_rules(prof, argv, pmap=pm(s))
    assert any("has sha256" in r for r in changed), changed
    bad_steps = [("73281" if t == "73280" else t) for t in argv]                                        # the schedule is the rig's
    r2, _ = LG.profile_argv_rules(prof, bad_steps, pmap=pm(_fl_src(tmp_path / "a")))
    assert any("--steps" in r for r in r2), r2


@pytest.mark.parametrize("which", ["fl1", "fl2"])
def test_RIG_PLACEHOLDER_REFUSAL_the_gate_refuses_while_any_FILL_remains_and_not_after(which, tmp_path):
    d1, fl1, fl2, _ = _docs()
    doc = fl1 if which == "fl1" else fl2
    prof = LG.PROFILES[doc["profile"]]
    pm = [("/home/nvidia/r8ns/r9e3/fl_src/e3_s60500", str(_fl_src(tmp_path)))]
    raw, _ = LG.profile_argv_rules(prof, doc["argv"], pmap=pm)
    assert any(r.startswith("FILL-PLACEHOLDER") for r in raw), raw                                      # as generated: REFUSED, by name
    mut = [("1.5" if t.startswith("@@FILL") else t) for t in doc["argv"]] + ["--note", "@@FILL:X@@"]    # filled, but a placeholder smuggled into another flag
    assert any(r.startswith("FILL-PLACEHOLDER") for r in LG.profile_argv_rules(prof, mut, pmap=pm)[0])
    filled, _ = LG.profile_argv_rules(prof, _filled(doc), pmap=pm)
    assert not any(r.startswith("FILL-PLACEHOLDER") for r in filled)                                    # filled: the rule is silent
    assert LG.fill_placeholder_reasons(LG.PROFILES["refcv9-full-d1"], doc["argv"]) == []                # D1 carries no placeholder rule
    off = dict(prof, refuse_fill_placeholders=False)                                                    # MUTATION: the rule off => the named refusal is gone
    assert not any(r.startswith("FILL-PLACEHOLDER") for r in LG.profile_argv_rules(off, doc["argv"], pmap=pm)[0])


def test_RIG_the_probe_literal_is_the_closed_form_of_the_rig_and_D1_is_untouched():
    assert {int(k): float(v) for k, v in LG._FAM1_PROBE.items()} == {int(k): float(v) for k, v in LG._wsd_probe_expected(1000, 73280, 12780).items()}
    for n in ("refcv9-full-fl1", "refcv9-full-fl2"):
        pr = LG.PROFILES[n]
        assert pr["wsd_branch_rule"]["src_ckpt"] == "ckpt.pt" and pr["wsd_branch_rule"]["src_sha256_file"] == "SHA256"
        assert (pr["wsd_branch_rule"]["src_step"], pr["wsd_branch_rule"]["decay"], pr["wsd_branch_rule"]["steps"]) == (60500, 12780, 73280)
    assert LG.PROFILES["refcv9-full-d1"]["wsd_branch_rule"] == LG._R9F_BRANCH and "src_sha256_file" not in LG._R9F_BRANCH   # D1 keeps the old rule


# =========================================================================== #
# BRIEF2 item 2b -- the w_map_hires reader                                                                                #
# =========================================================================== #
def test_WMAP_reader_reads_the_weight_in_force_at_the_source_step(tmp_path):
    import r9_fam1_read_w_map as R
    rows = [{"step": 50, "loss": 1.0}, {"step": 250, "dc_w_before": 25.0, "dc_w_eff": 20.0}, {"step": 500, "dc_w_before": 20.0, "dc_w_eff": 11.5},
            {"step": 750, "dc_w_before": 11.5, "dc_w_eff": 9.25}, {"step": 800, "x": 1}]
    f = tmp_path / "m.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn", encoding="utf-8")                 # a torn last line while the run writes
    assert R.read(str(f), 500)["w_eff"] == 11.5 and R.read(str(f), 749)["w_eff"] == 11.5 and R.read(str(f), 750)["w_eff"] == 9.25 and R.read(str(f), 760)["w_eff"] == 9.25
    assert R.read(str(f), 800)["reached"] and not R.read(str(f), 900)["reached"]
    assert R.main([str(f), "--at", "800"]) == 0 and R.main([str(f), "--at", "900"]) == 2 and R.main([str(f), "--at", "100"]) == 3
    assert R.main([str(tmp_path / "missing.jsonl")]) == 3
