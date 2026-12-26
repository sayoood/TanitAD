"""refcv9 F1 (PREREG_F1_MAP_LEVER_2026-11-30): ``--r9-map-fpn`` (layer2 + up(layer3) + up(layer4) into the 10 cm map lift, zero-init) and
``--r9-map-pv-aux`` / ``--w-map-pv-aux`` (an image-plane aux loss on the GT map re-projected through the lift's own geometry).

The class this file exists for is CLAUDE.md's "built, tested, and UNREACHABLE FROM ITS CALLER", so in order:

  (1) STEP 0: with ``--r9-map-fpn`` ON and every projection zero-initialised, the forward EQUALS the OFF build's (max abs diff 0.0, bit for bit);
  (2) REACHABILITY: the trainer's own parser owns the flags (G-DVB two-way pin), the pins accept the arm's argv and refuse every wrong variant, the three
      builders pass the flags into the branch config, the core hands the stride-32 map in, the loss seam is called, the warm start NAMES the new keys;
  (3) a REAL gradient step: NON-ZERO on every new parameter with both flags on and w > 0, EXACTLY 0.0 on the aux head at w = 0, EXACTLY 0.0 on the banded head
      from the aux term alone (the control that proves the probe works at all);
  (4) the RE-PROJECTION: one labelled cell lands at the pixel the lift's own projection gives (checked against ``build_lift_geometry``'s raw col / row), and a
      cell BEHIND the camera lands nowhere;
  (5) the param count of the new modules (tiny build AND real resnet101 widths);
  (6) MUTATION: deleting the line that adds the aux loss turns the gradient test RED.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses as dc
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

import refc_v3_train as T  # noqa: E402
import test_map_only_ft as R  # noqa: E402
from tanitad.data.bev_raster import cell_centers_xy  # noqa: E402,F401
from tanitad.data.rig_projection import RigCamera  # noqa: E402
from tanitad.data.semantic_map_gt_fine import EXTENT_V2, NOT_SEEN_CODE  # noqa: E402
from tanitad.models import bev_lift as BL  # noqa: E402
from tanitad.models import map_fpn as FP  # noqa: E402
from tanitad.models import map_head_hires as H  # noqa: E402
from tanitad.models import refcv6_perception_branch as PB  # noqa: E402
from tanitad.models.trunk_shapes import frame_for_width  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv9_perc_rig as rig  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import map_f1_flag as F1  # noqa: E402

RUNS = ROOT / "ops" / "runs.d"
D0 = 16                                                       # tiny d_lift == d_model


def _argv_m1n20():
    return list(json.loads((RUNS / "r9e1_M1N20.argv.json").read_text(encoding="utf-8"))["argv"])


def _ns(fpn=True, pv=True, w=0.5, **over):
    a = dict(r9_map_fpn=fpn, r9_map_pv_aux=pv, w_map_pv_aux=w, r9_map_banded=True, map_hires="on", r9_train_only=None, r8_train_only_map=False)
    a.update(over)
    return argparse.Namespace(**a)


def _build(fpn: bool, pv: bool, w: float = 0.5, seed: int = 0):
    torch.manual_seed(seed)
    cfg = v3.refc_v3_smoke_config(hier=True)
    cfg.core.encoder = dc.replace(cfg.core.encoder, trunk="timm", trunk_name="resnet18.a1_in1k", trunk_pretrained=False, in_channels=9, image_size=64,
                                  image_width=None, trunk_frozen_bn=True)
    model = v3.RefCV3Model(cfg)
    model.core.encoder.enable_s8_tap()
    hcfg = H.MapHiresConfig(w_map_hires=1.0, x_max_m=float(EXTENT_V2.x_max_m), y_half_m=float(EXTENT_V2.y_half_m), d_lift=D0, d_model=D0, d_up=16,
                            dilations=(1, 2), grad_ckpt=True, near_lift_x_m=10.0, near_refine_blocks=1, banded=True, fpn=fpn, pv_aux=pv)
    model._map_hires = H.build_map_hires_branch(model, hcfg)
    model._w_map_hires = 1.0
    setattr(model, "_r9_map_banded", True)
    F1.attach(model, _ns(fpn, pv, w))
    h, wd = model.cfg.core.encoder.image_hw()
    frame = frame_for_width(int(wd), int(h))
    model._lift_bank_hires = H.HiresLiftGeometryBank({R.CLIP: RigCamera.nominal(frame, height_m=1.5, x_m=1.5)}, frame=frame, cfg=hcfg)
    model._map_hires_class_weight = torch.ones(8)
    model._map_lift_valid_mask = True
    model._w_map, model._w_box3d = 0.0, 0.0
    model._perception = PB.build_perception_branch(model, PB.PerceptionBranchConfig(w_map=0.0, w_box3d=1.0, bev_source="map_hires_pool"))
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():            # a TRAINED near lift / refine (zero-initialised at build: their grads would read 0)
        for n, p in model.named_parameters():
            if n.startswith(("_map_hires.near.", "_map_hires.near_refine.")):
                p.add_(0.02 * torch.randn(p.shape, generator=g))
    return model, cfg


def _forward(model, cfg, seed=5):
    cap = {}
    h = model.register_forward_hook(lambda mod, a, o: cap.__setitem__("o", o))
    try:
        batch = R._batch(cfg)
        torch.manual_seed(seed)
        model.train()
        losses = T.compute_losses_v3(model, batch, "cpu", mode="diffusion")
    finally:
        h.remove()
    return losses, cap["o"]


def _leaves(x, p=""):
    if torch.is_tensor(x):
        yield p, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, p + "." + str(k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, p + "[%d]" % i)


def _grads(model, cfg, which="loss"):
    losses, _ = _forward(model, cfg)
    model.zero_grad(set_to_none=True)
    losses[which].backward()
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}


def _nz(g):
    return g is not None and float(g.abs().sum()) > 0.0


def _new_names(model):
    return [n for n, _ in model.named_parameters() if n.startswith(("_map_hires.fpn.", "_map_hires.pv_aux."))]


def _copy_off_into(on, off):
    r = on.load_state_dict(off.state_dict(), strict=False)
    assert list(r.unexpected_keys) == []
    assert all(k.startswith(F1.NEW_PREFIXES) for k in r.missing_keys), r.missing_keys          # ONLY the new modules are missing from the OFF state
    return r.missing_keys


# =========================================================================== #
# (1) step 0                                                                   #
# =========================================================================== #
def test_STEP0_fpn_on_with_zero_init_equals_the_OFF_forward_bit_for_bit_and_pv_aux_adds_no_forward_path():
    off, cfg = _build(False, False)
    on, _ = _build(True, False)
    miss = _copy_off_into(on, off)
    assert miss and all(k.startswith("_map_hires.fpn.") for k in miss)
    assert all(float(p.detach().abs().sum()) == 0.0 for n, p in on.named_parameters() if n.startswith("_map_hires.fpn."))        # every projection weight AND bias is zero
    with torch.no_grad():
        lo, oo = _forward(off, cfg)
        ln, on_out = _forward(on, cfg)
    a, b = dict(_leaves(oo["perception"])), dict(_leaves(on_out["perception"]))
    assert a.keys() == b.keys() and ".bev_feats" in a and ".map_banded.logits[0]" in a
    diffs = {k: float((a[k] - b[k]).abs().max()) for k in a if a[k].is_floating_point() and k.startswith((".map_banded.logits", ".bev_feats", ".box_slots"))}
    assert diffs and max(diffs.values()) == 0.0, diffs                                                                  # tolerance: EXACTLY 0.0
    assert float(lo["loss"]) == float(ln["loss"])
    both, _ = _build(True, True)                                                                                         # + the aux head: it feeds NOTHING in the forward
    both.load_state_dict(on.state_dict(), strict=False)
    with torch.no_grad():
        _, ob = _forward(both, cfg)
    c = dict(_leaves(ob["perception"]))
    assert max(float((a[k] - c[k]).abs().max()) for k in diffs) == 0.0
    assert "map_pv_aux" in ob["perception"] and "map_pv_aux" not in on_out["perception"] and "map_pv_aux" not in oo["perception"]


def test_STEP0_at_a_NONZERO_projection_the_map_really_moves_and_the_planner_BEV_too_the_identity_is_not_vacuous():
    on, cfg = _build(True, False)
    with torch.no_grad():
        _, o0 = _forward(on, cfg)
        for n, p in on.named_parameters():
            if n.startswith("_map_hires.fpn."):
                p.add_(0.05)
        _, o1 = _forward(on, cfg)
    z = lambda o: [v for _, v in _leaves(o["perception"]["map_banded"])]                                                # noqa: E731
    assert any(not torch.equal(x, y) for x, y in zip(z(o0), z(o1)))
    assert not torch.equal(o0["perception"]["bev_feats"], o1["perception"]["bev_feats"])                         # the lift is SHARED: the planner BEV moves too once the FPN is trained


# =========================================================================== #
# (2) reachability                                                             #
# =========================================================================== #
def test_HOP1_the_trainers_parser_owns_the_flags_the_registry_covers_them_and_the_defaults_are_off():
    parser = T.build_parser()
    assert D.coverage(parser) == []
    assert (D.REGISTRY["r9_map_fpn"].kind, D.REGISTRY["r9_map_pv_aux"].kind, D.REGISTRY["w_map_pv_aux"].kind) == ("built", "built", "loss")
    a = parser.parse_args(["--arm", "hier", "--out", "z"])
    assert (a.r9_map_fpn, a.r9_map_pv_aux, a.w_map_pv_aux) == (False, False, 0.0)
    assert not F1.any_on(a)
    arm = parser.parse_args(_argv_m1n20() + ["--r9-map-fpn", "--r9-map-pv-aux", "--w-map-pv-aux", "0.1"])
    assert arm.r9_map_fpn and arm.r9_map_pv_aux and arm.w_map_pv_aux == 0.1 and arm.r9_map_banded
    F1.pin_args(arm)                                                                                                     # the arm's argv passes the flags' own refusals
    F1.pin_args(parser.parse_args(_argv_m1n20()))                                                                         # M1N20 itself: a no-op


def test_PIN_the_refusals_are_loud_and_each_wrong_variant_is_refused():
    F1.pin_args(_ns(False, False, 0.0))
    F1.pin_args(_ns(True, False, 0.0))                                                                                   # FPN alone is a legal arm
    F1.pin_args(_ns(True, True, 0.2))
    for kw, why in ((dict(fpn=False, pv=True, w=0.2), "without --r9-map-fpn"),
                    (dict(fpn=True, pv=True, w=0.0), "defaults to 0"),                                                  # declared and does nothing: refused
                    (dict(fpn=True, pv=False, w=0.2), "without --r9-map-pv-aux"),
                    (dict(fpn=True, pv=True, w=0.2, r9_map_banded=False), "--r9-map-banded is absent"),
                    (dict(fpn=True, pv=True, w=0.2, map_hires="off"), "--map-hires on is absent"),
                    (dict(fpn=True, pv=True, w=-1.0), ">= 0")):
        with pytest.raises(SystemExit, match=why):
            F1.pin_args(_ns(**kw))


def test_HOP2_the_builders_and_the_loss_seam_carry_the_flags_by_these_exact_expressions():
    tr = (ROOT / "scripts" / "refc_v3_train.py").read_text(encoding="utf-8")
    assert tr.count("fpn=bool(_f1.fpn_on(args))") == 1 and tr.count("pv_aux=bool(_f1.pv_on(args))") == 1
    assert tr.count("_f1.pin_args(args)") == 1 and tr.count("_f1.register_dvb_levers(_dvb.register)") == 1 and tr.count("_f1.attach(model, args)") == 1
    assert tr.count("return _f1.add_pv_aux(model, out, batch, device, extra, _bterm)") == 1                              # THE caller of the aux loss: both rigs reach it through _map_hires_loss
    assert tr.count("_map_hires_loss(model, out, batch, device, extra,") == 2                                           # the full model AND compute_losses_perc_rig
    assert (ROOT / "tanitad" / "eval" / "refcv7_loader.py").read_text(encoding="utf-8").count('fpn=bool(getattr(args, "r9_map_fpn", False))') == 1
    assert (ROOT / "scripts" / "g_box_overfit.py").read_text(encoding="utf-8").count('fpn=bool(getattr(a, "r9_map_fpn", False))') == 1
    core = (ROOT / "tanitad" / "refs" / "refc.py").read_text(encoding="utf-8")
    assert core.count('getattr(bev_hook, "wants_s32", False)') == 2                                                      # forward AND forward_perc_rig hand the stride-32 map in


def test_HOP3_the_loader_builds_the_identical_branch_and_a_checkpoint_loads_strict():
    from tanitad.eval import refcv7_loader as L
    ns = dict(w_map_hires=1.0, map_hires_x_max_m=100.0, map_hires_y_half_m=30.0, map_hires_grad_ckpt="on", map_hires_near_lift_m=20.0,
              map_hires_near_refine_blocks=1, map_hires_decision_rule="prior_corrected", r9_map_banded=True, r9_map_banded_near_m=20.0)
    cfg = L.map_hires_config(T, argparse.Namespace(**dict(ns, r9_map_fpn=True, r9_map_pv_aux=True)), "")
    assert cfg.fpn and cfg.pv_aux and cfg.as_dict()["fpn"] is True and cfg.as_dict()["pv_aux"] is True
    off = L.map_hires_config(T, argparse.Namespace(**ns), "")
    assert off.fpn is False and off.pv_aux is False and "fpn" not in off.as_dict() and "pv_aux" not in off.as_dict()
    a = H.MapHiresBranch(cfg, d_image=512, image_hw=(52, 128), d_s16=1024, d_s32=2048)
    b = H.MapHiresBranch(dc.replace(cfg), d_image=512, image_hw=(52, 128), d_s16=1024, d_s32=2048)
    r = b.load_state_dict(a.state_dict(), strict=True)
    assert list(r.missing_keys) == [] and list(r.unexpected_keys) == []


def test_HOP4_the_hook_hands_the_core_the_stride32_signal_only_when_built_and_the_branch_refuses_a_missing_map():
    on, cfg = _build(True, True)
    off, _ = _build(False, False)
    n = int(on.core.encoder.s8_shape[0])
    g, v = on._lift_bank_hires.for_episodes([int(R.stable_episode_id(R.CLIP))]) if hasattr(R, "stable_episode_id") else (None, None)
    bh_on, bh_off = on._bev_hook({}, g, v), off._bev_hook({}, g, v)
    assert bh_on.wants_s32 is True and bh_off.wants_s32 is False and n > 0
    br = on._map_hires
    s8 = torch.zeros(1, br.d_image, *on.core.encoder.s8_shape)
    gg, vv = g[:1], v[:1]
    with pytest.raises(H.MapHiresMissingInput, match="stride-16 / stride-32"):
        br(s8, gg, vv)                                                                                                   # FPN built, no s16 / s32 handed in: REFUSED, not skipped
    with pytest.raises(ValueError, match="widths"):
        H.MapHiresBranch(br.cfg, d_image=br.d_image, image_hw=on.core.encoder.s8_shape)                                  # built without the trunk widths


def test_HOP5_the_warm_start_NAMES_the_new_keys_and_names_nothing_when_off():
    on, _ = _build(True, True)
    off, _ = _build(False, False)
    new_on, _, _ = rig.refcv9_warm_exemptions(on)
    new_off, _, _ = rig.refcv9_warm_exemptions(off)
    assert set(F1.NEW_PREFIXES) <= set(new_on) and not set(F1.NEW_PREFIXES) & set(new_off)
    fo, _ = _build(True, False)
    assert F1.warm_start_prefixes(fo) == ("_map_hires.fpn.",)


def test_GDVB_reads_what_the_model_holds_both_ways():
    on, _ = _build(True, True, 0.5)
    off, _ = _build(False, False, 0.0)
    for fn in (F1.dvb_check_fpn, F1.dvb_check_pv, F1.dvb_check_w):
        assert fn(on, _ns(True, True, 0.5)) == [] and fn(off, _ns(False, False, 0.0)) == []
    assert F1.dvb_check_fpn(off, _ns(True, True, 0.5)) and F1.dvb_check_pv(off, _ns(True, True, 0.5)) and F1.dvb_check_w(off, _ns(True, True, 0.5))      # declared, not built
    assert F1.dvb_check_fpn(on, _ns(False, False, 0.0)) and F1.dvb_check_pv(on, _ns(True, False, 0.0)) and F1.dvb_check_w(on, _ns(True, True, 0.0))      # built, not declared / no live weight
    assert F1.dvb_check_w(on, _ns(True, True, 0.25))                                                                     # the weight the loss reads disagrees with argv


def test_OFF_builds_nothing_new_and_the_flags_leave_every_shared_tensor_and_the_rng_stream_alone():
    off, cfg = _build(False, False, seed=7)
    on, _ = _build(True, True, seed=7)
    assert off._map_hires.fpn is None and off._map_hires.pv_aux is None and "fpn" not in off._map_hires.param_breakdown()
    sd_off, sd_on = off.state_dict(), on.state_dict()
    assert set(sd_on) - set(sd_off) and all(k.startswith(F1.NEW_PREFIXES) for k in set(sd_on) - set(sd_off))
    assert set(sd_off) <= set(sd_on) and all(torch.equal(sd_off[k], sd_on[k]) for k in sd_off)                           # every tip tensor draws identically
    torch.manual_seed(123)
    r0 = torch.rand(3)
    _build(True, True, seed=7)
    torch.manual_seed(123)
    assert torch.equal(r0, torch.rand(3))
    base = dict(w_map_hires=1.0, near_lift_x_m=10.0, near_refine_blocks=1, banded=True)
    H.MapHiresConfig(**base, fpn=True, pv_aux=True)
    for bad, why in ((dict(fpn=False, pv_aux=True), "pv_aux .* needs fpn"), (dict(fpn=True, pv_aux=False, banded=False), "need banded")):
        with pytest.raises(ValueError, match=why):
            H.MapHiresConfig(**{**base, **bad})


# =========================================================================== #
# (3) a real gradient step                                                     #
# =========================================================================== #
def _grad_check(model, cfg):
    """NON-ZERO on every new parameter (both flags on, w > 0)."""
    g = _grads(model, cfg)
    names = _new_names(model)
    return names, [n for n in names if not _nz(g[n])]


def test_GRAD_every_new_parameter_gets_a_nonzero_gradient_and_the_controls_read_exactly_zero():
    on, cfg = _build(True, True, w=0.5)
    names, dead = _grad_check(on, cfg)
    assert len(names) == 6 + 4 and dead == [], dead                                                                      # 3 lateral (w, b) + 2 aux layers (w, b)
    # CONTROL 1: w = 0 -> the aux head sits OUT of the total: its gradient is EXACTLY 0.0 (absent), the FPN still trains off the map loss
    off_w, cfg0 = _build(True, True, w=0.0)
    g0 = _grads(off_w, cfg0)
    assert all(g0[n] is None or float(g0[n].abs().sum()) == 0.0 for n in names if n.startswith("_map_hires.pv_aux."))
    assert all(_nz(g0[n]) for n in names if n.startswith("_map_hires.fpn."))
    # CONTROL 2 (the probe works at all): the AUX TERM ALONE reaches the FPN and the aux head, and reads EXACTLY 0.0 on the banded head / the map encoders
    ga = _grads(on, cfg, which="map_pv_aux")
    assert all(_nz(ga[n]) for n in names), [n for n in names if not _nz(ga[n])]
    other = [n for n in ga if n.startswith(("_map_hires.banded.", "_map_hires.refine.", "_map_hires.encoder.", "_map_hires.near.", "_map_hires.lift."))]
    assert other and all(ga[n] is None or float(ga[n].abs().sum()) == 0.0 for n in other)                                # the aux head hangs off the fused map only
    # the trunk's s16 / s32 stages are reached through the FPN laterals (nonzero once a lateral is nonzero): check on a trained-away-from-zero projection
    with torch.no_grad():
        for n, p in on.named_parameters():
            if n.startswith("_map_hires.fpn.lat16") or n.startswith("_map_hires.fpn.lat32"):
                p.add_(0.05)
    gt = _grads(on, cfg)
    assert any(_nz(g) for n, g in gt.items() if n.startswith("core.encoder.") and "fuse" in n)                           # layer3 / layer4's fused maps now feed the map


# =========================================================================== #
# (4) the re-projection                                                        #
# =========================================================================== #
def _lift_geometry():
    h, wd = 64, 128
    frame = frame_for_width(wd, h)
    cam = RigCamera.nominal(frame, height_m=1.5, x_m=1.5)
    hcfg = H.MapHiresConfig(w_map_hires=1.0, x_max_m=float(EXTENT_V2.x_max_m), y_half_m=float(EXTENT_V2.y_half_m), d_lift=D0, d_model=D0, d_up=16,
                            dilations=(1, 2), near_lift_x_m=10.0, near_refine_blocks=1, banded=True)
    bank = H.HiresLiftGeometryBank({"c": cam}, frame=frame, cfg=hcfg)
    sid = next(iter(bank._extr))
    grid, valid = bank.geometry(sid)
    raw = BL.build_lift_geometry(cam, frame=frame, stride=8, heights_m=hcfg.heights_m, grid=hcfg.lift_grid)               # the lift's own projection, read raw (col / row in cache pixels)
    return hcfg, grid, valid, raw, (frame.height // 8, frame.width // 8)


def _one_cell_codes(i, j, code=7, extent=EXTENT_V2):
    codes = torch.full((1, 600, 320), NOT_SEEN_CODE, dtype=torch.uint8)
    codes[0, int((i + 0.5) * 2.5), int((j + 0.5) * 2.5)] = code                                                           # the 10 cm cell the 0.25 m cell's CENTRE falls in
    return codes


def test_REPROJECT_one_labelled_cell_lands_at_the_pixel_the_lifts_own_projection_gives():
    hcfg, grid, valid, raw, fhw = _lift_geometry()
    gz = FP.ground_height_index(hcfg.heights_m)
    assert gz == 0 and raw.heights_m[gz] == 0.0
    i, j = 40, 64                                                                  # x = 10.1 m ahead, y = 0 (the boresight column)
    assert bool(raw.valid[gz, i, j]) and bool(valid[gz, i, j])
    tgt = FP.reproject_codes_to_pixels(_one_cell_codes(i, j), grid[gz][None], valid[gz][None], fhw)
    hit = (tgt[0] != NOT_SEEN_CODE).nonzero(as_tuple=False)
    assert hit.shape[0] == 1 and int(tgt[0][tuple(hit[0])]) == 7
    # the expected pixel from the RAW cylindrical projection (cache col / row -> stride-8 feature index, offset 0), not from `grid`
    ex_c = int(torch.floor(raw.col[gz, i, j] / 8.0 + 0.5))
    ex_r = int(torch.floor(raw.row[gz, i, j] / 8.0 + 0.5))
    assert (int(hit[0][0]), int(hit[0][1])) == (ex_r, ex_c), ((int(hit[0][0]), int(hit[0][1])), (ex_r, ex_c))
    # a second cell, off the boresight, lands elsewhere (the probe is not a constant)
    j2 = 90
    tgt2 = FP.reproject_codes_to_pixels(_one_cell_codes(i, j2, code=3), grid[gz][None], valid[gz][None], fhw)
    hit2 = (tgt2[0] != NOT_SEEN_CODE).nonzero(as_tuple=False)
    assert hit2.shape[0] == 1 and tuple(hit2[0].tolist()) != tuple(hit[0].tolist()) and int(tgt2[0][tuple(hit2[0])]) == 3
    assert (int(hit2[0][0]), int(hit2[0][1])) == (int(torch.floor(raw.row[gz, i, j2] / 8.0 + 0.5)), int(torch.floor(raw.col[gz, i, j2] / 8.0 + 0.5)))


def test_REPROJECT_a_cell_behind_the_camera_lands_nowhere_and_so_does_an_unlabelled_one():
    hcfg, grid, valid, raw, fhw = _lift_geometry()
    gz = 0
    i, j = 2, 64                                                                   # x = 0.6 m: the camera sits at x = 1.5 m, so this cell is BEHIND it
    assert not bool(raw.in_front[gz, i, j]) and not bool(valid[gz, i, j])
    tgt = FP.reproject_codes_to_pixels(_one_cell_codes(i, j), grid[gz][None], valid[gz][None], fhw)
    assert bool((tgt == NOT_SEEN_CODE).all())                                      # nowhere
    empty = torch.full((1, 600, 320), NOT_SEEN_CODE, dtype=torch.uint8)
    assert bool((FP.reproject_codes_to_pixels(empty, grid[gz][None], valid[gz][None], fhw) == NOT_SEEN_CODE).all())
    # the loss on an all-ignored target is an exact 0 ON THE GRAPH
    z = torch.zeros(1, 8, *fhw, requires_grad=True)
    r = FP.pv_aux_loss(z, torch.full((1, *fhw), NOT_SEEN_CODE, dtype=torch.long))
    assert r["n_px"] == 0 and float(r["loss"]) == 0.0 and r["loss"].requires_grad


def test_REPROJECT_majority_vote_and_the_loss_value():
    hcfg, grid, valid, raw, fhw = _lift_geometry()
    codes = torch.randint(0, 8, (1, 600, 320), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    tgt = FP.reproject_codes_to_pixels(codes, grid[0][None], valid[0][None], fhw)
    assert tgt.shape == (1, *fhw) and int((tgt != NOT_SEEN_CODE).sum()) > 0 and int(tgt[tgt != NOT_SEEN_CODE].max()) < 8
    lg = torch.zeros(1, 8, *fhw)
    assert abs(float(FP.pv_aux_loss(lg, tgt)["loss"]) - float(torch.log(torch.tensor(8.0)))) < 1e-6                         # uniform logits: ln 8 on the labelled pixels


# =========================================================================== #
# (5) parameter counts                                                         #
# =========================================================================== #
def test_PARAMS_the_new_modules_count_exactly():
    tiny, _ = _build(True, True)
    pb = tiny._map_hires.param_breakdown()
    d8, d16, d32 = (int(tiny.core.encoder.s8_dim), int(tiny.core.encoder.s16_dim), int(tiny.core.encoder.s32_dim))
    assert pb["fpn"] == (d8 * d8 + d8) + (d16 * d8 + d8) + (d32 * d8 + d8) and pb["pv_aux"] == (d8 * 64 + 64) + (64 * 8 + 8)
    hc = H.MapHiresConfig(w_map_hires=1.0, x_max_m=float(EXTENT_V2.x_max_m), y_half_m=float(EXTENT_V2.y_half_m), near_lift_x_m=20.0, near_refine_blocks=1,
                          banded=True, banded_near_m=20.0, fpn=True, pv_aux=True)
    real = H.MapHiresBranch(hc, d_image=512, image_hw=(52, 128), d_s16=1024, d_s32=2048)                                     # the resnet101 widths of the arm's trunk
    base = H.MapHiresBranch(dc.replace(hc, fpn=False, pv_aux=False), d_image=512, image_hw=(52, 128))
    rb = real.param_breakdown()
    assert rb["fpn"] == 1_836_544 and rb["pv_aux"] == 33_352 and F1.stamp(real)["fpn"]["params"] == 1_836_544
    assert rb["total"] == base.param_breakdown()["total"] + 1_836_544 + 33_352
    assert "fpn" not in base.param_breakdown()


# =========================================================================== #
# (6) mutation                                                                 #
# =========================================================================== #
def test_MUT_deleting_the_line_that_adds_the_aux_loss_turns_the_gradient_test_RED(monkeypatch):
    on, cfg = _build(True, True, w=0.5)
    _, dead = _grad_check(on, cfg)
    assert dead == []                                                                                                      # GREEN as built
    real = F1.add_pv_aux

    def no_add(model, out, batch, device, extra, term):                                  # == add_pv_aux with `return term + w * row["loss"]` replaced by `return term`
        real(model, out, batch, device, extra, term)
        return term
    monkeypatch.setattr(F1, "add_pv_aux", no_add)
    on2, cfg2 = _build(True, True, w=0.5)
    _, dead2 = _grad_check(on2, cfg2)
    assert dead2 and all(n.startswith("_map_hires.pv_aux.") for n in dead2) and len(dead2) == 4                           # RED: the whole aux head reads no gradient
