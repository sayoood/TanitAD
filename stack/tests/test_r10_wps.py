"""refcv10 P1 / R10-WPS: waypoint scene supervision on the `bev_wp` samples -- labels, reachability, controls, deliberate regressions.

Built on a tiny REAL RefCV3Model (resnet18 at 64x64, pretrained=False; 2 decoder layers, 8 waypoint slots) with the 10 cm branch, the pooled planner BEV AND the DiffusionDrive
coupling (`bev_wp` samplers), driven through the trainer's OWN `compute_losses_v3`. Every claim carries its control: an exact-zero control, a mutation that must go RED
(`scripts/r10_wps_mutations.py` runs them on an exported tree), and the default that must change NOTHING.

REACHABILITY HOP TABLE (argparse -> model attribute -> forward -> tap -> loss -> backward), each pinned below by running it AND by source needles:
  1 argparse     scripts/refc_v3_train.py        `_r10w.add_arguments(g8)`: --r10-wps / --w-r10-wps / --r10-wps-labels / --r10-wps-labels-md5 (off / 0.0 / None / None)
  2 pin          scripts/refc_v3_train.py        `_r10w.pin_args(args)` (both directions)
  3 attribute    tanitad/refs/refcv10_wps.py     `attach` -> `model._perception.r10_wps` (one head per sampler layer) + the tap on every sampler + `model._w_r10_wps`
  4 dataset      scripts/refc_v3_train.py        `_r10w.attach_dataset` -> `ds._r10_wps` -> `V3Dataset.__getitem__` -> `item_fields` (4 keys)
  5 forward      tanitad/models/refc_bev_coupling.py  the sampler hands (layer, `sampled`, `pos`) to the tap in training mode
  6 loss         scripts/refc_v3_train.py        `compute_losses_v3`: `_r10w.loss_term(...)` -> `loss = loss + term`
  7 backward     the heads, each sampler's `value_proj`, the BEV branch, the 0.25 m encoder and the trunk receive a NON-ZERO gradient from the term alone
"""
from __future__ import annotations

import argparse
import copy
import dataclasses as dc
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refc_v3_train as T  # noqa: E402
from tanitad.data.bev_raster import GRID_DEFAULT  # noqa: E402
from tanitad.data.rig_projection import RigCamera  # noqa: E402
from tanitad.data.semantic_map_gt_fine import EXTENT_V2  # noqa: E402
from tanitad.models import map_head_hires as H  # noqa: E402
from tanitad.models import refc_bev_coupling as bevc  # noqa: E402
from tanitad.models import refcv6_perception_branch as PB  # noqa: E402
from tanitad.models.trunk_shapes import frame_for_width  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv10_wps as W  # noqa: E402
from tanitad.refs import refcv10_wps_labels as L  # noqa: E402
from tanitad.refs import refcv10_wps_resume as RES  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import weight_ema as WE  # noqa: E402

from test_r10_bevsem import CLIP  # noqa: E402  the rig's clip id (the lift bank and the synthetic episodes share it)
NL = W.N_LAB


# =========================================================================== #
# the rig                                                                     #
# =========================================================================== #
def _build(seed: int = 0, coupling: bool = True):
    torch.manual_seed(seed)
    cfg = v3.refc_v3_smoke_config(hier=True)
    cfg.core.encoder = dc.replace(cfg.core.encoder, trunk="timm", trunk_name="resnet18.a1_in1k", trunk_pretrained=False, in_channels=9,
                                  image_size=64, image_width=None, trunk_frozen_bn=True)
    if coupling:
        cfg.core.decoder.bev_coupling = bevc.BEVCouplingConfig(enable=True)
        cfg.core.decoder.bev_coupling_d_bev = int(PB.PerceptionBranchConfig(w_map=0.0, w_box3d=0.0, bev_source="map_hires_pool").bev_cfg.d_out)
    model = v3.RefCV3Model(cfg)
    model.core.encoder.enable_s8_tap()
    hcfg = H.MapHiresConfig(w_map_hires=1.0, x_max_m=float(EXTENT_V2.x_max_m), y_half_m=float(EXTENT_V2.y_half_m), d_lift=16, d_model=16, d_up=16,
                            dilations=(1, 2), grad_ckpt=True, near_lift_x_m=20.0, near_refine_blocks=1)
    model._map_hires = H.build_map_hires_branch(model, hcfg)
    model._w_map_hires = 1.0
    h, wd = model.cfg.core.encoder.image_hw()
    frame = frame_for_width(int(wd), int(h))
    model._lift_bank_hires = H.HiresLiftGeometryBank({CLIP: RigCamera.nominal(frame, height_m=1.5, x_m=1.5)}, frame=frame, cfg=hcfg)
    model._map_hires_class_weight = torch.ones(8)
    model._map_lift_valid_mask = True
    model._w_map, model._w_box3d = 0.0, 0.0
    model._perception = PB.build_perception_branch(model, PB.PerceptionBranchConfig(w_map=0.0, w_box3d=0.0, bev_source="map_hires_pool"))
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.startswith(("_map_hires.near.", "_map_hires.near_refine.")):
                p.add_(0.02 * torch.randn(p.shape, generator=g))
    return model, cfg


def _scene(batch_size=2):
    """A deterministic scene: the left half (y > 0) drivable, a vehicle 8 m ahead on the centre line at every slot, a second box that moves 3 m per slot."""
    drv = torch.zeros(batch_size, *L.FRAME.shape, dtype=torch.uint8)
    drv[:, :, L.FRAME.shape[1] // 2:] = 1
    K = 3
    boxes = torch.zeros(batch_size, NL, K, 5)
    valid = torch.zeros(batch_size, NL, K, dtype=torch.bool)
    for s in range(NL):
        boxes[:, s, 0] = torch.tensor([8.0, 0.0, 0.0, 4.5, 2.0])
        boxes[:, s, 1] = torch.tensor([14.0 + 3.0 * s, 4.0, 0.3, 4.0, 2.0])
        valid[:, s, :2] = True
    return drv, boxes, valid


def _batch(cfg, labelled=(True, True), seed=3):
    from test_r10_bevsem import _batch as bev_batch
    bt = bev_batch(cfg, labelled=labelled, seed=seed)
    for k in ("r10_bev_sem", "r10_bev_label"):
        bt.pop(k, None)
    drv, boxes, valid = _scene(2)
    bt.update({"r10_wps_drv": drv, "r10_wps_boxes": boxes, "r10_wps_bvalid": valid, "r10_wps_label": torch.tensor(list(labelled))})
    return bt


def _args(on=True, w=1.0, **kw):
    a = dict(r10_wps=on, w_r10_wps=w if on else 0.0, r10_wps_labels="/x/l.zip" if on else None, r10_wps_labels_md5="0" * 32 if on else None,
             bev_coupling=True, v2_cache="/x/c", seed=0, r10_bev_sem=False, online_pdm_scorer=False)
    a.update(kw)
    return argparse.Namespace(**a)


def _opt_args():
    return argparse.Namespace(lr=1e-3, weight_decay=1e-4, opt="dd", encoder_lr_mult=0.5, r8_train_only_map=False)


def _losses(model, batch, seed=5):
    torch.manual_seed(seed)
    model.train()
    return T.compute_losses_v3(model, batch, "cpu", mode="diffusion")


def _grads(term, model, names):
    for p in model.parameters():
        p.grad = None
    term.backward(retain_graph=True)
    ps = dict(model.named_parameters())
    out = {n: (None if ps[n].grad is None else ps[n].grad.clone()) for n in names}
    for p in model.parameters():
        p.grad = None
    return out


def _gabs(g):
    return 0.0 if g is None else float(g.abs().sum())


# =========================================================================== #
# constants derived from source, geometry, labels                             #
# =========================================================================== #
def test_constants_are_derived_from_the_models_own_tables_and_pinned():
    assert W.WP_TIMES_S == tuple(h * 0.1 for h in v3.V3_HORIZONS) == (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert W.N_SLOTS == 8 and W.LABEL_SLOTS == (0, 1, 2, 3, 4, 5) and W.N_LAB == 6
    assert W.SLOT_FRAMES == (1, 2, 3, 4, 6, 8)                         # t / 0.5 s: the OpenScene frame each labelled slot reads
    fr = L.FRAME
    assert (fr.x_fwd_m, fr.y_half_m, fr.cell_m) == (60.0, 16.0, 0.25) and fr.shape == (240, 128)
    g = GRID_DEFAULT                                                   # the sampler's own grid: the label frame is the same extent at half the cell
    assert (g.x_fwd_m, g.y_half_m) == (fr.x_fwd_m, fr.y_half_m) and g.cell_m == 2 * fr.cell_m
    assert tuple(g.shape) == (fr.shape[0] // 2, fr.shape[1] // 2)
    assert L.EGO_HALF_WIDTH_M == pytest.approx(2.297 / 2, abs=1e-3) and L.D_CLIP_M == 10.0 and L.AGENT_CLASSES[0] == "vehicle"


def test_boxes_to_t0_known_value():
    # ego f is 10 m ahead of ego 0 and turned +90 deg (left); a box 2 m ahead / 1 m left of ego f with yaw 0 -> in the 0 frame: x = 10 - 1, y = 0 + 2, yaw = +90 deg
    b = np.array([[2.0, 1.0, 0.0, 4.0, 1.8, 1.5, 0.0]])
    out = L.boxes_to_t0(b, (10.0, 0.0, math.pi / 2), (0.0, 0.0, 0.0))
    assert out.shape == (1, 5) and out.dtype == np.float32
    assert out[0] == pytest.approx([9.0, 2.0, math.pi / 2, 4.0, 1.8], abs=1e-5)
    # the frame 0 itself is rotated: a global pose heading +90 deg, an f-frame identical to it -> the box keeps its ego-frame coordinates
    same = L.boxes_to_t0(b, (5.0, 5.0, math.pi / 2), (5.0, 5.0, math.pi / 2))
    assert same[0] == pytest.approx([2.0, 1.0, 0.0, 4.0, 1.8], abs=1e-5)
    assert L.boxes_to_t0(np.zeros((0, 7)), (0, 0, 0), (0, 0, 0)).shape == (0, 5)


def test_relevant_drops_only_boxes_that_cannot_matter():
    far = np.array([[200.0, 0.0, 0.0, 4.0, 2.0], [30.0, 5.0, 0.0, 4.0, 2.0], [-9.0, 0.0, 0.0, 4.0, 2.0], [-40.0, 0.0, 0.0, 4.0, 2.0]], np.float32)
    assert L.relevant(far).tolist() == [False, True, True, False]


def test_drivable_mask_known_value_and_pack_roundtrip():
    poly = np.array([[0.0, -4.0], [20.0, -4.0], [20.0, 4.0], [0.0, 4.0], [0.0, -4.0]])       # x 0..20, y -4..4, ego frame (pose at the origin, heading 0)
    a = L.drivable_mask([(poly, [])], (0.0, 0.0, 0.0))
    assert a.shape == L.FRAME.shape and a.dtype == bool
    assert a[10, 64] and a[70, 64 + 15] and not a[100, 64] and not a[10, 64 + 30] and not a[10, 64 - 30]
    assert int(a.sum()) == 80 * 32                                                           # EXACT (cell centres, no fillPoly edge fattening; tests/test_r10_wps_drv.py)
    assert np.array_equal(L.unpack_drv(L.pack_drv(a)), a.astype(np.uint8))
    assert L.pack_drv(a).shape == (240 * 128 // 8,)


def _random_scene(rng, K=5):
    drv = (rng.random(L.FRAME.shape) > 0.5).astype(np.uint8)
    boxes = rng.uniform([0, -16, -3, 3, 1.5], [60, 16, 3, 6, 2.5], size=(NL, K, 5)).astype(np.float32)
    valid = rng.random((NL, K)) > 0.2
    return drv, boxes, valid


def test_torch_labels_equal_the_oracle_on_random_scenes():
    rng = np.random.default_rng(0)
    n_in = n_out = n_occ = n_drv = 0
    for _ in range(4):
        drv, boxes, valid = _random_scene(rng)
        pos = rng.uniform([-5, -20], [70, 20], size=(1, 7, W.N_SLOTS, 2)).astype(np.float32)          # some outside the grid on purpose
        t = W.waypoint_labels(torch.from_numpy(drv)[None], torch.from_numpy(boxes)[None], torch.from_numpy(valid)[None], torch.from_numpy(pos))
        for n in range(7):
            ref = L.reference_point_labels(drv, [boxes[s][valid[s]] for s in range(NL)], pos[0, n, :NL])
            assert t["inside"][0, n].numpy().tolist() == ref["valid"].tolist()
            m = ref["valid"]
            assert t["drivable"][0, n].numpy()[m].tolist() == ref["drivable"][m].astype(float).tolist()
            assert t["distance"][0, n].numpy()[m] == pytest.approx(ref["distance"][m], abs=1e-3)
            assert t["occupied"][0, n].numpy().tolist() == ref["occupied"].astype(float).tolist()
            n_in += int(m.sum()); n_out += int((~m).sum()); n_occ += int(ref["occupied"].sum()); n_drv += int(ref["drivable"][m].sum())
    assert n_in > 20 and n_out > 5 and n_occ > 0 and 0 < n_drv < n_in, "the random scenes must exercise every branch of the definitions"


def test_a_point_inside_a_box_is_distance_zero_and_occupied_and_a_far_one_is_clipped():
    drv, boxes, valid = _scene(1)
    pos = torch.zeros(1, 3, W.N_SLOTS, 2)
    pos[0, 0, :, :] = torch.tensor([8.0, 0.0])                    # in the vehicle at every slot
    pos[0, 1, :, :] = torch.tensor([8.0, 3.2])                    # 2.2 m beside it (box half-width 1 m -> d = 2.2)
    pos[0, 2, :, :] = torch.tensor([58.0, -15.0])                 # nothing within 10 m
    t = W.waypoint_labels(drv, boxes, valid, pos)
    assert (t["distance"][0, 0] == 0).all() and (t["occupied"][0, 0] == 1).all()
    assert t["distance"][0, 1, 0].item() == pytest.approx(2.2, abs=1e-4) and (t["occupied"][0, 1] == 0).all()
    assert (t["distance"][0, 2] == L.D_CLIP_M).all() and (t["drivable"][0, 2] == 0).all() and (t["drivable"][0, 1] == 1).all()


def test_time_alignment_each_slot_reads_its_OWN_frame(tmp_path):
    """A vehicle exists ONLY at future frame k = 4 (t = 2 s): the labelled slot at 2 s (index 3) is occupied there, every other slot is free at the same point."""
    drv = np.ones(L.FRAME.shape, np.uint8)
    frames = [np.zeros((0, 5), np.float32) for _ in range(L.N_FRAMES)]
    frames[3] = np.array([[10.0, 0.0, 0.0, 4.0, 2.0]], np.float32)                     # frame index 3 == k = 4
    other = [np.array([[40.0, 8.0, 0.0, 4.0, 2.0]], np.float32) for _ in range(L.N_FRAMES)]
    st = L.write_store(tmp_path / "a.zip", ["t0", "t1"], ["c0", "c1"], [drv, drv], [frames, other], {"now_row": 9})
    src = W.LabelSource(L.WpsStore(st["path"], st["md5"]), {1: "c0"})
    it = W.item_fields(src, 1, 9)
    pos = torch.zeros(1, 1, W.N_SLOTS, 2)
    pos[..., 0], pos[..., 1] = 10.0, 0.0
    t = W.waypoint_labels(it["r10_wps_drv"][None], it["r10_wps_boxes"][None], it["r10_wps_bvalid"][None], pos)
    assert t["occupied"][0, 0].tolist() == [0, 0, 0, 1, 0, 0], "slot s must read frame k = t_s / 0.5 s"
    assert W.SLOT_FRAMES[3] == 4


def test_store_roundtrip_md5_is_reproducible_and_every_refusal(tmp_path):
    rng = np.random.default_rng(1)
    drv = [(rng.random(L.FRAME.shape) > 0.5) for _ in range(3)]
    boxes = [[rng.random((rng.integers(0, 4), 5)).astype(np.float32) for _ in range(L.N_FRAMES)] for _ in range(3)]
    boxes[0][0] = np.ones((2, 5), np.float32)
    a = L.write_store(tmp_path / "a.zip", ["z", "y", "x"], ["cz", "cy", "cx"], drv, boxes, {"now_row": 9})
    b = L.write_store(tmp_path / "b.zip", ["z", "y", "x"], ["cz", "cy", "cx"], drv, boxes, {"now_row": 9})
    assert a["md5"] == b["md5"], "the same inputs must give the same bytes"
    c = L.write_store(tmp_path / "c.zip", ["x", "y", "z"], ["cx", "cy", "cz"], drv[::-1], boxes[::-1], {"now_row": 9})
    assert c["md5"] == a["md5"], "row order of the inputs must not matter (sorted by token)"
    st = L.WpsStore(a["path"], a["md5"])
    assert len(st) == 3 and st.k_max == a["k_max"] and st.now_row == 9
    assert np.array_equal(st.drivable("cz"), drv[0].astype(np.uint8)) and np.array_equal(st.boxes("cz", 1), boxes[0][0])
    with pytest.raises(SystemExit, match="md5 mismatch"):
        L.WpsStore(a["path"], "0" * 32)
    with pytest.raises(SystemExit, match="not set"):
        L.WpsStore(a["path"], None)
    none_drv = [np.zeros(L.FRAME.shape, bool)] * 3
    z = L.write_store(tmp_path / "z.zip", ["a", "b", "c"], ["a", "b", "c"], none_drv, boxes, {})
    with pytest.raises(SystemExit, match="no drivable cell"):
        L.WpsStore(z["path"], z["md5"])
    nb = [[np.zeros((0, 5), np.float32)] * L.N_FRAMES] * 3
    q = L.write_store(tmp_path / "q.zip", ["a", "b", "c"], ["a", "b", "c"], drv, nb, {})
    with pytest.raises(SystemExit, match="no agent box"):
        L.WpsStore(q["path"], q["md5"])
    with pytest.raises(SystemExit, match="appears twice"):
        L.write_store(tmp_path / "d.zip", ["a", "a"], ["a", "b"], drv[:2], boxes[:2], {})
    with pytest.raises(SystemExit, match="frames of boxes"):
        L.write_store(tmp_path / "e.zip", ["a"], ["a"], drv[:1], [boxes[0][:3]], {})


# =========================================================================== #
# argv contract + build                                                       #
# =========================================================================== #
def test_the_default_parses_off_and_the_four_flags_exist_with_off_defaults():
    ap = argparse.ArgumentParser()
    W.add_arguments(ap)
    a = ap.parse_args([])
    assert (a.r10_wps, a.w_r10_wps, a.r10_wps_labels, a.r10_wps_labels_md5) == (False, 0.0, None, None)
    W.pin_args(a)


@pytest.mark.parametrize("kw,needle", [
    (dict(w_r10_wps=0.0), "never trained"),
    (dict(r10_wps_labels=None), "no labels"),
    (dict(r10_wps_labels_md5=None), "exact label file"),
    (dict(bev_coupling=False), "no `bev_wp` sampler"),
    (dict(v2_cache=None), "v2-cache"),
    (dict(r10_bev_sem=True), "separate arms"),
    (dict(online_pdm_scorer=True), "separate arms"),
])
def test_RED_every_dead_combination_refuses(kw, needle):
    with pytest.raises(SystemExit, match=needle):
        W.pin_args(_args(**kw))
    for orphan in (dict(w_r10_wps=1.0), dict(r10_wps_labels="/x"), dict(r10_wps_labels_md5="0" * 32)):
        with pytest.raises(SystemExit, match="dead flag"):
            W.pin_args(_args(on=False, **orphan))


def test_the_full_lever_passes_the_pin():
    W.pin_args(_args())


def test_off_attach_builds_nothing_and_sets_no_tap():
    m, _ = _build()
    keys = set(m.state_dict())
    W.attach(m, _args(on=False))
    assert set(m.state_dict()) == keys and W._heads(m) is None and not hasattr(m, W.TAP_ATTR)
    assert all(getattr(s, "_wps_tap", None) is None for _, s in W.samplers(m))


def test_on_attach_adds_one_head_per_sampler_and_moves_no_other_init():
    m0, _ = _build()
    m1, _ = _build()
    W.attach(m1, _args())
    new = sorted(set(m1.state_dict()) - set(m0.state_dict()))
    assert new and all(k.startswith(W.KEY_PREFIX) for k in new) and set(m0.state_dict()) <= set(m1.state_dict())
    assert len(W._heads(m1)) == len(W.samplers(m1)) == 2
    n = (32 * 64 + 64) + W.N_SLOTS * 64 + (64 * 3 + 3)                                     # d_model 32 in the smoke config
    assert sum(p.numel() for p in W._heads(m1).parameters()) == 2 * n
    for k, v in m0.state_dict().items():
        assert torch.equal(v, m1.state_dict()[k]), f"{k} moved: the head's init draw leaked into another module's"
    assert all(s._wps_tap is getattr(m1, W.TAP_ATTR) for _, s in W.samplers(m1))


def test_attach_refuses_a_build_without_the_sampler():
    m, _ = _build(coupling=False)
    with pytest.raises(SystemExit, match="no `bev_wp` sampler"):
        W.attach(m, _args())


# =========================================================================== #
# reachability: the term alone reaches the heads, the value_proj, the BEV and the trunk #
# =========================================================================== #
def _names(m):
    enc = next(n for n, p in m.named_parameters() if n.startswith("_map_hires.encoder") and p.dim() == 4)
    trunk = next(n for n, p in m.named_parameters() if n.startswith("core.encoder") and p.dim() == 4 and p.requires_grad)
    return [W.KEY_PREFIX + "0.inp.weight", W.KEY_PREFIX + "1.out.weight", W.KEY_PREFIX + "0.step", "core.decoder.layers.0.bev_wp.value_proj.weight",
            "core.decoder.layers.1.bev_wp.value_proj.weight", "_perception.bev_pool.proj.0.weight", enc, trunk]


def _assert_live(losses, m):
    """THE reachability check (also the mutation target)."""
    assert "r10_wps" in losses, "the loss term was never emitted (the call is unreachable)"
    assert torch.isfinite(losses["r10_wps"]) and float(losses["r10_wps_n_labelled"]) == 2.0 and float(losses["r10_wps_n_wp"]) > 0
    names = _names(m)
    g = _grads(losses["r10_wps"], m, names)
    for n in names:
        assert _gabs(g[n]) > 0.0, f"gradient on {n} is zero: the term does not reach it"
    return g


def test_GREEN_the_term_is_live_and_its_gradient_reaches_the_heads_the_value_proj_the_bev_branch_the_encoder_and_the_trunk():
    m, cfg = _build()
    W.attach(m, _args())
    L_ = _losses(m, _batch(cfg))
    _assert_live(L_, m)
    for k in ("r10_wps_drv", "r10_wps_occ", "r10_wps_dist", "r10_wps_n_drv_pos", "r10_wps_n_occ_pos", "r10_wps_drv_auroc", "r10_wps_occ_auroc", "r10_wps_inside_frac"):
        assert k in L_ and math.isfinite(float(L_[k])), k
    assert 0.0 < float(L_["r10_wps_inside_frac"]) <= 1.0


def test_the_total_loss_contains_exactly_w_times_the_term_and_w0_leaves_the_off_loss_bit_identical():
    m, cfg = _build()
    W.attach(m, _args(w=2.5))
    bt = _batch(cfg)
    sd = copy.deepcopy(m.state_dict())
    on = _losses(m, bt)
    m.load_state_dict(sd)
    m._w_r10_wps = 0.0
    zero = _losses(m, bt)
    assert float(on["loss"] - zero["loss"]) == pytest.approx(2.5 * float(on["r10_wps"]), rel=1e-5, abs=1e-6)
    m_off, _ = _build()
    off = _losses(m_off, bt)
    assert float(zero["loss"]) == float(off["loss"]), "with the weight at 0 the training loss must be bit-identical to the build without the lever"


def test_ZERO_CONTROL_weight_zero_gives_exactly_zero_gradient_on_the_heads_and_a_nonzero_one_at_weight_one():
    m, cfg = _build()
    W.attach(m, _args())
    bt = _batch(cfg)
    names = [W.KEY_PREFIX + "0.inp.weight", W.KEY_PREFIX + "1.out.bias"]
    m._w_r10_wps = 0.0
    g0 = _grads(_losses(m, bt)["loss"], m, names)
    assert all(g0[n] is not None and _gabs(g0[n]) == 0.0 for n in names), "weight 0 must give an EXACT zero gradient on the heads (a defined one)"
    m._w_r10_wps = 1.0
    g1 = _grads(_losses(m, bt)["loss"], m, names)
    assert all(_gabs(g1[n]) > 0.0 for n in names)


def test_ZERO_CONTROL_an_unlabelled_batch_is_a_counted_exact_zero_on_the_heads_and_the_bev():
    m, cfg = _build()
    W.attach(m, _args())
    L_ = _losses(m, _batch(cfg, labelled=(False, False)))
    assert float(L_["r10_wps"]) == 0.0 and float(L_["r10_wps_n_labelled"]) == 0.0 and float(L_["r10_wps_n_wp"]) == 0.0
    g = _grads(L_["r10_wps"], m, _names(m))
    assert all(v is not None and _gabs(v) == 0.0 for v in g.values())


def test_RED_a_deleted_emission_goes_RED(monkeypatch):
    m, cfg = _build()
    W.attach(m, _args())
    monkeypatch.setattr(W, "loss_term", lambda *a, **k: None)
    with pytest.raises(AssertionError, match="never emitted"):
        _assert_live(_losses(m, _batch(cfg)), m)


def test_RED_a_detached_sample_loses_the_bev_gradient(monkeypatch):
    m, cfg = _build()
    W.attach(m, _args())
    real = W.Tap.add
    monkeypatch.setattr(W.Tap, "add", lambda self, layer, sampled, pos: real(self, layer, sampled.detach(), pos))
    with pytest.raises(AssertionError, match="gradient on"):
        _assert_live(_losses(m, _batch(cfg)), m)


def test_RED_a_deleted_source_call_goes_RED_by_needle():
    src = inspect.getsource(T.compute_losses_v3)
    needle = "_r10w.loss_term(model, out, batch, device, extra)"
    assert needle in src and "loss = loss + _r10w_term" in src and "_r10w.begin(model)" in src
    assert needle not in "\n".join(ln for ln in src.splitlines() if needle not in ln)
    assert "self._wps_tap.add(self._wps_layer, sampled, pos)" in inspect.getsource(bevc.BEVWaypointSampler.forward)


def test_a_sampler_that_never_taps_refuses(monkeypatch):
    m, cfg = _build()
    W.attach(m, _args())
    monkeypatch.setattr(W.Tap, "add", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="tapped no `bev_wp` sample"):
        _losses(m, _batch(cfg))


def test_EVAL_mode_taps_nothing_and_the_term_is_absent_and_the_eval_forward_is_the_off_forward():
    m0, cfg = _build()
    m1, _ = _build()
    W.attach(m1, _args())
    bt = _batch(cfg)
    outs = []
    for m in (m0, m1):
        m.eval()
        torch.manual_seed(5)
        with torch.no_grad():
            outs.append(T.compute_losses_v3(m, bt, "cpu", mode="diffusion"))
    assert "r10_wps" not in outs[1] and not getattr(m1, W.TAP_ATTR).items
    assert float(outs[0]["loss"]) == float(outs[1]["loss"])


def test_a_built_head_with_a_batch_missing_the_labels_or_a_wrong_grid_refuses():
    m, cfg = _build()
    W.attach(m, _args())
    bt = _batch(cfg)
    with pytest.raises(SystemExit, match="dataset hook"):
        _losses(m, {k: v for k, v in bt.items() if k != "r10_wps_boxes"})
    with pytest.raises(SystemExit, match="not the frame"):
        _losses(m, dict(bt, r10_wps_drv=torch.zeros(2, 10, 10, dtype=torch.uint8)))


def test_the_valid_waypoint_count_equals_the_oracle_count():
    """The loss' valid set is exactly {inside the grid, <= 4 s, labelled}: recount it from the tapped positions with the pure-python oracle."""
    m, cfg = _build()
    W.attach(m, _args())
    bt = _batch(cfg)
    seen = {}
    real = W.Tap.add

    def spy(self, layer, sampled, pos):
        seen.setdefault(layer, []).append(pos.detach().clone())
        real(self, layer, sampled, pos)
    W.Tap.add = spy
    try:
        L_ = _losses(m, bt)
    finally:
        W.Tap.add = real
    n = 0
    assert len(seen[1]) >= 1
    for pp in seen[1]:                                   # every tapped pass of the last layer (the classifier pass and the sampler pass are separate taps)
        pos = pp.numpy()
        for b in range(pos.shape[0]):
            for c in range(pos.shape[1]):
                n += int(L.reference_point_labels(bt["r10_wps_drv"][b].numpy(), [bt["r10_wps_boxes"][b, s][bt["r10_wps_bvalid"][b, s]].numpy() for s in range(NL)], pos[b, c, :NL])["valid"].sum())
    assert n > 0 and float(L_["r10_wps_n_wp"]) == n


# =========================================================================== #
# the dataset side                                                            #
# =========================================================================== #
def _ds(cfg):
    eps = T._synth_episodes(2, cfg.core, seed=0, clip_ids=[CLIP, CLIP + "-b"])
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    T.restrict_window_starts(ds, "first")
    return ds


def _store(tmp_path, ds, clips, row=None):
    k = int(ds.window) - 1 + int(ds._raw_offset(ds.episodes[0])) if row is None else row
    rng = np.random.default_rng(2)
    drv = [np.ones(L.FRAME.shape, bool) for _ in clips]
    bx = [[np.array([[10.0 + i, 0.0, 0.0, 4.0, 2.0]], np.float32) for _ in range(L.N_FRAMES)] for i, _ in enumerate(clips)]
    return L.write_store(tmp_path / "s.zip", [f"tok{i}" for i in range(len(clips))], clips, drv, bx, {"now_row": k}), k


def _ns(st, **kw):
    return argparse.Namespace(r10_wps=True, r10_wps_labels=st["path"], r10_wps_labels_md5=st["md5"], **kw)


def test_attach_dataset_joins_every_window_and_item_carries_all_four_keys(tmp_path):
    _, cfg = _build()
    ds = _ds(cfg)
    clips = [CLIP, CLIP + "-b"]
    st, k = _store(tmp_path, ds, clips)
    sid2clip = {int(ds.episodes[i].episode_id): c for i, c in enumerate(clips)}
    stats = W.attach_dataset(ds, _ns(st), sid2clip)
    assert stats["n_windows"] == stats["n_labelled"] == len(ds.index) and stats["frac"] == 1.0 and stats["md5"] == st["md5"]
    it = W.item_fields(ds._r10_wps, int(ds.episodes[0].episode_id), k)
    assert set(it) == set(W.BATCH_KEYS) and bool(it["r10_wps_label"]) and it["r10_wps_drv"].dtype == torch.uint8 and tuple(it["r10_wps_boxes"].shape) == (NL, st["k_max"], 5)
    assert bool(it["r10_wps_bvalid"][:, 0].all())
    assert W.attach_dataset(ds, argparse.Namespace(r10_wps=False), {}) == {}


def test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5(tmp_path):
    _, cfg = _build()
    ds = _ds(cfg)
    clips = [CLIP, CLIP + "-b"]
    sid2clip = {int(ds.episodes[i].episode_id): c for i, c in enumerate(clips)}
    st1, _k = _store(tmp_path, ds, clips[:1])
    with pytest.raises(SystemExit, match="covers"):
        W.attach_dataset(ds, _ns(st1), sid2clip)
    st2, _k = _store(tmp_path, ds, clips, row=3)
    with pytest.raises(SystemExit, match="not at the label's instant"):
        W.attach_dataset(ds, _ns(st2), sid2clip)
    st3, _k = _store(tmp_path, ds, clips)
    with pytest.raises(SystemExit, match="md5 mismatch"):
        W.attach_dataset(ds, argparse.Namespace(r10_wps=True, r10_wps_labels=st3["path"], r10_wps_labels_md5="1" * 32), sid2clip)


def test_item_fields_for_an_unlabelled_window_is_empty_and_false(tmp_path):
    _, cfg = _build()
    ds = _ds(cfg)
    st, k = _store(tmp_path, ds, [CLIP])
    src = W.LabelSource(L.WpsStore(st["path"], st["md5"]), {1: CLIP})
    for sid, row in ((2, k), (1, k + 1)):                                  # no clip / the wrong instant
        it = W.item_fields(src, sid, row)
        assert not bool(it["r10_wps_label"]) and int(it["r10_wps_drv"].sum()) == 0 and not bool(it["r10_wps_bvalid"].any())


# =========================================================================== #
# warm restart, G-DVB, stamp, trainer + loader hops, G-LIVE                    #
# =========================================================================== #
def test_warm_resume_admits_only_the_heads_and_refuses_anything_else():
    m0, cfg = _build()
    opt0 = T.build_optimizer(m0, _opt_args())
    losses = _losses(m0, _batch(cfg))
    opt0.zero_grad(set_to_none=True)
    losses["loss"].backward()
    opt0.step()
    state = {"model": {k: v.detach().clone() for k, v in m0.state_dict().items()}, "opt": opt0.state_dict(), "step": 12478}
    assert not RES.state_has_new_keys(state)
    m1, _ = _build()
    W.attach(m1, _args())
    opt1 = T.build_optimizer(m1, _opt_args())
    rec = RES.warm_resume(m1, opt1, state)
    assert rec["n_new_keys"] == 2 * 5 and all(k.startswith(RES.NEW_PREFIX) for k in rec["new_keys"]) and RES.NEW_PREFIX == W.KEY_PREFIX
    for k, v in state["model"].items():
        assert torch.equal(v, m1.state_dict()[k]), k
    head_ids = {id(p) for p in W._heads(m1).parameters()}
    assert len(opt1.state) == len(opt0.state) > 0 and not any(id(p) in head_ids for p in opt1.state)
    m2, _ = _build()
    W.attach(m2, _args())
    with pytest.raises(SystemExit, match="missing non-r10-wps"):
        RES.load_model(m2, {k: v for k, v in state["model"].items() if k != next(iter(state["model"]))})
    with pytest.raises(SystemExit, match="unexpected"):
        RES.load_model(m2, dict(state["model"], **{"bogus.key": torch.zeros(1)}))
    ema0 = WE.WeightEMA(m0, 0.9)
    ema1 = WE.WeightEMA(m1, 0.9)
    ext = RES.extend_ema_state(ema0.state_dict(), ema1, m1)
    assert len(ext["r10_wps_added"]) == 10
    ema1.load_state_dict(ext, m1)


def test_GDVB_entries_and_the_mismatch_arms():
    assert D.REGISTRY["r10_wps"].kind == "built" and D.REGISTRY["w_r10_wps"].kind == "loss"
    assert D.REGISTRY["r10_wps_labels"].kind == "elsewhere" and D.REGISTRY["r10_wps_labels_md5"].kind == "elsewhere"
    m_off, _ = _build()
    m_on, _ = _build()
    W.attach(m_on, _args())
    assert W.dvb_check(m_on, _args()) == [] and W.dvb_check(m_off, _args(on=False)) == []
    assert W.dvb_check(m_off, _args()) and W.dvb_check(m_on, _args(on=False))
    assert W.dvb_check_weight(m_on, _args()) == [] and W.dvb_check_weight(m_on, _args(w=2.0))
    s = W.samplers(m_on)[1][1]
    keep, s._wps_tap = s._wps_tap, None
    assert W.dvb_check(m_on, _args()), "a head whose sampler does not feed it is a mismatch"
    s._wps_tap = keep
    m_on._perception.r10_wps[0].n_steps = 3
    assert W.dvb_check(m_on, _args())


def test_stamp_reads_the_built_heads():
    m, _ = _build()
    assert W.stamp(m, _args()) is None
    W.attach(m, _args())
    s = W.stamp(m, _args())
    assert s["n_heads"] == 2 and s["built"] and s["layers"] == [0, 1] and s["slot_frames"] == [1, 2, 3, 4, 6, 8] and s["wp_times_s"][-1] == 6.0 and "NOT detached" in s["input"]
    assert s["declared"]["w"] == 1.0 and s["declared"]["d_clip_m"] == 10.0


def test_the_trainer_and_the_loader_carry_every_hop():
    src = inspect.getsource(T)
    for needle in ("_r10w.add_arguments(g8)", "_r10w.pin_args(args)", "_r10w.attach(model, args)", "_r10w.attach_dataset(ds, args,", "_r10w.item_fields(self._r10_wps",
                   "_r10w.loss_term(model, out, batch, device, extra)", "_r10w.begin(model)", "_r10w.register_dvb_levers(_dvb.register)", "_r10wres.warm_resume(model, opt, state)",
                   "_r10wres.extend_ema_state(_ema_resume, _ema, model)", '"r10_wps": (_r10w.stamp(model, args)'):
        assert needle in src, needle
    from tanitad.eval import refcv7_loader as LD
    assert "tr._r10w.attach(model, args)" in inspect.getsource(LD)
    assert "w_r10_wps" in T.REFC_WEIGHT_GATES and T.REFC_WEIGHT_GATES["w_r10_wps"]["gate"](_args())[0]
    assert not T.REFC_WEIGHT_GATES["w_r10_wps"]["gate"](_args(bev_coupling=False))[0]


def _rows(n=3, **over):
    base = {"r10_wps": 1.2, "r10_wps_n_windows": 16.0, "r10_wps_n_labelled": 16.0, "r10_wps_n_wp": 900.0, "r10_wps_n_drv_pos": 400.0, "r10_wps_n_occ_pos": 20.0,
            "r10_wps_drv_auroc": 0.6, "r10_wps_occ_auroc": 0.7, "r10_wps_drv": 0.5, "r10_wps_occ": 0.3, "r10_wps_dist": 0.2}
    return [dict(base, step=i * 50, **over) for i in range(n)]


def test_the_live_gate_reads_the_smoke_and_every_defect_fails_it():
    import launch_gate as G
    flags = ["--r10-wps", "--w-r10-wps", "1.0", "--r10-wps-labels", "/x", "--r10-wps-labels-md5", "0" * 32]
    assert G.r10wps_live_reasons(["--steps", "5"], []) == ([], {"on": False})
    ok, det = G.r10wps_live_reasons(flags, _rows())
    assert ok == [] and det["n_wp_total"] == 2700.0
    assert G.r10wps_live_reasons(flags[:2], _rows())[0], "the four flags are mutually required"
    assert G.r10wps_live_reasons(flags, [])[0]
    assert G.r10wps_live_reasons(flags, [{k: v for k, v in r.items() if k != "r10_wps_n_wp"} for r in _rows()])[0]
    assert G.r10wps_live_reasons(flags, _rows(r10_wps=float("nan")))[0]
    assert G.r10wps_live_reasons(flags, _rows(r10_wps_n_labelled=8.0))[0], "the join must reach the whole batch"
    assert G.r10wps_live_reasons(flags, _rows(r10_wps_n_wp=0.0))[0]
    assert G.r10wps_live_reasons(flags, _rows(r10_wps_n_drv_pos=0.0))[0], "a constant `not drivable` label"
    assert G.r10wps_live_reasons(flags, _rows(r10_wps_n_drv_pos=900.0))[0], "a constant `drivable` label"
    assert G.r10wps_live_reasons(flags, _rows(r10_wps_n_occ_pos=0.0))[0], "a constant `free` label"
    assert "w_r10_wps" in inspect.getsource(G) and G.r10wps_live_reasons.__name__


def test_the_gate_wires_the_live_check_into_its_reasons():
    import launch_gate as G
    src = inspect.getsource(G)
    assert "wlr, wld = r10wps_live_reasons(launch_argv, rows)" in src and "    reasons += wlr\n" in src.replace("\r\n", "\n")
