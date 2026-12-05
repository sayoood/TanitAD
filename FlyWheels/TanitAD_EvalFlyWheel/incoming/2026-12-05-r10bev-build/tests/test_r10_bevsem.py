"""refcv10 R10-BEV (L3): the BEV semantic head on the planner's pooled BEV -- reachability, controls, deliberate regressions.

Built on a tiny REAL RefCV3Model (resnet18 at 64x64, pretrained=False) with the 10 cm branch and the A6 pooled planner BEV (the `test_map_only_ft` rig),
driven through the trainer's OWN `compute_losses_v3`. Every claim carries its control: an exact-zero control, a mutation that must go RED, and the default
that must change NOTHING (A1X-C's build and training forward are bit-identical with the lever off).

REACHABILITY HOP TABLE (argparse -> model attribute -> forward -> loss -> backward), pinned below by running it AND by source needles:
  1 argparse     scripts/refc_v3_train.py       `_r10b.add_arguments(g8)`: --r10-bev-sem / --w-r10-bev-sem / --r10-bev-labels / --r10-bev-labels-md5 (off / 0.0 / None / None)
  2 pin          scripts/refc_v3_train.py       `_r10b.pin_args(args)` (both directions)
  3 attribute    tanitad/refs/refcv10_bevsem.py `attach` -> `model._perception.r10_bev_sem` + `model._w_r10_bev_sem`   (train(): right after `_p3f.attach`, before `build_optimizer`)
  4 dataset      scripts/refc_v3_train.py       `_r10b.attach_dataset` -> `ds._r10_bev` -> `V3Dataset.__getitem__` -> `item_fields` (`r10_bev_sem`, `r10_bev_label`)
  5 forward      refc_v3.py `_bev_hook`          `out["perception"]["bev_feats"]` (the pooled planner BEV, attached)
  6 loss         scripts/refc_v3_train.py       `compute_losses_v3`: `_r10b.loss_term(...)` -> `loss = loss + term`
  7 backward     the head AND the BEV branch (bev_pool.proj, the 0.25 m encoder, the trunk) receive a NON-ZERO gradient from the CE alone
"""
from __future__ import annotations

import argparse
import copy
import dataclasses as dc
import inspect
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
from tanitad.data.rig_projection import RigCamera  # noqa: E402
from tanitad.data.semantic_map_gt_fine import EXTENT_V2  # noqa: E402
from tanitad.data.v2_dataset import stable_episode_id  # noqa: E402
from tanitad.models import map_head_hires as H  # noqa: E402
from tanitad.models import refcv6_perception_branch as PB  # noqa: E402
from tanitad.models.trunk_shapes import frame_for_width  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv10_bev_resume as RES  # noqa: E402
from tanitad.refs import refcv10_bevsem as B  # noqa: E402
from tanitad.refs import refcv10_bevsem_labels as L  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import weight_ema as W  # noqa: E402

CLIP = "synthetic-r10bev-clip"
GRID = L.PLANNER_FRAME.shape                                     # (240, 128)


# =========================================================================== #
# the rig                                                                     #
# =========================================================================== #
def _build(seed: int = 0, grad_ckpt: bool = True):
    torch.manual_seed(seed)
    cfg = v3.refc_v3_smoke_config(hier=True)
    cfg.core.encoder = dc.replace(cfg.core.encoder, trunk="timm", trunk_name="resnet18.a1_in1k", trunk_pretrained=False, in_channels=9,
                                  image_size=64, image_width=None, trunk_frozen_bn=True)
    model = v3.RefCV3Model(cfg)
    model.core.encoder.enable_s8_tap()
    hcfg = H.MapHiresConfig(w_map_hires=1.0, x_max_m=float(EXTENT_V2.x_max_m), y_half_m=float(EXTENT_V2.y_half_m), d_lift=16, d_model=16, d_up=16,
                            dilations=(1, 2), grad_ckpt=grad_ckpt, near_lift_x_m=20.0, near_refine_blocks=1)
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


def _batch(cfg, labelled=(True, True), seed=3):
    eps = T._synth_episodes(2, cfg.core, seed=0, clip_ids=[CLIP, CLIP + "-b"])
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=20, channels=cfg.core.encoder.in_channels)
    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    v7l = T.v7l
    batch["lat_v7"] = torch.tensor([0, v7l.IGNORE_ID], dtype=torch.long)
    batch["lon_v7"] = torch.tensor([len(v7l.HEADS["tac_lon"]) - 1, v7l.IGNORE_ID], dtype=torch.long)
    batch["nav_cmd"] = torch.tensor([1, 2], dtype=torch.long)
    batch["nav_valid"] = torch.tensor([True, True])
    batch["tac_goal_y"] = torch.zeros(2, len(v7l.TAC_GOAL_TOKENS))
    batch["tac_goal_w"] = torch.zeros(2, len(v7l.TAC_GOAL_TOKENS))
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 8, (2, 600, 320), generator=g, dtype=torch.uint8)
    codes[:, :40] = 255
    batch.update({"map_fine": codes, "map_fine_label": torch.tensor([True, True]), "map_ep": torch.tensor([int(stable_episode_id(CLIP))] * 2)})
    sem = torch.randint(0, L.N_CLASSES, (2, *GRID), generator=g, dtype=torch.uint8)
    sem[:, :20] = L.IGNORE
    batch["r10_bev_sem"] = sem
    batch["r10_bev_label"] = torch.tensor(list(labelled))
    return batch


def _args(on=True, w=1.0, **kw):
    a = dict(r10_bev_sem=on, w_r10_bev_sem=w if on else 0.0, r10_bev_labels="/x/l.npz" if on else None, r10_bev_labels_md5="0" * 32 if on else None,
             map_hires="on", bev_source="map_hires_pool", v2_cache="/x/c", seed=0)
    a.update(kw)
    return argparse.Namespace(**a)


def _opt_args():
    return argparse.Namespace(lr=1e-3, weight_decay=1e-4, opt="dd", encoder_lr_mult=0.5, r8_train_only_map=False)


def _losses(model, batch, seed=5):
    torch.manual_seed(seed)
    model.train()
    return T.compute_losses_v3(model, batch, "cpu", mode="diffusion")


def _grads(term, model, names):
    """backward() on `term` ALONE and read the named parameters' .grad (None = the term never reached it). `.backward`, not `autograd.grad`: the 10 cm
    branch runs under gradient checkpointing, which `autograd.grad` does not support."""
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
# the pure pieces: head + loss                                                #
# =========================================================================== #
def test_head_shape_params_and_default_init_is_non_zero():
    h = B.BevSemHead(96)
    assert sum(p.numel() for p in h.parameters()) == 96 * 64 * 9 + 64 + 64 * 7 + 7 == 55_815
    y = h(torch.randn(2, 96, 120, 64))
    assert tuple(y.shape) == (2, 7, 240, 128) and tuple(y.shape[-2:]) == GRID
    assert float(h.cls.weight.abs().sum()) > 0.0 and float(h.conv.weight.abs().sum()) > 0.0                # not the zero-init trap


def test_bev_ce_matches_a_hand_value_and_ignores_255():
    torch.manual_seed(0)
    lg = torch.randn(2, 7, 6, 5, requires_grad=True)
    tg = torch.randint(0, 7, (2, 6, 5), dtype=torch.uint8)
    tg[:, :2] = 255
    loss, n = B.bev_ce(lg, tg, torch.tensor([True, True]))
    ref = torch.nn.functional.cross_entropy(lg, tg.long(), ignore_index=255)
    assert float(loss) == pytest.approx(float(ref), rel=1e-6) and n == 2 * 4 * 5
    loss.backward()
    assert float(lg.grad[:, :, :2].abs().sum()) == 0.0 and float(lg.grad[:, :, 2:].abs().sum()) > 0.0       # ignored cells carry EXACTLY zero gradient


def test_bev_ce_zero_labelled_and_all_ignored_are_exactly_zero_and_still_attached():
    lg = torch.randn(2, 7, 6, 5, requires_grad=True)
    for tg, lab in ((torch.randint(0, 7, (2, 6, 5), dtype=torch.uint8), torch.tensor([False, False])),
                    (torch.full((2, 6, 5), 255, dtype=torch.uint8), torch.tensor([True, True]))):
        lg.grad = None
        loss, n = B.bev_ce(lg, tg, lab)
        assert float(loss) == 0.0 and loss.requires_grad and n == 0
        loss.backward()
        assert float(lg.grad.abs().sum()) == 0.0                                                          # the labeller-OFF control: gradient EXACTLY 0.0


def test_bev_ce_only_the_labelled_windows_count():
    lg = torch.randn(3, 7, 4, 4, requires_grad=True)
    tg = torch.randint(0, 7, (3, 4, 4), dtype=torch.uint8)
    loss, _ = B.bev_ce(lg, tg, torch.tensor([True, False, True]))
    loss.backward()
    assert float(lg.grad[1].abs().sum()) == 0.0 and float(lg.grad[0].abs().sum()) > 0.0


def test_class_signal_known_values():
    lg = torch.zeros(1, 7, 2, 2)
    lg[0, 3] = 5.0                                                                                      # predicts `centerline` everywhere
    tg = torch.tensor([[[3, 3], [0, 255]]], dtype=torch.uint8)
    s = B.class_signal(lg, tg, torch.tensor([True]))
    assert s["r10_bev_sem_acc"] == pytest.approx(2 / 3) and s["r10_bev_sem_iou_centerline"] == pytest.approx(2 / 3) and s["r10_bev_sem_iou_background"] == 0.0
    assert B.class_signal(lg, tg, torch.tensor([False])) == {}


# =========================================================================== #
# the flag contract                                                           #
# =========================================================================== #
def test_the_default_parses_off_and_the_four_flags_exist_with_off_defaults():
    a = T.build_parser().parse_args(["--arm", "hier", "--out", "z"])                                  # --arm and --out are required (as test_declared_vs_built._parse)
    assert (a.r10_bev_sem, a.w_r10_bev_sem, a.r10_bev_labels, a.r10_bev_labels_md5) == (False, 0.0, None, None)
    B.pin_args(a)                                                                                       # OFF + no orphan: nothing refused


@pytest.mark.parametrize("kw,needle", [
    (dict(on=False, w_r10_bev_sem=1.0), "reach nothing"),
    (dict(on=False, r10_bev_labels="/x"), "reach nothing"),
    (dict(w=0.0), "never trained"),
    (dict(r10_bev_labels=None), "labels"),
    (dict(r10_bev_labels_md5=None), "md5"),
    (dict(map_hires="off"), "map-hires"),
    (dict(bev_source="s16_lift"), "map_hires_pool"),
    (dict(v2_cache=None), "v2-cache"),
])
def test_RED_every_dead_combination_refuses(kw, needle):
    on = kw.pop("on", True)
    w = kw.pop("w", 1.0)
    a = _args(on=on, w=w, **kw)
    if not on:
        a.w_r10_bev_sem = kw.get("w_r10_bev_sem", 0.0)
    with pytest.raises(SystemExit, match=needle):
        B.pin_args(a)


def test_the_full_lever_passes_the_pin():
    B.pin_args(_args())


def test_off_attach_builds_nothing_and_changes_no_key():
    m, _ = _build()
    keys = set(m.state_dict())
    cfg = B.attach(m, _args(on=False))
    assert not cfg.enabled and set(m.state_dict()) == keys and getattr(m._perception, "r10_bev_sem", None) is None and not hasattr(m, "_w_r10_bev_sem")


def test_on_attach_adds_exactly_the_four_head_tensors_and_moves_no_other_init():
    m0, _ = _build(seed=0)
    m1, _ = _build(seed=0)
    B.attach(m1, _args())
    new = sorted(set(m1.state_dict()) - set(m0.state_dict()))
    assert new == sorted(B.KEY_PREFIX + s for s in ("conv.weight", "conv.bias", "cls.weight", "cls.bias")) and set(m0.state_dict()) <= set(m1.state_dict())
    for k, v in m0.state_dict().items():                                                                 # the head's init draws ran in a forked RNG: NO shared init moved
        assert torch.equal(v, m1.state_dict()[k]), k
    with pytest.raises(SystemExit, match="already attached"):
        B.attach(m1, _args())


def test_attach_refuses_a_build_without_the_pooled_bev():
    m, _ = _build()
    m._perception.bev_pool = None
    with pytest.raises(SystemExit, match="pooled planner BEV"):
        B.attach(m, _args())


# =========================================================================== #
# reachability: the CE alone reaches the head AND the BEV branch               #
# =========================================================================== #
BEV_BRANCH = ("_perception.bev_pool.proj.0.weight",)


def _encoder_param(m):
    return next(n for n, p in m.named_parameters() if n.startswith("_map_hires.encoder") and p.dim() == 4)


def _trunk_param(m):
    return next(n for n, p in m.named_parameters() if n.startswith("core.encoder") and p.dim() == 4 and p.requires_grad)


def _assert_live(losses, m):
    """THE reachability check (also the mutation target): the term is emitted, finite, and its gradient is non-zero on the head AND on the BEV branch."""
    assert "r10_bev_sem" in losses, "the loss term was never emitted (the call is unreachable)"
    assert torch.isfinite(losses["r10_bev_sem"]) and float(losses["r10_bev_n_labelled"]) == 2.0
    names = [B.KEY_PREFIX + "conv.weight", B.KEY_PREFIX + "cls.weight", *BEV_BRANCH, _encoder_param(m), _trunk_param(m)]
    g = _grads(losses["r10_bev_sem"], m, names)
    for n in names:
        assert _gabs(g[n]) > 0.0, f"gradient on {n} is zero: the CE does not reach it"
    return g


def test_GREEN_the_term_is_live_and_its_gradient_reaches_the_head_the_bev_branch_the_encoder_and_the_trunk():
    m, cfg = _build()
    B.attach(m, _args())
    _assert_live(_losses(m, _batch(cfg)), m)


def test_the_total_loss_contains_exactly_w_times_the_term():
    m, cfg = _build()
    B.attach(m, _args(w=2.5))
    bt = _batch(cfg)
    sd = copy.deepcopy(m.state_dict())                                                                  # the train forward UPDATES core.lat_log_prior / core.lon_log_prior (an EMA the next cls loss reads):
    on = _losses(m, bt)                                                                                 # a second call on the SAME model is a different state, so restore it (base-model behaviour, not the lever's)
    m.load_state_dict(sd)
    m._w_r10_bev_sem = 0.0                                                                             # the dose at 0: the SAME model, the same RNG, the same state
    off = _losses(m, bt)
    assert float(on["loss"] - off["loss"]) == pytest.approx(2.5 * float(on["r10_bev_sem"]), rel=1e-5, abs=1e-6)


def test_ZERO_CONTROL_dose_at_zero_gives_exactly_zero_gradient_on_the_head_and_a_nonzero_one_at_weight_one():
    m, cfg = _build()
    B.attach(m, _args())
    bt = _batch(cfg)
    names = [B.KEY_PREFIX + "conv.weight", B.KEY_PREFIX + "cls.bias"]
    m._w_r10_bev_sem = 0.0
    g0 = _grads(_losses(m, bt)["loss"], m, names)
    assert all(_gabs(g0[n]) == 0.0 for n in names), "dose 0 must give an EXACT zero gradient on the head"
    m._w_r10_bev_sem = 1.0
    g1 = _grads(_losses(m, bt)["loss"], m, names)
    assert all(_gabs(g1[n]) > 0.0 for n in names)


def test_ZERO_CONTROL_an_unlabelled_batch_is_a_counted_exact_zero_on_the_head_and_the_bev():
    m, cfg = _build()
    B.attach(m, _args())
    L_ = _losses(m, _batch(cfg, labelled=(False, False)))
    assert float(L_["r10_bev_sem"]) == 0.0 and float(L_["r10_bev_n_labelled"]) == 0.0 and float(L_["r10_bev_n_cells"]) == 0.0
    names = [B.KEY_PREFIX + "conv.weight", *BEV_BRANCH, _encoder_param(m)]
    g = _grads(L_["r10_bev_sem"], m, names)
    assert all(_gabs(g[n]) == 0.0 and g[n] is not None for n in names)


def test_RED_a_deleted_emission_goes_RED(monkeypatch):
    """Deliberate regression 1 (behavioural): the loss term silently not emitted -> the reachability check must fail."""
    m, cfg = _build()
    B.attach(m, _args())
    monkeypatch.setattr(B, "loss_term", lambda *a, **k: None)
    with pytest.raises(AssertionError, match="never emitted"):
        _assert_live(_losses(m, _batch(cfg)), m)


def test_RED_a_deleted_source_call_goes_RED_by_needle():
    """Deliberate regression 2 (source): the trainer's call line deleted from `compute_losses_v3` -> the needle check fails."""
    src = inspect.getsource(T.compute_losses_v3)
    needle = "_r10b.loss_term(model, out, batch, device, extra)"
    assert needle in src and "loss = loss + _r10b_term" in src
    mutated = "\n".join(ln for ln in src.splitlines() if needle not in ln)
    assert needle not in mutated


def test_RED_a_detached_input_loses_the_bev_gradient(monkeypatch):
    """Deliberate regression 3: detaching `bev_feats` leaves the head trained but the BEV branch with EXACTLY zero gradient -- the check sees it."""
    m, cfg = _build()
    B.attach(m, _args())
    real = m._perception.r10_bev_sem.forward
    monkeypatch.setattr(m._perception.r10_bev_sem, "forward", lambda bev: real(bev.detach()))
    L_ = _losses(m, _batch(cfg))
    with pytest.raises(AssertionError, match="proj.0.weight"):
        _assert_live(L_, m)


def test_EVAL_mode_the_term_is_absent_and_the_eval_loss_is_the_off_loss():
    m0, cfg = _build()
    m1, _ = _build()
    B.attach(m1, _args())
    bt = _batch(cfg)
    with torch.no_grad():
        torch.manual_seed(7)
        m0.eval()
        a = T.compute_losses_v3(m0, bt, "cpu", mode="diffusion")
        torch.manual_seed(7)
        m1.eval()
        b = T.compute_losses_v3(m1, bt, "cpu", mode="diffusion")
    assert "r10_bev_sem" not in b and torch.equal(a["loss"], b["loss"])


def test_OFF_IDENTITY_with_the_head_built_and_the_dose_at_zero_the_training_loss_is_bit_identical_to_the_off_build():
    m0, cfg = _build()
    m1, _ = _build()
    B.attach(m1, _args())
    m1._w_r10_bev_sem = 0.0
    bt = _batch(cfg)
    a, b = _losses(m0, bt, seed=9), _losses(m1, bt, seed=9)
    assert torch.equal(a["loss"], b["loss"])
    assert set(a) <= set(b) and {k for k in b if k not in a} >= {"r10_bev_sem"}


def test_a_built_head_with_a_batch_missing_the_labels_or_the_bev_refuses():
    m, cfg = _build()
    B.attach(m, _args())
    bt = _batch(cfg)
    bad = {k: v for k, v in bt.items() if k != "r10_bev_sem"}
    with pytest.raises(SystemExit, match="dataset hook"):
        _losses(m, bad)
    wrong = dict(bt, r10_bev_sem=torch.zeros(2, 10, 10, dtype=torch.uint8))
    with pytest.raises(SystemExit, match="disagree"):
        _losses(m, wrong)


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
    w = L.StoreWriter(L.PLANNER_FRAME, k)
    for i, c in enumerate(clips):
        a = np.full(GRID, i + 1, np.uint8)
        w.add(c, k, a)
    return w.write(tmp_path / "s.npz"), k


def test_attach_dataset_joins_every_window_and_item_carries_both_keys(tmp_path):
    _, cfg = _build()
    ds = _ds(cfg)
    info, k = _store(tmp_path, ds, [CLIP, CLIP + "-b"])
    sid2clip = {int(stable_episode_id(c)): c for c in (CLIP, CLIP + "-b")}
    a = _args(r10_bev_labels=info["path"], r10_bev_labels_md5=info["md5"])
    cen = B.attach_dataset(ds, a, sid2clip)
    assert cen["n_windows"] == 2 and cen["n_labelled"] == 2 and cen["frac"] == 1.0 and cen["now_row"] == k
    it = ds[0]
    assert it["r10_bev_sem"].dtype == torch.uint8 and tuple(it["r10_bev_sem"].shape) == GRID and bool(it["r10_bev_label"])
    assert int(it["r10_bev_sem"][0, 0]) in (1, 2)
    assert B.attach_dataset(_ds(cfg), _args(on=False), sid2clip) == {}                                    # OFF: touches nothing


def test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5(tmp_path):
    _, cfg = _build()
    sid2clip = {int(stable_episode_id(c)): c for c in (CLIP, CLIP + "-b")}
    ds = _ds(cfg)
    info, k = _store(tmp_path, ds, [CLIP])                                                                # one of two clips labelled: 50 % < 99.9 %
    a = _args(r10_bev_labels=info["path"], r10_bev_labels_md5=info["md5"])
    with pytest.raises(SystemExit, match="masked subset"):
        B.attach_dataset(ds, a, sid2clip)
    info2, _ = _store(tmp_path, ds, [CLIP, CLIP + "-b"], row=k + 5)                                       # labels of another instant
    with pytest.raises(SystemExit, match="not at the label's instant"):
        B.attach_dataset(_ds(cfg), _args(r10_bev_labels=info2["path"], r10_bev_labels_md5=info2["md5"]), sid2clip)
    with pytest.raises(SystemExit, match="md5"):
        B.attach_dataset(_ds(cfg), _args(r10_bev_labels=info2["path"], r10_bev_labels_md5="1" * 32), sid2clip)


def test_item_fields_for_an_unlabelled_window_is_all_ignore_and_false(tmp_path):
    _, cfg = _build()
    ds = _ds(cfg)
    info, k = _store(tmp_path, ds, [CLIP])
    src = B.LabelSource(L.BevSemStore(info["path"], info["md5"]), {1: CLIP})
    f = B.item_fields(src, 2, k)                                                                          # an episode with no clip in the table
    assert not bool(f["r10_bev_label"]) and int((f["r10_bev_sem"] != L.IGNORE).sum()) == 0 and tuple(f["r10_bev_sem"].shape) == GRID


# =========================================================================== #
# the warm restart                                                            #
# =========================================================================== #
def test_warm_resume_admits_only_the_head_and_refuses_anything_else(tmp_path):
    m0, cfg = _build()
    opt0 = T.build_optimizer(m0, _opt_args())
    losses = _losses(m0, _batch(cfg))
    opt0.zero_grad(set_to_none=True)
    losses["loss"].backward()
    opt0.step()
    state = {"model": {k: v.detach().clone() for k, v in m0.state_dict().items()}, "opt": opt0.state_dict(), "step": 12478}
    assert not RES.state_has_new_keys(state)
    m1, _ = _build()
    B.attach(m1, _args())
    opt1 = T.build_optimizer(m1, _opt_args())
    rec = RES.warm_resume(m1, opt1, state)
    assert rec["n_new_keys"] == 4 and all(k.startswith(RES.NEW_PREFIX) for k in rec["new_keys"])
    for k, v in state["model"].items():
        assert torch.equal(v, m1.state_dict()[k]), k
    assert len(opt1.state) == len(opt0.state) and len(opt1.state) > 0                                    # every old parameter's Adam state was re-keyed; the head's is fresh
    head_ids = {id(p) for p in m1._perception.r10_bev_sem.parameters()}
    assert not any(id(p) in head_ids for p in opt1.state)
    bad = {k: v for k, v in state["model"].items() if k != next(iter(state["model"]))}                   # a missing NON-head tensor
    m2, _ = _build()
    B.attach(m2, _args())
    with pytest.raises(SystemExit, match="missing non-r10-bev"):
        RES.load_model(m2, bad)
    ext = dict(state["model"], **{"bogus.key": torch.zeros(1)})
    with pytest.raises(SystemExit, match="unexpected"):
        RES.load_model(m2, ext)


def test_warm_resume_ema_gains_the_head_from_the_live_values():
    m0, _ = _build()
    ema0 = W.WeightEMA(m0, 0.9)
    m1, _ = _build()
    B.attach(m1, _args())
    ema1 = W.WeightEMA(m1, 0.9)
    ext = RES.extend_ema_state(ema0.state_dict(), ema1, m1)
    assert len(ext["r10_bev_added"]) == 4 and all(n.startswith(RES.NEW_PREFIX) for n in ext["r10_bev_added"])
    ema1.load_state_dict(ext, m1)                                                                         # the extended shadow now fits the model exactly


# =========================================================================== #
# G-DVB + the stamp + the loader                                              #
# =========================================================================== #
def test_GDVB_entries_and_the_mismatch_arms():
    assert D.REGISTRY["r10_bev_sem"].kind == "built" and D.REGISTRY["w_r10_bev_sem"].kind == "loss"
    assert D.REGISTRY["r10_bev_labels"].kind == "elsewhere" and D.REGISTRY["r10_bev_labels_md5"].kind == "elsewhere"
    m_off, _ = _build()
    m_on, _ = _build()
    B.attach(m_on, _args())
    assert B.dvb_check(m_on, _args()) == [] and B.dvb_check(m_off, _args(on=False)) == []
    assert B.dvb_check(m_off, _args())                                                                    # declared, not built
    assert B.dvb_check(m_on, _args(on=False))                                                              # built, not declared
    assert B.dvb_check_weight(m_on, _args()) == [] and B.dvb_check_weight(m_on, _args(w=2.0))             # the weight the loss multiplies by must equal the argv's
    m_on._perception.r10_bev_sem.upsample = 3
    assert B.dvb_check(m_on, _args())                                                                      # a head that is not the label frame's


def test_stamp_reads_the_built_head():
    m, _ = _build()
    assert B.stamp(m, _args()) is None
    B.attach(m, _args())
    s = B.stamp(m, _args())
    assert s["n_params"] == int(m._perception.bev_pool.d_out) * 64 * 9 + 64 + 64 * 7 + 7 and s["built"] and s["classes"] == list(L.CLASS_NAMES)
    assert s["frame"] == dc.asdict(L.PLANNER_FRAME) and "NOT detached" in s["input"]


def test_the_trainer_and_the_loader_carry_every_hop():
    src = inspect.getsource(T)
    for needle in ("_r10b.add_arguments(g8)", "_r10b.pin_args(args)", "_r10b.attach(model, args)", "_r10b.attach_dataset(ds, args,",
                   "_r10b.item_fields(self._r10_bev", "_r10b.loss_term(model, out, batch, device, extra)", "_r10b.register_dvb_levers(_dvb.register)",
                   "_r10bres.warm_resume(model, opt, state)", "_r10bres.extend_ema_state(_ema_resume, _ema, model)", '"r10_bev_sem": (_r10b.stamp(model, args)'):
        assert needle in src, needle
    from tanitad.eval import refcv7_loader as LD
    assert "tr._r10b.attach(model, args)" in inspect.getsource(LD)
    assert "w_r10_bev_sem" in T.REFC_WEIGHT_GATES
