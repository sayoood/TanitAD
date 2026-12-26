"""Geometry tests of vagt_checker (numpy only; tanitad venv).  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q test_vagt_checker_geo.py"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import vagt_checker as K


def ag(**kw):
    d = {"id": "a", "cls": 0, "box": (5.0, 1.0, 0.3, 4.5, 1.9), "vel": (4.0, 0.0)}
    d.update(kw)
    return d


def test_cv_heading_matches_ttc_dump_variant_a_forward_and_backward():
    tr, pres = K.agent_track(ag(vel=(3.0, 0.0), box=(5, 1, 0.0, 4, 2)), "cv_heading")
    assert pres.all() and tr.shape == (41, 3)
    assert np.allclose(tr[:, 0], 5 + 3.0 * np.arange(41) * 0.1) and np.allclose(tr[:, 1], 1.0)
    tr, _ = K.agent_track(ag(vel=(-3.0, 0.0), box=(5, 1, 0.0, 4, 2)), "cv_heading")      # velocity opposite to heading: moves backwards at |v|
    assert np.allclose(tr[:, 0], 5 - 3.0 * np.arange(41) * 0.1)


def test_static_class_never_moves_in_any_forecast_mode():
    a = ag(cls=3, vel=(9.0, 9.0), fut=np.ones((8, 3)))
    for mode in ("cv_heading", "cv_vel"):
        tr, _ = K.agent_track(a, mode)
        assert np.allclose(tr[:, :2], tr[0, :2])


def test_fut_mode_hits_keyframes_and_interpolates_linearly():
    f = np.zeros((8, 3))
    f[:, 0] = 2.0 * (np.arange(8) + 1)                    # +2 m per 0.5 s
    tr, _ = K.agent_track(ag(box=(0, 0, 0, 4, 2), fut=f), "fut")
    assert np.allclose(tr[::5, 0], 2.0 * np.arange(9)) and np.allclose(tr[:, 0], 4.0 * np.arange(41) * 0.1)


def test_fut_mode_short_horizon_continues_cv():
    f = np.zeros((2, 3))
    f[:, 0] = [1.0, 2.0]
    tr, _ = K.agent_track(ag(box=(0, 0, 0, 4, 2), fut=f), "fut")
    assert np.allclose(tr[10, 0], 2.0) and np.allclose(tr[40, 0], 2.0 + 2.0 * 3.0)


def test_gt_sc_absent_outside_observed_span_and_frozen_single_obs():
    m = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    fut = np.zeros((8, 3))
    fut[:, 0] = 1.0 * (np.arange(8) + 1)
    tr, pres = K.agent_track(ag(box=(0, 0, 0, 4, 2), sc_fut=fut, sc_mask=m), "gt_sc")
    assert pres[:16].all() and not pres[16:].any()                                    # observed k = 0..3 -> steps 0..15
    assert np.allclose(tr[:16, 0], np.arange(16) * 0.2)
    m1 = np.ones(8, bool)
    fz = np.tile([5.0, 1.0, 0.3], (8, 1))
    tr, pres = K.agent_track(ag(sc_fut=fz, sc_mask=m1), "gt_sc")
    assert pres.all() and np.allclose(tr[:, 0], 5.0)


def test_world_transform_round_trip_and_heading():
    ego = (100.0, -50.0, np.pi / 2)
    w = K.ego_to_world(np.array([[10.0, 0.0, 0.0]]), ego)[0]
    assert np.allclose(w, [100.0, -40.0, np.pi / 2], atol=1e-9)


def test_veto_keep_semantics():
    keep = K.veto_keep(np.array([1.0, 0.0, 1.0, 0.5]), np.array([1.0, 1.0, 0.0, 1.0]))
    assert keep.tolist() == [True, False, False, True]          # nc 0.5 (static hit) is not an at-fault zero


def test_agents_from_pred_threshold_and_decode():
    import torch
    p = {"presence_logit": torch.tensor([[5.0, -5.0, 0.1]]), "cls_logits": torch.tensor([[[9, 0, 0, 0.], [0, 9, 0, 0], [0, 0, 0, 9.]]]),
         "box": torch.tensor([[[1, 2, 4, 2], [0, 0, 1, 1], [3, 3, 1, 1.]]]), "yaw_vec": torch.tensor([[[0.0, 1.0], [0, 1], [1.0, 0.0]]]), "vel": torch.zeros(1, 3, 2)}
    out = K.agents_from_pred(p, 0, 0.5)
    assert [a["id"] for a in out] == ["p000", "p002"] and out[0]["cls"] == 0 and out[1]["cls"] == 3 and abs(out[1]["box"][2] - np.pi / 2) < 1e-6
