"""CPU tests of trk3.py (VA-TRK3), numpy only, synthetic agents.  Run (whole file): PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider forecast/build/dump/tests/test_trk3.py
Deliberate-regression arm: align=False (skipping the ego-motion alignment) must give a NON-zero velocity on an ego-motion-only scene."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import trk3 as T  # noqa: E402

EGO = np.array([[0.0, 0.0, 0.0], [-3.0, 0.4, -0.05], [-6.2, 0.9, -0.11]])        # poses of the three frames in the t0 frame: the car drove forward and yawed


def in_frame(world_xy, ego_row):
    """INDEPENDENT of T.to_t0: the t0-frame point seen from the ego frame at pose ego_row = R(-dyaw) (p - (dx, dy))."""
    dx, dy, dyaw = ego_row
    c, s = math.cos(-dyaw), math.sin(-dyaw)
    px, py = world_xy[0] - dx, world_xy[1] - dy
    return np.array([c * px - s * py, s * px + c * py])


def scene(agents, ego=EGO):
    """agents: [(x0, y0, vx, vy, cls)] world-fixed t0-frame positions at t0 and constant velocities -> three detection dicts, each in its own ego frame."""
    out = []
    for s, t in enumerate(T.SLOT_T):
        xy = [in_frame((x0 + vx * t, y0 + vy * t), ego[s]) for x0, y0, vx, vy, _ in agents]
        out.append({"xy": np.array(xy).reshape(-1, 2), "cls": np.array([a[4] for a in agents], np.int64)})
    return out


def test_constant_velocity_agent_is_recovered_exactly_over_three_points():
    v = np.array([3.1, -1.2])
    det = scene([(12.0, -4.0, v[0], v[1], 0)])
    vel, npts = T.track3(det, EGO)
    assert npts[0] == 3 and np.allclose(vel[0], v, atol=1e-9)


def test_two_points_when_the_oldest_frame_has_no_match():
    v = np.array([2.0, 0.5])
    det = scene([(10.0, 3.0, v[0], v[1], 0)])
    det[2] = {"xy": np.zeros((0, 2)), "cls": np.zeros(0, np.int64)}
    vel, npts = T.track3(det, EGO)
    assert npts[0] == 2 and np.allclose(vel[0], v, atol=1e-9)
    p0 = np.array([10.0, 3.0])
    assert np.allclose(vel[0], (p0 - (p0 - v * 0.5)) / 0.5)


def test_ego_motion_only_scene_gives_zero_agent_velocity_after_alignment_and_nonzero_without():
    """a parked car (world-fixed) seen from a moving, yawing ego: after the alignment its velocity is 0; with the alignment skipped it is not (the regression arm)."""
    det = scene([(15.0, 2.0, 0.0, 0.0, 0)])
    vel, npts = T.track3(det, EGO, align=True)
    assert npts[0] == 3 and np.allclose(vel[0], 0.0, atol=1e-9)
    # without the alignment the same scene must either be unmatched (>2 m apart) or give a clearly non-zero velocity; shrink the ego motion so it still matches, to read a velocity
    ego_small = np.array([[0.0, 0.0, 0.0], [-0.9, 0.1, -0.02], [-1.8, 0.2, -0.04]])
    det2 = scene([(15.0, 2.0, 0.0, 0.0, 0)], ego_small)
    v_al, n_al = T.track3(det2, ego_small, align=True)
    v_no, n_no = T.track3(det2, ego_small, align=False)
    assert np.allclose(v_al[0], 0.0, atol=1e-9)
    assert n_no[0] >= 2 and np.linalg.norm(v_no[0]) > 1.0                       # ~1.8 m/s of phantom motion = the ego's own speed
    v_no_big, n_no_big = T.track3(det, EGO, align=False)
    assert n_no_big[0] == 1 and np.isnan(v_no_big[0]).all()                       # the full ego motion (3 m / frame) breaks the gate without the alignment


def test_a_pair_beyond_the_gate_is_not_matched_and_within_it_is():
    base = [{"xy": np.array([[10.0, 0.0]]), "cls": np.array([0])}]
    far = {"xy": np.array([[10.0 - 2.05, 0.0]]), "cls": np.array([0])}
    near = {"xy": np.array([[10.0 - 1.95, 0.0]]), "cls": np.array([0])}
    z = np.zeros((3, 3))
    v, n = T.track3([base[0], far, far], z)
    assert n[0] == 1 and np.isnan(v[0]).all()
    v, n = T.track3([base[0], near, {"xy": np.zeros((0, 2)), "cls": np.zeros(0, np.int64)}], z)
    assert n[0] == 2 and np.allclose(v[0], [1.95 / 0.5, 0.0])
    assert T.associate([[0, 0]], [0], [[2.0, 0]], [0]) == [(0, 0)]                # exactly 2 m: inside (<=)
    assert T.associate([[0, 0]], [0], [[2.0001, 0]], [0]) == []


def test_class_mismatch_is_not_matched():
    a = {"xy": np.array([[5.0, 0.0]]), "cls": np.array([0])}
    b = {"xy": np.array([[4.5, 0.0]]), "cls": np.array([1])}
    v, n = T.track3([a, b, b], np.zeros((3, 3)))
    assert n[0] == 1


def test_hungarian_beats_greedy_on_a_crowded_pair():
    """t0: a (0,0), b (1.9,0); previous: c (0.95,0), d (-1.0,0).  Greedy takes a-c (0.95) and strands b (b-d = 2.9 m: gated); the Hungarian assignment is a-d, b-c."""
    m = T.associate([[0.0, 0.0], [1.9, 0.0]], [0, 0], [[0.95, 0.0], [-1.0, 0.0]], [0, 0])
    assert sorted(m) == [(0, 1), (1, 0)]


def test_unmatched_t0_detection_keeps_its_own_velocity_in_the_dump():
    n, q = 2, 5
    zz = _slot_dumps(n, q)
    out = T.build_trk3(*zz, tau0=0.5)
    # token 0, query 0: tracked (v = (3, 1)); query 1: a detection with no counterpart: keeps HA-s0's own velocity
    assert np.allclose(out["vel"][0, 0], [3.0, 1.0], atol=1e-5)
    assert np.array_equal(out["vel"][0, 1], zz[0]["vel"][0, 1]) and out["trk3_npts"][0, 1] == 0 and out["trk3_npts"][0, 0] == 3
    # a query below tau0 is never a detection: velocity kept
    assert np.array_equal(out["vel"][0, 2], zz[0]["vel"][0, 2]) and out["trk3_npts"][0, 2] == 0
    # CV forecast over 8 steps at 0.5 s from the (new) velocity
    t = (np.arange(8) + 1) * 0.5
    assert np.allclose(out["fut"][0, 0, :, 0], 3.0 * t, atol=1e-5) and np.allclose(out["fut"][0, 0, :, 1], 1.0 * t, atol=1e-5) and (out["fut"][0, 0, :, 2] == 0).all()
    # the fallback token is HA-s0's own row, untouched: own vel and own fut
    assert out["fallback"][1] == 1
    for k in T.FIELDS + T.SHARED:
        assert np.array_equal(out[k][1], zz[0][k][1]), k
    # everything but vel / fut of a READY row is the slot-0 dump's, bit for bit
    for k in ("presence_logit", "cls_logits", "box", "yaw_vec", "s_plan", "props8", "k_ship"):
        assert np.array_equal(out[k], zz[0][k])
    with pytest.raises(ValueError, match="fallback"):
        bad = [dict(z) for z in zz]
        bad[1]["fallback"] = np.array([0, 0], np.int8)
        T.build_trk3(*bad, tau0=0.5)


def test_cli_round_trip_and_alignment_regression_arm(tmp_path):
    zz = _slot_dumps(2, 5)
    paths = []
    for s, z in enumerate(zz):
        p = tmp_path / f"slot{s}.npz"
        T.save_npz_det(str(p), **{k: v for k, v in z.items()})
        paths.append(str(p))
    o1, o2 = tmp_path / "t.npz", tmp_path / "t2.npz"
    base = ["--slot0", paths[0], "--slot1", paths[1], "--slot2", paths[2], "--tau0", "0.5"]
    assert T.main(base + ["--out", str(o1)]) == 0 and T.main(base + ["--out", str(o2)]) == 0
    assert open(o1, "rb").read() == open(o2, "rb").read()                             # deterministic bytes
    z = np.load(o1)
    assert np.allclose(z["vel"][0, 0], [3.0, 1.0], atol=1e-5)
    o3 = tmp_path / "noalign.npz"
    assert T.main(base + ["--no-align", "--out", str(o3)]) == 0
    z3 = np.load(o3)
    assert not np.allclose(z3["vel"][0, 0], [3.0, 1.0], atol=1e-2) or z3["trk3_npts"][0, 0] == 0         # without alignment the ego motion contaminates it


def _slot_dumps(n, q):
    """token 0 (READY): query 0 = an agent moving (3, 1) m/s seen from the moving ego, query 1 = a detection with no earlier counterpart, query 2 below tau; token 1 = FALLBACK."""
    rng = np.random.default_rng(3)
    v = np.array([3.0, 1.0])
    ag = [(12.0, -4.0, v[0], v[1], 0)]
    det = scene(ag)
    zs = []
    for s in range(3):
        z = {"token": np.array(["a" * 16, "b" * 16]), "log": np.array(["L", "L"]), "fallback": np.array([0, 1], np.int8),
             "ego_true": np.stack([EGO, np.full((3, 3), np.nan)]).astype(np.float32)}
        z["presence_logit"] = np.full((n, q), -9.0, np.float32)
        z["cls_logits"] = np.zeros((n, q, 4), np.float32)
        z["box"] = rng.standard_normal((n, q, 4)).astype(np.float32) * 40
        z["yaw_vec"] = np.tile(np.array([0.0, 1.0], np.float32), (n, q, 1))
        z["vel"] = rng.standard_normal((n, q, 2)).astype(np.float32)
        z["fut"] = rng.standard_normal((n, q, 8, 3)).astype(np.float32)
        z["s_plan"] = rng.standard_normal((n, 64, 6)).astype(np.float32)
        z["props8"] = rng.standard_normal((n, 64, 8, 3)).astype(np.float32)
        z["k_ship"] = np.array([1, 2], np.int64)
        z["presence_logit"][0, 0] = 5.0
        z["box"][0, 0, :2] = det[s]["xy"][0]
        if s == 0:
            z["presence_logit"][0, 1] = 5.0                                           # an extra t0 detection, nothing earlier within the gate (box far away)
            z["box"][0, 1, :2] = [50.0, 50.0]
        z["presence_logit"][1, :3] = 5.0                                              # the fallback row has detections; they must stay untouched
        zs.append(z)
    z = zs[0]
    z["box"][0, 2, :2] = [20.0, 20.0]                                                 # below tau: presence -9 (kept at default)
    return zs
