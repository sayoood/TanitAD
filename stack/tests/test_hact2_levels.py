"""Tests of hact2_levels.py on synthetic logs and a synthetic map; no Thor files.

Needs: the reused label modules next to hact2_levels.py (or in $HACT2_RULES), ``tanitad`` importable, numpy, scipy, shapely.
"""
import importlib.util
import math
import os
import pickle
import sys
import types

import numpy as np
import pytest

HAVE = {m: importlib.util.find_spec(m) is not None for m in ("scipy", "shapely")}
needs_map = pytest.mark.skipif(not HAVE["shapely"], reason="the labels are built with the label python, which has shapely; the training one does not")


class Pchip:
    """scipy's PchipInterpolator by hand, for the training python, which has no scipy (``test_the_stand_in_is_scipys`` holds it against the real one)."""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        h, m = np.diff(self.x), np.diff(self.y) / np.diff(self.x)
        d = np.zeros(len(self.x))
        if len(h) == 1:
            d[:] = m[0]
        else:
            w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
            same = np.sign(m[1:]) * np.sign(m[:-1]) > 0
            d[1:-1][same] = ((w1 + w2)[same]) / (w1[same] / m[:-1][same] + w2[same] / m[1:][same])

            def edge(h0, h1, m0, m1):
                e = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
                return 0.0 if np.sign(e) != np.sign(m0) else 3 * m0 if np.sign(m0) != np.sign(m1) and abs(e) > 3 * abs(m0) else e
            d[0], d[-1] = edge(h[0], h[1], m[0], m[1]), edge(h[-1], h[-2], m[-1], m[-2])
        self.h, self.d = h, d

    def __call__(self, t):
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, len(self.h) - 1)
        h, u = self.h[k], (t - self.x[k]) / self.h[k]
        return (2 * u ** 3 - 3 * u ** 2 + 1) * self.y[k] + (u ** 3 - 2 * u ** 2 + u) * h * self.d[k] + (3 * u ** 2 - 2 * u ** 3) * self.y[k + 1] + (u ** 3 - u ** 2) * h * self.d[k + 1]


@pytest.fixture(autouse=True)
def a_pchip(monkeypatch):
    if not HAVE["scipy"]:
        for name, m in (("scipy", types.ModuleType("scipy")), ("scipy.interpolate", types.SimpleNamespace(PchipInterpolator=Pchip))):
            monkeypatch.setitem(sys.modules, name, m)

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(HERE, "..", "scripts")):
    if os.path.exists(os.path.join(d, "hact2_levels.py")):
        sys.path.insert(0, d)
        break
import hact2_levels as H  # noqa: E402

H.rules(os.environ.get("HACT2_RULES", H.HERE))

T0 = 20          # frame of NOW: 10 s after the log starts


def frames_of(x, y, yaw, v, start_us=1_000_000_000, lights=(), route=(100,), name="t"):
    out = []
    for i in range(len(x)):
        out.append(dict(token=f"{name}{i}", timestamp=start_us + i * 500_000, ego2global_translation=np.array([x[i], y[i], 0.0]),
                        ego2global_rotation=np.array([math.cos(yaw[i] / 2), 0, 0, math.sin(yaw[i] / 2)]),
                        ego_dynamic_state=[float(v[i]), 0.0, 0.0, 0.0], traffic_lights=list(lights), roadblock_ids=[str(r) for r in route],
                        map_location="synth", anns=dict(gt_boxes=np.zeros((0, 7)), gt_names=np.zeros(0, str))))
    return out


def straight(n=100, v=10.0, y=None):
    x = v * 0.5 * np.arange(n)
    y = np.zeros(n) if y is None else y
    yaw = np.arctan2(np.gradient(y), np.gradient(x))
    return x, y, yaw, np.full(n, v)


def drive(vs, turn=None):
    """Speeds at 2 Hz; ``turn`` = (first frame, last frame, degrees)."""
    n = len(vs)
    yaw = np.zeros(n)
    if turn:
        yaw = np.radians(turn[2]) * np.clip((np.arange(n) - turn[0]) / (turn[1] - turn[0]), 0, 1)
    step = 0.5 * 0.5 * (vs[1:] + vs[:-1])
    mid = 0.5 * (yaw[1:] + yaw[:-1])
    x = np.concatenate([[0], np.cumsum(step * np.cos(mid))])
    y = np.concatenate([[0], np.cumsum(step * np.sin(mid))])
    return x, y, yaw, vs


def two_lanes(junction=None, second_block=100, connectors=None):
    """Lane 1 centred on y = 0, lane 2 on y = +3.5 (left), lane 3 on y = -3.5."""
    from shapely.geometry import box
    line = lambda y: np.array([[-50.0, y], [1000.0, y]])
    lanes = {1: (box(-50, -1.75, 1000, 1.75), 100, line(0.0)), 2: (box(-50, 1.75, 1000, 5.25), second_block, line(3.5)),
             3: (box(-50, -5.25, 1000, -1.75), second_block, line(-3.5))}
    return H.CityMap(lanes, connectors or {}, [junction] if junction is not None else [])


def lateral(t_start, width, n=100, v=10.0):
    """Straight drive that moves ``width`` m sideways over 3 s from ``t_start`` s after NOW."""
    t = 0.5 * (np.arange(n) - T0)
    u = np.clip((t - t_start) / 3.0, 0, 1)
    return straight(n, v, width * u * u * (3 - 2 * u))


def one(frames, city=None, token=f"t{T0}"):
    return H.scene(H.Rec(frames), token, city)


@pytest.mark.skipif(not HAVE["scipy"], reason="nothing to hold it against")
def test_the_stand_in_is_scipys():
    from scipy.interpolate import PchipInterpolator
    g = np.random.default_rng(0)
    for n in (2, 3, 4, 40):
        for _ in range(20):
            x, y = np.cumsum(g.uniform(0.2, 1.5, n)), np.round(g.normal(size=n), 1)
            t = np.linspace(x[0], x[-1], 301)
            assert np.abs(PchipInterpolator(x, y)(t) - Pchip(x, y)(t)).max() < 1e-12


def test_dense_hits_the_2hz_places_and_keeps_speed():
    ts = 0.5 * np.arange(20)
    w = 0.2
    x, y = 10 / w * np.sin(w * ts), 10 / w * (1 - np.cos(w * ts))
    t, X, Y, yaw, v, rev = H.dense(ts, x, y, w * ts, np.full(20, 10.0), np.zeros(20))
    assert len(t) == 96 and np.allclose(np.diff(t), 0.1)
    assert np.abs(X[::5] - x).max() < 1e-9 and np.abs(Y[::5] - y).max() < 1e-9
    assert np.abs(X - 10 / w * np.sin(w * t)).max() < 1e-3
    assert np.abs(np.hypot(np.diff(X), np.diff(Y)) / 0.1 - 10).max() < 0.01
    assert np.abs(np.diff(yaw) / 0.1 - w).max() < 1e-6 and rev.sum() == 0


def test_dense_leaves_a_gap_over_1s_empty():
    ts = np.array([0.0, 0.5, 2.5, 3.0])
    t = H.dense(ts, ts * 10, ts * 0, ts * 0, np.full(4, 10.0), np.zeros(4))[0]
    assert np.diff(t).max() == pytest.approx(2.0) and not ((t > 0.5 + 1e-9) & (t < 2.5 - 1e-9)).any()


def test_far_places_and_unknown_past_the_end():
    o, info = one(frames_of(*straight(n=T0 + 45)))          # 22 s after NOW
    assert o["far_ok"].tolist() == [True, True, True, False]
    assert o["far_xy"][:3, 0].tolist() == pytest.approx([100, 150, 200]) and np.isnan(o["far_xy"][3]).all()
    assert o["far_v"][0] == pytest.approx(10) and info["ok8"].all() and info["xy8"][-1, 0] == pytest.approx(80)


def test_next_stop():
    v = np.interp(np.arange(100) * 0.5, [0, 20, 25, 50], [10, 10, 0, 0])          # at rest from 15 s after NOW
    o, _ = one(frames_of(*drive(v)))
    assert o["next_id"] == 3 and 13.5 < o["next_t"] <= 15.2 and 110 < o["next_m"] < 130


@pytest.mark.parametrize("deg,want", [(90, 1), (-90, 2)])
def test_next_turn(deg, want):
    o, _ = one(frames_of(*drive(np.full(100, 6.0), turn=(T0 + 24, T0 + 36, deg))))      # 12 .. 18 s after NOW
    assert o["next_id"] == want and 11.5 < o["next_t"] < 13.0 and o["next_m"] == pytest.approx(6 * o["next_t"], abs=2)
    assert o["lat"] == 0


@pytest.mark.parametrize("deg,want", [(90, 1), (-90, 2)])
def test_tactical_turn(deg, want):
    o, _ = one(frames_of(*drive(np.full(100, 6.0), turn=(T0 + 5, T0 + 13, deg))))       # 2.5 .. 6.5 s
    assert o["lat"] == want


def test_next_follow_needs_the_whole_band():
    assert one(frames_of(*straight()))[0]["next_id"] == 0
    assert one(frames_of(*straight(n=T0 + 40)))[0]["next_id"] == -1


@pytest.mark.parametrize("width,want", [(3.5, 3), (-3.5, 4)])
@needs_map
def test_lane_change_side(width, want):
    o, info = one(frames_of(*lateral(2.0, width)), two_lanes())
    assert o["lat"] == want and o["lat_lc"] and 2.0 <= info["lc"][1] <= 6.0
    assert abs(info["lc"][2][1]) == pytest.approx(1.75, abs=0.2)


@needs_map
def test_lane_change_outside_the_band_or_block_or_in_a_junction_is_none():
    from shapely.geometry import box
    assert one(frames_of(*lateral(-1.5, 3.5)), two_lanes())[0]["lat"] == 0           # crosses before 2 s
    assert one(frames_of(*lateral(7.0, 3.5)), two_lanes())[0]["lat"] == 0            # after 6 s
    assert one(frames_of(*lateral(2.0, 3.5)), two_lanes(second_block=200))[0]["lat"] == 0
    assert one(frames_of(*lateral(2.0, 3.5)), two_lanes(junction=box(0, -20, 1000, 20)))[0]["lat"] == 0


@needs_map
def test_lane_edge_jitter_is_no_change():
    t = 0.5 * (np.arange(100) - T0)
    y = np.where((t > 2) & (t < 5), 1.9, 1.6)
    assert one(frames_of(*straight(y=y)), two_lanes())[0]["lat"] == 0


def lights_map(signal=True):
    """One connector of roadblock 7 starting 30 m ahead of NOW (NOW is at x = 100) along the lane."""
    return two_lanes(connectors={55: (7, signal, np.array([[130.0, 0.0], [150.0, 0.0]]))})


@needs_map
@pytest.mark.parametrize("lights,route,want,m", [([(55, True)], (100, 7), 1, 30.0), ([(55, False)], (100, 7), 2, 30.0),
                                                 ([(55, True)], (100,), 0, None), ([], (100, 7), -1, None)])
def test_light(lights, route, want, m):
    o, _ = one(frames_of(*straight(), lights=lights, route=route), lights_map())
    assert o["light"] == want
    assert (o["light_m"] == pytest.approx(m, abs=0.2)) if m else np.isnan(o["light_m"])


@needs_map
def test_light_ahead_of_a_car_that_stops_before_it():
    v = np.interp(np.arange(100) * 0.5, [0, 10, 14, 50], [10, 10, 0, 0])             # at rest about 20 m after NOW
    o, _ = one(frames_of(*drive(v), lights=[(55, True)], route=(100, 7)), lights_map())
    assert o["light"] == 1 and o["light_m"] == pytest.approx(30, abs=0.5)


def write(tmp_path, name, frames):
    with open(tmp_path / f"{name}.pkl", "wb") as f:
        pickle.dump(frames, f)


@needs_map
def test_build_chains_stretches_and_keeps_the_pack_order(tmp_path):
    x, y, yaw, v = straight(n=120)
    all_ = frames_of(x, y, yaw, v)
    logs = tmp_path / "logs"
    logs.mkdir()
    a, b, c = "2021.01.01.00.00.00_veh-01_00001_00002", "2021.01.01.00.00.00_veh-01_00002_00003", "2021.01.01.00.00.00_veh-01_00003_00004"
    write(logs, a, all_[:40])
    write(logs, b, all_[40:70])
    write(logs, c, [dict(f, timestamp=f["timestamp"] + 5_000_000) for f in all_[70:]])      # 5 s later: does not follow
    np.savez(tmp_path / "pack.npz", token=np.array(["t30", "sim-1", f"t{T0}"]), log=np.array([a, "nowhere-000", a]))
    rep = H.build(str(tmp_path / "pack.npz"), str(logs), None, str(tmp_path / "lev.npz"), workers=1, city_maps={"synth": two_lanes()})
    z = np.load(tmp_path / "lev.npz")
    assert z["token"].tolist() == ["t30", "sim-1", f"t{T0}"] and rep["scenes_without_log"] == 1
    assert z["far_ok"][2].tolist() == [True, True, True, False]        # NOW = 10 s; the chain ends at 34.5 s
    assert z["far_xy"][2, 2, 0] == pytest.approx(200)
    assert not z["far_ok"][1].any() and z["next_id"][1] == -1 and z["lat"][1] == -1 and z["lon"][1] == -1 and z["light"][1] == -1
    assert not z["lat_lc"][1] and z["lat_lc"][2]
    assert z["lon_names"].tolist() == ["HOLD", "CREEP", "STOP", "FOLLOW", "DECELERATE", "ACCELERATE", "KEEP"]
    assert z["lon"][2] == 6 and z["lat"][2] == 0


@needs_map
def test_a_lane_only_just_entered_is_not_left_by_a_change():
    from shapely.geometry import box
    line = lambda y: np.array([[-50.0, y], [1000.0, y]])
    city = two_lanes()
    lanes = dict(city.lanes)
    lanes[1] = (box(125, -1.75, 1000, 1.75), 100, line(0.0))          # lane 1 begins 25 m (2.5 s) after NOW: a junction before it
    lanes[2] = (box(125, 1.75, 1000, 5.25), 100, line(3.5))
    assert one(frames_of(*lateral(1.5, 3.5)), H.CityMap(lanes, {}, []))[0]["lat"] == 0


@needs_map
def test_light_of_a_standing_car_whose_place_jitters():
    x, y, yaw, v = straight(v=0.0)
    x = 100 + 0.03 * np.sin(np.arange(100) * 2.1)
    y = 0.03 * np.cos(np.arange(100) * 1.7)
    o, _ = one(frames_of(x, y, yaw * 0, v, lights=[(55, True)], route=(100, 7)), lights_map())
    assert o["light"] == 1 and o["light_m"] == pytest.approx(30, abs=0.5)
