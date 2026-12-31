"""refcv10 label builders (R10-BEV, P1 R10-WPS): `make_loader` must ask NAVSIM for a scene at EVERY frame.

NAVSIM's SceneFilter defaults frame_interval to num_frames (14), so a trainer token whose t0 is not at a 14-frame window start is silently
absent from the loader ("token not in the log"). MEASURED 2026-12-06 on the pod with the trainer's navtrain token table: 16 of 200 tokens
built at the default, 200 of 200 with frame_interval=1, and the 16 common tokens bit-identical. These tests stub the devkit (no NAVSIM
import needed) and check the kwargs that reach SceneFilter."""
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _stub_devkit(monkeypatch, with_frame_interval=True):
    got = {}

    if with_frame_interval:
        class SceneFilter:
            def __init__(self, num_history_frames=4, num_future_frames=10, frame_interval=None, has_route=True, log_names=None, tokens=None):
                got.update(num_history_frames=num_history_frames, num_future_frames=num_future_frames, frame_interval=frame_interval,
                           has_route=has_route, log_names=log_names, tokens=tokens)
    else:
        class SceneFilter:
            def __init__(self, num_history_frames=4, num_future_frames=10, has_route=True, log_names=None, tokens=None):
                got.update(num_history_frames=num_history_frames, tokens=tokens)

    class SensorConfig:
        @staticmethod
        def build_no_sensors():
            return "no-sensors"

    class SceneLoader:
        def __init__(self, data_path, original_sensor_path, scene_filter, sensor_config):
            got["loader_built"] = True

    pkg, common = types.ModuleType("navsim"), types.ModuleType("navsim.common")
    dc, dl = types.ModuleType("navsim.common.dataclasses"), types.ModuleType("navsim.common.dataloader")
    dc.SceneFilter, dc.SensorConfig, dl.SceneLoader = SceneFilter, SensorConfig, SceneLoader
    for name, mod in (("navsim", pkg), ("navsim.common", common), ("navsim.common.dataclasses", dc), ("navsim.common.dataloader", dl)):
        monkeypatch.setitem(sys.modules, name, mod)
    return got


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.syspath_prepend(str(SCRIPTS.parent))
    import build_r10_bev_labels as B
    return B


def test_make_loader_asks_for_a_scene_at_every_frame(builder, monkeypatch):
    got = _stub_devkit(monkeypatch)
    builder.make_loader("/logs", "/blobs", "log_a", ["t1", "t2"])
    assert got["loader_built"] is True
    assert got["frame_interval"] == 1, got
    assert got["tokens"] == ["t1", "t2"] and got["log_names"] == ["log_a"] and got["has_route"] is False


def test_make_loader_refuses_a_devkit_without_frame_interval(builder, monkeypatch):
    _stub_devkit(monkeypatch, with_frame_interval=False)
    with pytest.raises(SystemExit, match="frame_interval"):
        builder.make_loader("/logs", "/blobs", "log_a", ["t1"])


def test_wps_builder_uses_the_same_loader(builder):
    import build_r10_wps_labels as W
    assert W.make_loader is builder.make_loader
