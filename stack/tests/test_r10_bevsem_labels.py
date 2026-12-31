"""refcv10 R10-BEV: the NAVSIM BEV-semantic LABEL rasteriser and store -- known values, orientation, the devkit transcription, the store's refusals.

Needs numpy + cv2 (the rasteriser's own dependency): runs in the NAVSIM venv; SKIPPED where cv2 is absent (the trainer venv has none -- the trainer
never rasterises, it reads the store). The real-token devkit parity control is `tools/bevsem_devkit_parity.py` (needs the NAVSIM install).

Every claim carries its control: an orientation known value, a deliberate mutation that must go RED, and the devkit's own formulae TRANSCRIBED below
(`_devkit_*`, a verbatim copy of `transfuser_features.py` minus the nuPlan objects) so the equivalence is checked, not asserted.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import importlib.util

import numpy as np
import pytest

# MM 2026-12-05: a per-test skip, not a module-level importorskip. The latter raises Skipped AT IMPORT, which the lander's import check
# (and any collector that imports the module) reads as a failure. The effect is the same: every test skips where cv2 is absent.
pytestmark = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs cv2 (the rasteriser's own dependency; the NAVSIM venv)")
STACK = Path(__file__).resolve().parents[1]
if str(STACK) not in sys.path:
    sys.path.insert(0, str(STACK))

from tanitad.refs import refcv10_bevsem_labels as L  # noqa: E402


# ---- the devkit's builder, transcribed (transfuser_features.py `_compute_*` + `_coords_to_pixel`), config = NAVSIM_FRAME ---------------------------- #
def _devkit_pixel(coords, h=128, w=256, size=0.25):
    return ((coords / size) + np.array([[0, w / 2.0]])).astype(np.int32)


def _devkit_mask(geoms, kind, h=128, w=256):
    import cv2
    m = np.zeros((w, h), dtype=np.uint8)                       # `bev_semantic_frame[::-1]`
    for g in geoms:
        pts = _devkit_pixel(np.asarray(g, float).reshape((-1, 1, 2)), h, w)
        if kind == "linestring":
            cv2.polylines(m, [pts], isClosed=False, color=255, thickness=2)
        else:
            cv2.fillPoly(m, [pts], color=255)
    return np.rot90(m)[::-1] > 0


def _devkit_map(ops):
    out = np.zeros((128, 256), dtype=np.int64)
    for label in sorted(ops):
        kind, geoms = ops[label]
        out[_devkit_mask(geoms, kind)] = label
    return out.astype(np.uint8)


def _box(x, y, yaw, l, w):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
    return np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], 1)


def _scene_ops():
    road = np.array([[0, -6], [30, -6], [30, 6], [0, 6], [0, -6]], float)
    walk = np.array([[0, 6], [30, 6], [30, 9], [0, 9], [0, 6]], float)
    line = np.array([[0, 0], [10, 0.5], [25, 1.5]], float)
    return {1: ("polygon", [road]), 2: ("polygon", [walk]), 3: ("linestring", [line]),
            4: ("box", [_box(12.3, -3.2, 0.3, 1.0, 1.0)]), 5: ("box", [_box(20.0, 0.0, 0.1, 4.5, 2.0), _box(8.1, 4.0, -0.4, 4.0, 1.8)]),
            6: ("box", [_box(15.0, 2.0, 0.0, 0.6, 0.6)])}


def test_frames_and_class_table():
    assert L.NAVSIM_FRAME.shape == (128, 256) and L.PLANNER_FRAME.shape == (240, 128)
    assert L.CLASS_NAMES == ("background", "road", "walkway", "centerline", "static_object", "vehicle", "pedestrian") and L.N_CLASSES == 7
    assert sorted(L.CLASS_SPEC) == [1, 2, 3, 4, 5, 6]
    assert L.PLANNER_FRAME.covering_radius_m == pytest.approx(62.0967, abs=1e-3)


def test_KNOWN_VALUE_equals_the_devkit_transcription_at_the_navsim_frame_bit_for_bit():
    ops = _scene_ops()
    assert np.array_equal(L.rasterize(ops, L.NAVSIM_FRAME), _devkit_map(ops))


def test_KNOWN_VALUE_orientation_matches_BEVGrid_row_is_x_forward_col_is_y_left():
    """A 1 m box at x = 10 (forward), y = +5 (left): row = x / cell, col = (y + y_half) / cell, in the same convention as bev_raster.BEVGrid."""
    spec = L.PLANNER_FRAME
    a = L.rasterize({5: ("box", [_box(10.0, 5.0, 0.0, 1.0, 1.0)])}, spec)
    rows, cols = np.nonzero(a == 5)
    assert rows.min() >= 38 and rows.max() <= 42 and cols.min() >= 82 and cols.max() <= 86, (rows.min(), rows.max(), cols.min(), cols.max())
    assert (a == 5).sum() > 0
    b = L.rasterize({5: ("box", [_box(10.0, -5.0, 0.0, 1.0, 1.0)])}, spec)                # the mirrored box lands at the mirrored column
    cb = np.nonzero(b == 5)[1]
    assert cb.min() >= 42 and cb.max() <= 46 and not np.array_equal(a, b)
    # cell centres agree with BEVGrid's own centres
    from tanitad.data.bev_raster import BEVGrid, _cell_centers
    xc, yc = _cell_centers(BEVGrid(60.0, 16.0, 0.25))
    assert abs(xc[40] - 10.125) < 1e-9 and abs(yc[84] - 5.125) < 1e-9 and (xc.size, yc.size) == spec.shape


def test_later_classes_overwrite_earlier_ones():
    ops = {1: ("polygon", [np.array([[0, -5], [20, -5], [20, 5], [0, 5], [0, -5]], float)]), 5: ("box", [_box(10.0, 0.0, 0.0, 4.0, 2.0)]),
           6: ("box", [_box(10.0, 0.0, 0.0, 1.0, 1.0)])}
    a = L.rasterize(ops, L.PLANNER_FRAME)
    assert a[40, 64] == 6 and (a == 5).sum() > 0 and (a == 1).sum() > (a == 5).sum() and set(np.unique(a)) == {0, 1, 5, 6}


def test_RED_a_swapped_axis_rasteriser_fails_the_known_value():
    """Deliberate regression: transposing the frame (col = x) must break the orientation known value."""
    ops = _scene_ops()
    swapped = {k: (v[0], [g[:, ::-1] for g in v[1]]) for k, v in ops.items()}
    assert not np.array_equal(L.rasterize(swapped, L.NAVSIM_FRAME), _devkit_map(ops))


def test_empty_scene_is_all_background():
    assert not L.rasterize({}, L.PLANNER_FRAME).any()


# ---- the store ---------------------------------------------------------------------------------------------------------------------------------- #
def _store(tmp_path, n=3, spec=L.PLANNER_FRAME, now_row=9):
    w = L.StoreWriter(spec, now_row, meta={"source": {"test": True}})
    arrs = {}
    for i in range(n):
        ops = _scene_ops()
        ops[5] = ("box", [_box(10.0 + i, 0.0, 0.0, 4.0, 2.0)])
        a = L.rasterize(ops, spec)
        arrs[f"clip{i}"] = a
        w.add(f"clip{i}", now_row, a)
    info = w.write(tmp_path / "s.npz")
    return info, arrs


def test_store_roundtrip_is_bit_exact_and_md5_binds(tmp_path):
    info, arrs = _store(tmp_path)
    st = L.BevSemStore(info["path"], expect_md5=info["md5"])
    assert len(st) == 3 and st.now_row == 9 and st.spec == L.PLANNER_FRAME and st.meta["schema"] == L.SCHEMA
    for cid, a in arrs.items():
        assert np.array_equal(st.get(cid, 9), a) and st.has(cid, 9) and not st.has(cid, 8)
    assert st.get("nope", 9) is None
    with pytest.raises(SystemExit, match="md5"):
        L.BevSemStore(info["path"], expect_md5="0" * 32)


def test_store_refuses_duplicates_wrong_shapes_codes_and_schema(tmp_path):
    w = L.StoreWriter(L.PLANNER_FRAME, 9)
    w.add("a", 9, np.zeros(L.PLANNER_FRAME.shape, np.uint8))
    w.add("a", 9, np.zeros(L.PLANNER_FRAME.shape, np.uint8))
    with pytest.raises(ValueError, match="duplicate"):
        w.write(tmp_path / "d.npz")
    with pytest.raises(ValueError, match="frame"):
        L.StoreWriter(L.PLANNER_FRAME, 9).add("a", 9, np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="code"):
        L.StoreWriter(L.PLANNER_FRAME, 9).add("a", 9, np.full(L.PLANNER_FRAME.shape, 9, np.uint8))
    L.StoreWriter(L.PLANNER_FRAME, 9).add("a", 9, np.full(L.PLANNER_FRAME.shape, 255, np.uint8))          # 255 = ignore is legal
    bad = io.BytesIO()
    np.savez(bad, meta=np.frombuffer(b'{"schema": "other/1"}', np.uint8), clip_ids=np.array(["a"]), rows=np.array([9], np.int32),
             off=np.array([0, 0], np.int64), blob=np.zeros(0, np.uint8))
    (tmp_path / "bad.npz").write_bytes(bad.getvalue())
    with pytest.raises(SystemExit, match="schema"):
        L.BevSemStore(tmp_path / "bad.npz")


def test_store_size_on_a_realistic_scene_is_small(tmp_path):
    """The size estimate's synthetic arm (the REAL one is bevsem_devkit_parity.py on navtest tokens): roads, walkways, a centreline, 3 boxes."""
    info, _ = _store(tmp_path, n=50)
    per = info["payload_bytes"] / 50
    assert per < 2000, per                                              # raw 30,720 B/token -> a few hundred bytes on a synthetic scene
