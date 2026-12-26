"""refcv10 R10-WPS `drv` = PDM's own drivable-area test (`drv_def` pdm_dac_cellcentre/2, 2026-12-06). numpy only (shapely cross-checks run where shapely exists: the pod).

What is pinned, and the deliberate-regression arm of each (`scripts/r10_wps_mutations.py`, names `drv_*`, each must turn this file RED):
  1. the layer set is ROADBLOCK / INTERSECTION / CARPARK_AREA and a ROADBLOCK_CONNECTOR polygon is NEVER drivable      -> `drv_layers_add_connector`
  2. the predicate is the cell CENTRE (a square that only overlaps a polygon is not drivable; no fillPoly fattening)   -> `drv_predicate_any_corner`
  3. holes are respected (PDM's `contains` excludes a hole)                                                          -> `drv_holes_ignored`
  4. the store carries `drv_def` and the reader refuses a store without it, md5 notwithstanding                       -> `drv_reader_check_off`
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_r10_wps_labels as B  # noqa: E402
from tanitad.refs import refcv10_wps_labels as L  # noqa: E402

POSE = (-123456.0, 654321.0, 0.7)       # a rotated, far-from-origin rear-axle pose: every polygon below is built in EGO metres and moved to the global frame


class _Ring:
    def __init__(self, c):
        self.coords = np.asarray(c, float)


class _Poly:
    def __init__(self, ext, holes=()):
        self.exterior, self.interiors = _Ring(ext), [_Ring(h) for h in holes]


class _Obj:
    def __init__(self, ext, holes=()):
        self.polygon = _Poly(ext, holes)


def _glob(pts, pose=POSE):
    """ego-frame points (N, 2) -> global frame (the inverse of the label's own ego transform)."""
    p = np.asarray(pts, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * p[:, 0] - s * p[:, 1], pose[1] + s * p[:, 0] + c * p[:, 1]], 1)


def _rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _objs(**layers):
    names = ("ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA", "LANE", "LANE_CONNECTOR")
    return {n: [_Obj(*(_glob(a[0]), [_glob(h) for h in a[1]]) if isinstance(a, tuple) else (_glob(a),)) for a in layers.get(n, [])] for n in names}


def _drv(**layers):
    return B.drivable_from_objects(_objs(**layers), list(L.DRIVABLE_LAYERS), POSE)[0]


def test_layer_set_is_pdms_and_excludes_the_connector_polygon():
    assert tuple(L.DRIVABLE_LAYERS) == ("ROADBLOCK", "INTERSECTION", "CARPARK_AREA")
    assert L.DRV_DEF == "pdm_dac_cellcentre/2"


def test_known_value_a_cell_aligned_rectangle_is_exact_no_edge_fattening():
    a = _drv(ROADBLOCK=[_rect(0, 20, -4, 4)])                 # edges on cell edges, centres 0.125 away: exactly 80 x 32 cells, not one more
    assert a.shape == L.FRAME.shape and a.dtype == bool
    assert int(a.sum()) == 80 * 32
    assert a[:80, 48:80].all() and not a[80:].any() and not a[:, :48].any() and not a[:, 80:].any()


def test_a_cell_whose_centre_is_outside_but_whose_square_overlaps_is_not_drivable():
    a = _drv(ROADBLOCK=[_rect(0, 10.1, -4.1, 4.1)])            # x edge 10.1 lies inside cell i=40 (10.0..10.25, centre 10.125); y edge -4.1 inside j=47 (-4.25..-4.0, centre -4.125)
    assert a[39, 64] and not a[40, 64]
    assert a[20, 48] and not a[20, 47]                         # y = -4.0..-3.75 (centre -3.875) in, the cell straddling -4.1 out
    assert int(a.sum()) == 40 * 32                              # x 0..10.0 -> 40 cells, y -4.0..4.0 -> 32 cells; the overlapped boundary cells all out


def test_a_roadblock_connector_polygon_extending_beyond_its_lane_connectors_is_not_drivable():
    road = _rect(0, 30, -2, 2)
    conn = _rect(0, 30, -8, 8)                                  # the connector's own polygon is wider than the lane(s) that make it up
    lane_conn = _rect(0, 30, -2, 2)
    a = _drv(ROADBLOCK=[road], ROADBLOCK_CONNECTOR=[conn], LANE_CONNECTOR=[lane_conn])
    assert int(a.sum()) == 120 * 16                             # only the ROADBLOCK
    assert not a[10, 64 + 20] and not a[10, 64 - 20]            # |y| = 5 m: inside the connector polygon only
    only_conn = _drv(ROADBLOCK_CONNECTOR=[conn], LANE_CONNECTOR=[lane_conn])
    assert int(only_conn.sum()) == 0                            # a connector alone (and its lane connectors) is off-road for DAC


def test_intersection_and_carpark_are_drivable_and_a_hole_is_not():
    ring = _rect(5, 25, -10, 10)
    hole = _rect(10, 15, -2, 2)[::-1]
    a = _drv(ROADBLOCK=[(ring, [hole])], INTERSECTION=[_rect(40, 45, 0, 5)], CARPARK_AREA=[_rect(50, 52, -3, -1)])
    assert int(a.sum()) == (80 * 80 - 20 * 16) + 20 * 20 + 8 * 8
    assert not a[50, 64] and a[30, 64] and a[170, 64 + 10] and a[205, 64 - 8]
    assert not np.any(a[40:60, 56:72])                          # the hole (x 10..15 -> cells 40..59, y -2..2 -> cells 56..71)


def test_point_in_polygon_matches_a_concave_polygon_by_hand():
    ell = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4), (0, 0)]                      # an L
    pts = np.array([[0.5, 0.5], [3.0, 0.5], [0.5, 3.0], [2.0, 2.0], [3.5, 3.5], [-0.1, 0.5], [4.2, 0.5]])
    assert L.points_in_polygon(pts[:, 0], pts[:, 1], ell).tolist() == [True, True, True, False, False, False, False]


def test_pose_rotation_and_translation_are_applied_in_the_right_sense():
    ego = _rect(10, 30, 0, 6)                                   # ahead and to the LEFT of the ego (y left)
    a = B.drivable_from_objects(_objs(ROADBLOCK=[ego]), list(L.DRIVABLE_LAYERS), POSE)[0]
    assert a[100, 64 + 12] and not a[100, 64 - 12]              # y = +3 m drivable, y = -3 m not
    b = B.drivable_from_objects(_objs(ROADBLOCK=[ego]), list(L.DRIVABLE_LAYERS), (POSE[0], POSE[1], POSE[2] + math.pi))[0]
    assert int(b.sum()) == 0                                    # a pose turned round sees nothing ahead


def test_against_shapely_contains_on_random_polygons_and_cells():
    shapely = pytest.importorskip("shapely")
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(5, 40))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        r = rng.uniform(3, 20, n)
        ext = np.stack([25 + r * np.cos(ang), r * np.sin(ang)], 1)
        ext = np.concatenate([ext, ext[:1]])
        poly = shapely.Polygon(_glob(ext))
        if not poly.is_valid:
            continue
        got = L.drivable_mask([(np.asarray(poly.exterior.coords), [])], POSE)
        xc, yc = (np.arange(240) + 0.5) * 0.25, -16 + (np.arange(128) + 0.5) * 0.25
        ex, ey = np.meshgrid(xc, yc, indexing="ij")
        g = _glob(np.stack([ex.reshape(-1), ey.reshape(-1)], 1))
        want = shapely.contains_xy(poly, g[:, 0], g[:, 1]).reshape(240, 128)
        assert int((got != want).sum()) <= 1, int((got != want).sum())        # equal but for a centre within rounding of an edge


def test_store_carries_drv_def_and_the_reader_refuses_a_store_without_it_even_with_the_right_md5(tmp_path):
    drv = [_drv(ROADBLOCK=[_rect(0, 20, -4, 4)])] * 2
    fr = [(np.array([[10.0, 0.0, 0.0, 4.0, 2.0]], np.float32), np.array([0], np.uint8))] + [(np.zeros((0, 5), np.float32), np.zeros(0, np.uint8))] * 7
    st = L.write_store(tmp_path / "new.zip", ["t0", "t1"], ["c0", "c1"], drv, [fr, fr], {"now_row": 9})
    s = L.WpsStore(st["path"], st["md5"])
    assert s.meta["drv_def"] == L.DRV_DEF
    assert int(s.drivable("c0").sum()) == 80 * 32
    old = pytest.MonkeyPatch()
    try:
        old.setattr(L, "DRV_DEF", "pdm_dac_cellcentre/OLD")                  # a store written under another definition (the real /1 store has no drv_def at all)
        st2 = L.write_store(tmp_path / "old.zip", ["t0", "t1"], ["c0", "c1"], drv, [fr, fr], {"now_row": 9})
    finally:
        old.undo()
    with pytest.raises(SystemExit, match="drivable definition"):
        L.WpsStore(st2["path"], st2["md5"])                                  # md5 is right; the definition is not
