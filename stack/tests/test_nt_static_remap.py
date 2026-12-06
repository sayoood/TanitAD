"""refcv10 P5 part 1: ``tanitad.data.nt_static_remap`` -- default byte-identical to the existing E3 map, opt-in adds ONE static category,
and four deliberate-regression (mutation) arms that must make the contract check FAIL.

The reference below is a VERBATIM copy of ``nt_labels.lead_agents_of_frame`` (kit 2026-10-21 nt-decide, ``nt_labels.py:73-96``) with
``C.CLASS_MAP`` inlined from ``nt_common.py:60``: the kit is not under ``stack/``, so the pin lives here.
"""
import json
import math
from collections import Counter

import numpy as np
import pytest

from tanitad.data import nt_static_remap as M

REF_CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}      # nt_common.py:60


def _ref_is_ego(cx, cy):                                  # join_label_hygiene.is_ego_footprint: x in (-1, 4), |y| < 1
    return bool((cx > -1.0) and (cx < 4.0) and (abs(cy) < 1.0))


def _ref_lead_agents_of_frame(frame, is_ego, census):
    an = frame.get("anns")
    if an is None:
        census["lead_frame_no_anns"] += 1
        return None
    boxes = np.asarray(an.get("gt_boxes", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7)
    names = [str(x) for x in an.get("gt_names", [])]
    if len(boxes) != len(names):
        census["lead_frame_len_mismatch"] += 1
        return None
    out = []
    for b, nm in zip(boxes, names):
        cls = REF_CLASS_MAP.get(nm)
        if cls is None:
            continue
        cx, cy, cz, l, w, h, yaw = (float(v) for v in b)
        if not all(math.isfinite(v) for v in (cx, cy, cz, l, w, h, yaw)) or is_ego(cx, cy):
            continue
        out.append({"cx": round(cx, 4), "cy": round(cy, 4), "l": round(l, 3), "cls": cls})
    return out


def _box(x, y, l=4.5):
    return [x, y, 0.0, l, 2.0, 1.6, 0.1]


def _fixtures():
    names = ["vehicle", "traffic_cone", "pedestrian", "barrier", "czone_sign", "generic_object", "bicycle", "vehicle", "traffic_cone", "barrier"]
    boxes = [_box(12.34567, 1.1), _box(8.0, -0.5, 0.4), _box(20.0, 3.0, 0.6), _box(15.0, 2.5, 1.2), _box(25.0, -6.0, 0.8),
             _box(9.0, 4.0, 1.0), _box(30.0, 0.2, 1.8), _box(1.0, 0.0), _box(float("nan"), 3.0, 0.4), _box(2.0, 0.5, 1.0)]    # 8th + 10th in the ego footprint, 9th non-finite
    fx = [{"anns": {"gt_boxes": boxes, "gt_names": names}},
          {"anns": {"gt_boxes": [], "gt_names": []}},
          {"anns": {"gt_boxes": [_box(5, 5)], "gt_names": []}},          # length mismatch
          {"token": "x"},                                                  # no anns
          {"anns": {"gt_boxes": [_box(7, 1.5, 0.5)] * 3, "gt_names": ["traffic_cone"] * 3}}]
    return fx


def _check_contract(mod):
    """The contract the mutations must break. Raises AssertionError."""
    assert list(mod.class_map().items()) == list(REF_CLASS_MAP.items())                 # default map: values AND order
    assert json.dumps(mod.class_map(False)) == json.dumps(REF_CLASS_MAP)                # byte-identical serialisation
    for nm in mod.STATIC_CLASSES:
        assert mod.remap_class(nm) is None                                              # default drops every static class
        assert mod.remap_class(nm, include_static=True) == "static_obstacle"            # opt-in: ONE separate category
        assert mod.remap_class(nm, True) not in set(REF_CLASS_MAP.values())             # never merged into an agent class
    for fx in _fixtures():
        c_ref, c_new = Counter(), Counter()
        assert _ref_lead_agents_of_frame(fx, _ref_is_ego, c_ref) == mod.frame_objects(fx, _ref_is_ego, c_new)     # default == existing
        assert {k: v for k, v in c_new.items() if k != "static_kept"} == dict(c_ref)
    fx = _fixtures()[0]
    on = mod.frame_objects(fx, _ref_is_ego, Counter(), include_static=True)
    off = mod.frame_objects(fx, _ref_is_ego, Counter())
    assert [o for o in on if o["cls"] != "static_obstacle"] == off                      # opt-in only ADDS rows
    assert sorted((o["cx"], o["cy"]) for o in on if o["cls"] == "static_obstacle") == [(8.0, -0.5), (9.0, 4.0), (15.0, 2.5), (25.0, -6.0)]


def test_contract_holds_on_the_real_module():
    _check_contract(M)


def test_default_output_unchanged_on_fixtures_explicit():
    for fx in _fixtures():
        c = Counter()
        got = M.frame_objects(fx, _ref_is_ego, c)
        want = _ref_lead_agents_of_frame(fx, _ref_is_ego, Counter())
        assert got == want
        assert json.dumps(got) == json.dumps(want)                                      # byte-identical, not only equal
        assert "static_kept" not in c


def test_optin_counts_and_census():
    fx = _fixtures()[0]
    c = Counter()
    on = M.frame_objects(fx, _ref_is_ego, c, include_static=True)
    assert c["static_kept"] == 4 == sum(o["cls"] == "static_obstacle" for o in on)      # 10 anns: 2 ego-footprint, 1 non-finite dropped
    assert len(on) == len(M.frame_objects(fx, _ref_is_ego, Counter())) + 4
    c2 = Counter()
    assert M.frame_objects(_fixtures()[4], _ref_is_ego, c2, True)[0]["cls"] == "static_obstacle" and c2["static_kept"] == 3


def test_class_sets_and_cross_pins():
    from tanitad.data import bev_raster
    from tanitad.refs import refcv10_wps_labels as WL
    assert set(M.STATIC_CLASSES) == {"generic_object", "traffic_cone", "barrier", "czone_sign"}      # nt_common.IGNORED_CLASSES
    assert set(M.ALL_OPENSCENE_CLASSES) == set(WL.AGENT_CLASSES) and len(M.ALL_OPENSCENE_CLASSES) == 7  # the R10-WPS store keeps all 7
    assert not (set(M.STATIC_CLASSES) & set(M.DEFAULT_CLASS_MAP))
    assert M.STATIC_CLS not in bev_raster.ALL_CLASSES and M.STATIC_CLS not in M.DEFAULT_CLASS_MAP.values()
    assert M.class_map() is not M.DEFAULT_CLASS_MAP                                      # a copy: callers cannot mutate the pin
    m = M.class_map(); m["x"] = "y"
    assert "x" not in M.class_map()


# ---------------------------------------------------------------------------------------------------------------- mutation arms (must go RED)
def test_mutation_remap_ignored(monkeypatch):
    """include_static is accepted and ignored: the opt-in does nothing."""
    monkeypatch.setattr(M, "class_map", lambda include_static=False: dict(M.DEFAULT_CLASS_MAP))
    with pytest.raises(AssertionError):
        _check_contract(M)


def test_mutation_class_dropped(monkeypatch):
    """the opt-in forgets one static class (barrier)."""
    def cm(include_static=False):
        m = dict(M.DEFAULT_CLASS_MAP)
        if include_static:
            m.update({n: M.STATIC_CLS for n in M.STATIC_CLASSES if n != "barrier"})
        return m
    monkeypatch.setattr(M, "class_map", cm)
    with pytest.raises(AssertionError):
        _check_contract(M)


def test_mutation_default_changed(monkeypatch):
    """the DEFAULT map now keeps traffic cones: the existing labels silently change."""
    monkeypatch.setattr(M, "DEFAULT_CLASS_MAP", dict(M.DEFAULT_CLASS_MAP, traffic_cone="static_obstacle"))
    with pytest.raises(AssertionError):
        _check_contract(M)


def test_mutation_default_flag_flipped(monkeypatch):
    """the default of include_static flips to True (a wired flag whose default silently enables it)."""
    real = M.class_map
    monkeypatch.setattr(M, "class_map", lambda include_static=True: real(include_static))
    with pytest.raises(AssertionError):
        _check_contract(M)


def test_mutation_static_merged_into_agent_class(monkeypatch):
    """statics are folded into 'automobile' instead of a separate category."""
    def cm(include_static=False):
        m = dict(M.DEFAULT_CLASS_MAP)
        if include_static:
            m.update({n: "automobile" for n in M.STATIC_CLASSES})
        return m
    monkeypatch.setattr(M, "class_map", cm)
    with pytest.raises(AssertionError):
        _check_contract(M)
