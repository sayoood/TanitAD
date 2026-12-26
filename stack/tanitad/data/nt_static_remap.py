"""nt_static_remap -- refcv10 P5 part 1: the OPT-IN remap that lets NAVSIM static obstacles count as a SEPARATE category.

What exists today (E3 class map, ``nt_common.py:60-61`` and its two readers ``nt_labels.lead_agents_of_frame`` (``nt_labels.py:92``)
and ``nt_joins.agents_of_frame`` (``nt_joins.py:139``), both on the 2026-10-21 nt-decide trainer kit):

    CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}      # every other OpenScene class is DROPPED
    IGNORED_CLASSES = ("generic_object", "traffic_cone", "barrier", "czone_sign")

What this module adds, and ONLY when the caller passes ``include_static=True``:

    czone_sign, barrier, traffic_cone, generic_object  ->  "static_obstacle"   (one category, NOT merged into the three agent classes)

DEFAULT (``include_static=False``) IS BYTE-IDENTICAL to the existing map: ``class_map()`` returns the existing three-entry dict, ``remap_class``
returns ``None`` for the four static names exactly as ``CLASS_MAP.get`` does. The module is pure python (no numpy, no torch) and is NOT imported
by any trainer or label builder yet: P5 part 1 builds and tests it, wiring is part 2 (``P5_DESIGN.md``).

The category string "static_obstacle" is deliberately NOT a member of ``bev_raster.ALL_CLASSES`` (the 10-class PhysicalAI enum, all dynamic): a
consumer that enumerates that tuple must get an explicit new slot, never a silent merge into ``protruding_object`` (design note in P5_DESIGN.md).
"""
from __future__ import annotations

import math
from collections import Counter

#: the existing E3 map, copied VERBATIM from ``nt_common.py:60`` (pinned by tests/test_nt_static_remap.py, value and key order)
DEFAULT_CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}
#: ``nt_common.py:61``
IGNORED_CLASSES = ("generic_object", "traffic_cone", "barrier", "czone_sign")
#: NAVSIM / nuPlan ``STATIC_OBJECT_TYPES`` (nuplan-devkit ``tracked_objects_types.py:60-65``) by OpenScene ``gt_names`` spelling
STATIC_CLASSES = ("czone_sign", "barrier", "traffic_cone", "generic_object")
STATIC_CLS = "static_obstacle"
#: all seven OpenScene annotation classes (``navsim_scenario_utils.tracked_object_types`` minus ``ego``)
ALL_OPENSCENE_CLASSES = ("vehicle", "pedestrian", "bicycle") + STATIC_CLASSES


def class_map(include_static: bool = False) -> dict:
    """The OpenScene ``gt_names`` -> label-class map. ``include_static=False`` returns a COPY of the existing E3 map."""
    m = dict(DEFAULT_CLASS_MAP)
    if include_static:
        for n in STATIC_CLASSES:
            m[n] = STATIC_CLS
    return m


def remap_class(name: str, include_static: bool = False):
    """``class_map(include_static).get(name)``: ``None`` = the class is dropped."""
    return class_map(include_static).get(str(name))


def remap_names(names, include_static: bool = False) -> list:
    """Per-annotation mapped class (``None`` = dropped), in source order."""
    m = class_map(include_static)
    return [m.get(str(n)) for n in names]


def frame_objects(frame: dict, is_ego, census: Counter, include_static: bool = False) -> list | None:
    """The reading of one OpenScene frame's ``anns`` that ``nt_labels.lead_agents_of_frame`` performs, with the class map selectable.

    ``include_static=False`` reproduces that function's output exactly (dicts ``{cx, cy, l, cls}``, rounded 4 / 4 / 3, same census keys, ``None`` =
    no data). ``is_ego(cx, cy)`` is ``join_label_hygiene.is_ego_footprint``. With ``include_static=True`` the four static classes come out as
    ``cls == "static_obstacle"`` rows and are counted under ``census["static_kept"]``.
    """
    an = frame.get("anns")
    if an is None:
        census["lead_frame_no_anns"] += 1
        return None
    names = [str(x) for x in an.get("gt_names", [])]
    boxes = [list(b) for b in an.get("gt_boxes", [])]
    if len(boxes) != len(names):
        census["lead_frame_len_mismatch"] += 1
        return None
    m = class_map(include_static)
    out = []
    for b, nm in zip(boxes, names):
        cls = m.get(nm)
        if cls is None:
            continue
        cx, cy, cz, l, w, h, yaw = (float(v) for v in b)
        if not all(math.isfinite(v) for v in (cx, cy, cz, l, w, h, yaw)) or is_ego(cx, cy):
            continue
        out.append({"cx": round(cx, 4), "cy": round(cy, 4), "l": round(l, 3), "cls": cls})
        if cls == STATIC_CLS:
            census["static_kept"] += 1
    return out
