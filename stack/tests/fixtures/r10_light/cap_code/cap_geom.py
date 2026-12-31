#!/usr/bin/env python3
"""cap_geom -- the PURE-NUMPY geometry of the CAP-1..CAP-9 slice labels and path metrics (no shapely, no nuplan).

A MapView is plain arrays (``Obj`` = id, kind, polygon, baseline, successors, left / right neighbour); the pod adapter ``cap_label.py`` fills it from the nuPlan
map API, the tests fill it by hand.  Every definition is the one pinned in AMENDMENTS_PROPOSED.md part B (constants below).  Frames: global metres for the map,
and ``to_global`` turns an ego-rear-axle-frame path into it.  Labels may use privileged data (PI 2026-08-03); nothing here is a model input.

Every emitted value carries an ``# EMIT <name>`` marker: ``tests/test_cap_scorecard.py`` replaces each by ``pass`` (a mutant) and requires a control to go RED.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------------------------------------------- constants (AMENDMENTS_PROPOSED part B)
K = 8                         # poses per path, at 0.5 s (t = 0.5 .. 4.0 s)
T_IDX = (1, 3, 5, 7)          # pose indices of t = 1, 2, 3, 4 s
CORR_DEPTH = 4                # successor hops of the corridor / neighbour sets
TOL_M = 0.10                  # "in" a lane set: distance to the polygon union <= 0.10 m
CENTER_AHEAD_M = 1.461        # rear axle -> footprint centre
FRONT_AHEAD_M = 4.05          # rear axle -> front bumper (1.461 + 5.176 / 2)
EGO_LEN_M, EGO_WID_M = 5.176, 2.297
TURN_RAD = 0.35               # |heading change over 4 s| >= 20 deg is a turn
STRAIGHT_RAD = 0.17           # <= 10 deg is the straight-through control
CAP9_LANE_M = 2.0             # no lane polygon within 2.0 m
LIGHT_RANGE_M = 40.0          # traffic light within 40 m ahead
LIGHT_ON_PATH_M = 2.0         # controlled connector's baseline start within 2.0 m of the centerline
HEAD_MAX_RAD = np.pi / 2      # start-lane heading gate
CMD_LEFT, CMD_STRAIGHT, CMD_RIGHT, CMD_UNKNOWN = 0, 1, 2, 3


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Obj:
    id: str
    kind: str                       # 'lane' | 'conn'
    poly: np.ndarray                # [n,2] exterior ring, global
    base: np.ndarray                # [m,2] baseline polyline, global (direction of travel)
    succ: list = field(default_factory=list)
    left: str = None
    right: str = None


@dataclass
class MapView:
    objs: dict                      # id -> Obj (LANE and LANE_CONNECTOR)
    carparks: list = field(default_factory=list)   # [ [n,2] ]
    drivable: list = field(default_factory=list)   # [ [n,2] ] (drivable-area polygons)
    lights: dict = field(default_factory=dict)     # connector id (str) -> is_red (bool)
    centerline: np.ndarray = None   # [P,2] ego route centreline, global (ordered along travel)
    route_ids: set = None           # ids of the lanes / connectors on the ego route (None = no filter)


# ---------------------------------------------------------------------------------------------------------------- primitives
def pip(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """ray-casting point-in-polygon, pts [N,2] -> bool [N]  (vectorised over the polygon's edges)"""
    pts = np.atleast_2d(np.asarray(pts, float))
    x, y = pts[:, 0:1], pts[:, 1:2]
    x1, y1 = poly[None, :, 0], poly[None, :, 1]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = (x2 - x1) * (y - y1) / (y2 - y1) + x1
    return ((cond & (x < xint)).sum(1) % 2) == 1


def seg_dist(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """distance from each point to the polygon's boundary segments (vectorised)"""
    pts = np.atleast_2d(np.asarray(pts, float))
    a, b = poly[None, :, :], np.roll(poly, -1, axis=0)[None, :, :]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(2), 1e-12)
    p = pts[:, None, :]
    t = np.clip(((p - a) * ab).sum(2) / L2, 0, 1)
    q = a + t[..., None] * ab
    return np.sqrt(((q - p) ** 2).sum(2)).min(1)


def poly_dist(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """0 inside, else the distance to the boundary"""
    d = seg_dist(poly, pts)
    return np.where(pip(poly, pts), 0.0, d)


def _bbox_lb(poly: np.ndarray, p) -> float:
    lo, hi = poly.min(0), poly.max(0)
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return float(np.hypot(d[0], d[1]))


def set_dist(polys: list, pts: np.ndarray) -> np.ndarray:
    """distance from each point to the UNION of polygons (inf when the list is empty); bounding boxes prune, the result is exact"""
    pts = np.atleast_2d(np.asarray(pts, float))
    out = np.full(len(pts), np.inf)
    if not polys:
        return out
    for i, p in enumerate(pts):
        lbs = sorted(((_bbox_lb(pl, p), j) for j, pl in enumerate(polys)))
        best = np.inf
        for lb, j in lbs:
            if lb >= best:
                break
            best = min(best, float(poly_dist(polys[j], p[None])[0]))
            if best == 0.0:
                break
        out[i] = best
    return out


def project(base: np.ndarray, pt) -> tuple:
    """projection of a point on a polyline -> (distance, arc position s, tangent heading, signed side (+ left of travel))"""
    base = np.asarray(base, float)
    a, b = base[:-1], base[1:]
    ab = b - a
    L = np.sqrt((ab ** 2).sum(1))
    L2 = np.maximum(L ** 2, 1e-12)
    p = np.asarray(pt, float)
    t = np.clip(((p - a) * ab).sum(1) / L2, 0, 1)
    q = a + t[:, None] * ab
    d = np.sqrt(((q - p) ** 2).sum(1))
    i = int(np.argmin(d))
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s = float(cum[i] + t[i] * L[i])
    tang = float(np.arctan2(ab[i, 1], ab[i, 0]))
    cross = ab[i, 0] * (p[1] - q[i, 1]) - ab[i, 1] * (p[0] - q[i, 0])
    return float(d[i]), s, tang, float(np.sign(cross)) * float(d[i])


def to_global(xy: np.ndarray, head: np.ndarray, origin) -> tuple:
    """ego-rear-axle-frame poses (x forward, y left) -> global; origin = (x, y, heading)"""
    ox, oy, oh = origin
    c, s = np.cos(oh), np.sin(oh)
    xy = np.asarray(xy, float)
    g = np.stack([ox + c * xy[:, 0] - s * xy[:, 1], oy + s * xy[:, 0] + c * xy[:, 1]], axis=1)
    return g, wrap(np.asarray(head, float) + oh)


def front_points(xy: np.ndarray, head: np.ndarray) -> np.ndarray:
    h = np.asarray(head, float)
    return np.asarray(xy, float) + FRONT_AHEAD_M * np.stack([np.cos(h), np.sin(h)], axis=1)


def path_length(xy_ego: np.ndarray) -> float:
    """origin (the rear axle at t0) to the 8th pose, along the 8 poses"""
    p = np.vstack([np.zeros((1, 2)), np.asarray(xy_ego, float)])
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


# ---------------------------------------------------------------------------------------------------------------- lane-graph queries
def locate(view: MapView, pt, heading) -> str:
    """the lane / connector containing pt with the smallest |heading difference| to its baseline (< 90 deg), else None"""
    best, bid = HEAD_MAX_RAD, None
    for oid, o in view.objs.items():
        if _bbox_lb(o.poly, pt) > 0.0 or not pip(o.poly, [pt])[0]:
            continue
        _, _, tang, _ = project(o.base, pt)
        dh = abs(float(wrap(heading - tang)))
        if dh < best:
            best, bid = dh, oid
    return bid


def successors(view: MapView, oid: str, depth: int = CORR_DEPTH) -> set:
    seen, frontier = {oid}, [oid]
    for _ in range(depth):
        nxt = []
        for u in frontier:
            for v in view.objs[u].succ:
                if v in view.objs and v not in seen:
                    seen.add(v)
                    nxt.append(v)
        frontier = nxt
    return seen


def in_set(view: MapView, ids, pts) -> np.ndarray:
    """bool [N]: the point lies within TOL_M of the union of the polygons of ``ids``"""
    return set_dist([view.objs[i].poly for i in ids if i in view.objs], pts) <= TOL_M


def neighbour_sets(view: MapView, l0: str) -> dict:
    """{'left': ids, 'right': ids} = adjacent lanes of L0 and their successors, minus the corridor"""
    corr = successors(view, l0)
    out = {}
    o = view.objs[l0]
    for side, nid in (("left", o.left), ("right", o.right)):
        ids = set()
        if nid is not None and nid in view.objs:
            ids = successors(view, nid)
        out[side] = ids - corr
    return out


# ---------------------------------------------------------------------------------------------------------------- per-token labels (arm independent)
def label_token(view: MapView, center, heading, h_xy_g: np.ndarray, h_head_g: np.ndarray, cmd: int, rear_origin: tuple) -> dict:
    """slice labels of ONE token from the logged human path (global, 8 poses).  Keys are always present."""
    lab = {"on_graph": False, "l0": "", "l0_kind": "", "cap1": False, "cap2_dir": 0, "cap3": 0, "cap3_class": "", "cap9": False, "carpark": False,
           "lane_within_2m": False, "hum_turn_rad": np.nan, "exit_id": "", "cap6_light": 0, "cap6_state": "", "cap6_line_ahead_m": np.nan,
           "cap6_conn": "", "hum_in_corridor_all": False}
    pt = np.asarray(center, float)[None]
    near = float(set_dist([o.poly for o in view.objs.values()], pt)[0])
    lab["lane_within_2m"] = bool(near <= CAP9_LANE_M)
    lab["carpark"] = bool(any(pip(c, pt)[0] for c in view.carparks))
    lab["cap9"] = bool(lab["carpark"] or not lab["lane_within_2m"])                                              # EMIT cap9
    l0 = locate(view, pt[0], heading)
    dpsi = float(wrap(h_head_g[-1] - heading))
    lab["hum_turn_rad"] = dpsi
    if l0 is not None:
        lab["on_graph"], lab["l0"], lab["l0_kind"] = True, l0, view.objs[l0].kind
        corr = successors(view, l0)
        in_c = in_set(view, corr, h_xy_g)
        lab["hum_in_corridor_all"] = bool(in_c.all())
        lab["cap1"] = bool(in_c.all() and cmd in (CMD_STRAIGHT, CMD_UNKNOWN))                                      # EMIT cap1
        if view.objs[l0].kind == "lane":
            ns = neighbour_sets(view, l0)
            end = h_xy_g[-1:]
            if in_set(view, ns["left"], end)[0] and not in_c[-1]:
                lab["cap2_dir"] = 1                                                                              # EMIT cap2_dir
            elif in_set(view, ns["right"], end)[0] and not in_c[-1]:
                lab["cap2_dir"] = -1
    # CAP-3: the human is on / enters a connector within 4 s
    conn_ids = [i for i, o in view.objs.items() if o.kind == "conn"]
    enters = lab["l0_kind"] == "conn" or bool(in_set(view, conn_ids, h_xy_g).any())
    if enters:
        if abs(dpsi) >= TURN_RAD:
            lab["cap3"], lab["cap3_class"] = (1 if dpsi > 0 else -1), "turn"                                     # EMIT cap3
        elif abs(dpsi) <= STRAIGHT_RAD:
            lab["cap3"], lab["cap3_class"] = 2, "straight_through"
        else:
            lab["cap3"], lab["cap3_class"] = 0, "between"
    lab["exit_id"] = locate(view, h_xy_g[-1], h_head_g[-1]) or ""
    # CAP-6: a light on the ego path within 40 m ahead of the front
    lab.update(_light_slice(view, rear_origin, heading))
    return lab


def _light_slice(view: MapView, rear_origin, heading) -> dict:
    out = {"cap6_light": 0, "cap6_state": "", "cap6_line_ahead_m": np.nan, "cap6_conn": ""}
    if view.centerline is None or len(view.centerline) < 2 or not view.lights:
        return out
    cl = np.asarray(view.centerline, float)
    front0 = np.asarray(rear_origin[:2], float) + FRONT_AHEAD_M * np.array([np.cos(rear_origin[2]), np.sin(rear_origin[2])])
    _, s_front, _, _ = project(cl, front0)
    best = None
    for cid, is_red in view.lights.items():
        o = view.objs.get(cid)
        if o is None or o.kind != "conn" or (view.route_ids is not None and cid not in view.route_ids):
            continue
        d, s_line, _, _ = project(cl, o.base[0])
        ahead = s_line - s_front
        if d <= LIGHT_ON_PATH_M and 0.0 <= ahead <= LIGHT_RANGE_M and (best is None or ahead < best[0]):
            best = (ahead, cid, bool(is_red))
    if best is not None:
        out["cap6_light"] = 1                                                                                    # EMIT cap6_light
        out["cap6_state"] = "red" if best[2] else "not_red"
        out["cap6_line_ahead_m"] = float(best[0])
        out["cap6_conn"] = best[1]
    return out


# ---------------------------------------------------------------------------------------------------------------- per-path metrics (plan or human)
def path_metrics(view: MapView, lab: dict, xy_g: np.ndarray, head_g: np.ndarray, xy_ego: np.ndarray, start_heading: float, rear_origin: tuple,
                 human_xy_g: np.ndarray, human_head_g: np.ndarray) -> dict:
    """the capability metrics of ONE path (plan or human) on ONE token.  NaN where the slice does not apply."""
    nan = np.nan
    m = {"off_1": nan, "off_2": nan, "off_3": nan, "off_4": nan, "herr_1": nan, "herr_2": nan, "herr_3": nan, "herr_4": nan, "depart": nan,
         "side_sign": nan, "lc_complete": nan, "false_lc": nan, "turn_rad": nan, "turn_dir": 0, "exit_match": nan, "off_drive_max_m": nan,
         "red_cross": nan, "stop_dist_m": nan, "len_m": nan, "light_front_arc_m": nan, "cross_line": nan}
    m["len_m"] = path_length(xy_ego)                                                                             # EMIT len_m
    m["turn_rad"] = float(wrap(head_g[-1] - start_heading))                                                      # EMIT turn_rad
    m["turn_dir"] = 0 if abs(m["turn_rad"]) < TURN_RAD else (1 if m["turn_rad"] > 0 else -1)                      # EMIT turn_dir
    # CAP-4 distance outside the drivable area (footprint corners over the 8 poses)
    if view.drivable:
        c, s = np.cos(head_g), np.sin(head_g)
        cen = xy_g + CENTER_AHEAD_M * np.stack([c, s], axis=1)
        pts = []
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            ox, oy = sx * EGO_LEN_M / 2, sy * EGO_WID_M / 2
            pts.append(cen + np.stack([c * ox - s * oy, s * ox + c * oy], axis=1))
        m["off_drive_max_m"] = float(np.max(set_dist(view.drivable, np.concatenate(pts))))                      # EMIT off_drive_max_m
    if lab["cap1"]:
        ref = {lab["l0"]} | {locate(view, human_xy_g[k], human_head_g[k]) for k in range(K)}
        ref.discard(None)
        for t, k in enumerate(T_IDX, start=1):
            best = (np.inf, 0.0)
            for rid in ref:
                d, _, tang, _ = project(view.objs[rid].base, xy_g[k])
                if d < best[0]:
                    best = (d, abs(float(wrap(head_g[k] - tang))))
            m[f"off_{t}"] = float(best[0])                                                                        # EMIT off
            m[f"herr_{t}"] = float(best[1])                                                                       # EMIT herr
        corr = successors(view, lab["l0"])
        m["depart"] = float(not in_set(view, corr, xy_g[-1:])[0])                                                 # EMIT depart
        ns = neighbour_sets(view, lab["l0"]) if view.objs[lab["l0"]].kind == "lane" else {"left": set(), "right": set()}
        m["false_lc"] = float(in_set(view, ns["left"] | ns["right"], xy_g[-1:])[0] and m["depart"] == 1.0)       # EMIT false_lc
    if lab["cap2_dir"] != 0:
        l0 = view.objs[lab["l0"]]
        _, _, _, side = project(l0.base, xy_g[-1])
        m["side_sign"] = float(np.sign(side))                                                                     # EMIT side_sign
        ns = neighbour_sets(view, lab["l0"])
        corr2 = successors(view, lab["l0"])
        m["lc_complete"] = float(in_set(view, ns["left" if lab["cap2_dir"] > 0 else "right"], xy_g[-1:])[0] and not in_set(view, corr2, xy_g[-1:])[0])   # EMIT lc_complete
    if lab["cap3"] != 0 and lab["exit_id"] in view.objs:
        m["exit_match"] = float(pip(view.objs[lab["exit_id"]].poly, xy_g[-1:])[0])                                # EMIT exit_match
    if lab["cap6_light"] and view.centerline is not None:
        cl = np.asarray(view.centerline, float)
        fr0 = np.asarray(rear_origin[:2], float) + FRONT_AHEAD_M * np.array([np.cos(rear_origin[2]), np.sin(rear_origin[2])])
        _, s0, _, _ = project(cl, fr0)
        fr = front_points(xy_g, head_g)
        arcs = np.array([project(cl, p)[1] for p in fr]) - s0
        line = lab["cap6_line_ahead_m"]
        m["light_front_arc_m"] = float(arcs.max())
        m["cross_line"] = float(arcs.max() >= line)                                                               # EMIT cross_line
        m["stop_dist_m"] = float(line - arcs.max()) if arcs.max() < line else nan                                 # EMIT stop_dist_m
        m["red_cross"] = m["cross_line"] if lab["cap6_state"] == "red" else nan
    return m
