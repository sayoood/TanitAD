#!/usr/bin/env python3
"""hact2_levels.py -- HAct 2P, Part L of the data contract: the labels of the hierarchy levels for OpenScene (nuPlan) scenes.

    hact2_levels.py build --pack PACK.npz --logs LOGS_DIR --maps MAPS_DIR --out lev_<set>.npz --workers 5

One row per scene, in the order of the pack's ``token``. The label RULES are not written here: they are the v10 / v7 functions the other data set uses
(``build_v10_labels`` = ``clip_labels``, ``lead_for_frame``, ``h_obs``; ``frame_tokens`` = ``s2_geom_emit_v7.strategic`` with BAND (6, 30)),
run on an ``EgoLog`` made from the 2 Hz OpenScene log. New here: the 2 Hz -> 10 Hz step, lane changes from the nuPlan map, and the traffic light.
Those modules are looked for next to this file (or in ``--rules``); ``tanitad`` and, for ``build``, the nuPlan devkit must be importable.

A scene whose log file is not in LOGS_DIR (simulated scenes) gets "not known" everywhere; the count is printed and written to the .json beside the output.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import re
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FAR_S = (10.0, 15.0, 20.0, 30.0)
HZ = 10.0
GAP_MAX_S = 1.0
NEXT_NAMES = ("FOLLOW_ROUTE", "TURN_LEFT", "TURN_RIGHT", "STOP_AT")
LAT_NAMES = ("LANE_KEEP", "TURN_L", "TURN_R", "LANE_CHANGE_L", "LANE_CHANGE_R")
LIGHT_NAMES = ("NONE", "RED", "GREEN", "YELLOW")
AGENT_CLASS = {"vehicle": "automobile", "bicycle": "rider"}       # OpenScene names that may be a lead (``LITERALS["lead_classes"]``)
MAP_ALIAS = {"las_vegas": "us-nv-las-vegas-strip"}
LC_TAC = (2.0, 6.0)          # the crossing must lie in the tactical band
LC_DWELL_S = 1.0             # the new lane must be held this long
LC_MIN_OFF_M = 2.25          # ... and the car must get this far from the old lane's centre line (0.5 m past a 3.5 m lane's edge): edge jitter is no change
LIGHT_RANGE_M = 100.0
LIGHT_LAT_M = 2.5            # a connector start within this of the driven path is "in its way"
LIGHT_FOLLOW_M = 2.0         # where the path goes on into the junction, the connector must stay this close to it (mean)
LIGHT_HEAD_DEG = 45.0

_R: dict = {}


BAND = (6.0, 30.0)            # the strategic band, s
OBS_FULL_S = 29.95            # an absence claim (FOLLOW_ROUTE, HOLD_MAIN_ROAD) needs the whole band observed
OBS_MIN_S = 3.0               # below this nothing is claimed


def frame_tokens(B, S2, log, now, G, A):
    """One frame -> dict. ``G`` / ``A`` the token tuples. Word for word the function of that name in ``build_strategic_tok.py`` (band labels of 2026-11-08), which gets its log reader handed in here."""
    out = dict(g=-1, a=-1, by=np.nan, within=np.nan, hold=np.nan, vt=np.nan, obs=0.0, gv=False, av=False)
    if now < -1e-9:
        return out
    obs = min(B.h_obs(log, now, horizon=BAND[1]), BAND[1])
    out["obs"] = obs
    if obs < OBS_MIN_S:
        return out
    tg = now + np.arange(0, int(np.floor(obs * 10 + 1e-9)) + 1) * 0.1
    x, y, yaw, v = B.sample(log, tg)
    p = np.stack([x, y, yaw, v], axis=1)
    seq = S2.manoeuvre_sequence(p, 0, hz=10.0)
    g, a = S2.strategic(p, 0, seq, 10.0)
    gi, ai = G.index(g["token"]), A.index(a["token"])
    args = g.get("args") or {}
    out.update(g=gi, a=ai, by=float(args.get("by_time_s", np.nan)), within=float(args.get("within_m", np.nan)),
               hold=float(args.get("hold_for_s", np.nan)),
               vt=float((a.get("args") or {}).get("v_target_ms", np.nan)))
    full = obs >= OBS_FULL_S
    out["gv"] = bool(g["token"] != "FOLLOW_ROUTE" or full)
    out["av"] = bool(a["token"] not in ("HOLD_MAIN_ROAD",) or full)
    return out


def rules(where: str = HERE):
    """The reused label functions: ``B`` (build_v10_labels), the emitter ``S2`` set to the strategic band, and the vocabulary."""
    if not _R:
        sys.path.insert(0, where)
        import build_v10_labels as B
        from tanitad.models import vocab_v7 as V7
        S2 = B._builder()
        S2.STRATEGIC_S, S2.GAP_S = BAND, (BAND[0], BAND[0])
        _R.update(B=B, S2=S2, vocab=(tuple(V7.STRATEGIC_GOAL_TOKENS_V7), tuple(V7.STRATEGIC_ACTION_TOKENS_V7)))
    return types.SimpleNamespace(**_R)


# ------------------------------------------------------------------------------------------------ the log
def yaw_of(q: np.ndarray) -> np.ndarray:
    """ZYX yaw of quaternions [n, 4] in (w, x, y, z), as ``hact_data.log_table``."""
    return np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def snap_times(t_us: np.ndarray) -> np.ndarray:
    """Seconds from the first frame on the 2 Hz clock: a step within 0.06 s of 0.5 s (the tolerance of ``hact_data.driven``) counts as exactly 0.5 s."""
    d = np.diff(np.asarray(t_us, np.float64)) / 1e6
    d = np.where(np.abs(d - 0.5) <= 0.06, 0.5, d)
    return np.concatenate([[0.0], np.cumsum(d)])


def dense(ts, x, y, yaw, vx, vy):
    """2 Hz -> 10 Hz. Places: cubic Hermite with the recorded velocity (ego frame vx, vy turned into the world) as the tangent, so every 2 Hz place is hit
    exactly and the slope there is the recorded one. Heading and speed: shape-keeping cubic (PCHIP: no overshoot, speed never negative).
    Nothing is put into a gap over 1 s. -> ts, x, y, yaw (unwrapped), v, rev."""
    from scipy.interpolate import PchipInterpolator
    yaw = np.unwrap(yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    wx, wy = c * vx - s * vy, s * vx + c * vy
    v = np.hypot(vx, vy)
    rev = ((v > 0.3) & (vx < 0)).astype(np.float64)
    if len(ts) < 2:
        return ts, x, y, yaw, v, rev
    h = np.diff(ts)
    n = np.where(h <= GAP_MAX_S + 1e-9, np.maximum(np.rint(h * HZ), 1), 1).astype(int)      # samples per step (a gap: only its own start)
    i = np.repeat(np.arange(len(h)), n)
    u = np.concatenate([np.arange(k) / k for k in n])
    t = ts[i] + u * h[i]
    u2, u3 = u * u, u * u * u
    h00, h10, h01, h11 = 2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2
    herm = lambda p, m: h00 * p[i] + h10 * h[i] * m[i] + h01 * p[i + 1] + h11 * h[i] * m[i + 1]
    t = np.append(t, ts[-1])
    return (t, np.append(herm(x, wx), x[-1]), np.append(herm(y, wy), y[-1]), PchipInterpolator(ts, yaw)(t), np.maximum(PchipInterpolator(ts, v)(t), 0.0),
            np.interp(t, ts, rev))


NAME_RE = re.compile(r"^(.*?_veh-\d+)_(\d+)_(\d+)$")


def index_logs(logs_dir: str) -> dict:
    """recording -> its stretches (start, end, log name), in order."""
    out = collections.defaultdict(list)
    for f in os.listdir(logs_dir):
        m = NAME_RE.match(f[:-4]) if f.endswith(".pkl") else None
        if m:
            out[m.group(1)].append((int(m.group(2)), int(m.group(3)), f[:-4]))
    return {k: sorted(v) for k, v in out.items()}


def load_frames(path: str) -> list:
    keep = ("token", "timestamp", "ego2global_translation", "ego2global_rotation", "ego_dynamic_state", "traffic_lights", "roadblock_ids", "map_location", "anns")
    return [{k: f[k] for k in keep if k in f} for f in pickle.load(open(path, "rb"))]


def chain(logs_dir: str, index: dict, name: str, need_s: float = 40.0) -> list:
    """The frames of the log plus the neighbouring stretches of the same recording that follow (or precede) without a gap over 1 s."""
    get = lambda n: load_frames(os.path.join(logs_dir, n + ".pkl"))
    frames = get(name)
    m = NAME_RE.match(name)
    if not m:
        return frames
    seq = [s[2] for s in index.get(m.group(1), [])]
    k = seq.index(name)
    if k > 0:
        prev = [f for f in get(seq[k - 1]) if f["timestamp"] < frames[0]["timestamp"]]
        if prev and (frames[0]["timestamp"] - prev[-1]["timestamp"]) / 1e6 <= GAP_MAX_S:
            frames = prev + frames
    end_us, last = frames[-1]["timestamp"], name
    for n in seq[k + 1:]:
        if (frames[-1]["timestamp"] - end_us) / 1e6 >= need_s:
            break
        more = [f for f in get(n) if f["timestamp"] > frames[-1]["timestamp"]]
        if not more or (more[0]["timestamp"] - frames[-1]["timestamp"]) / 1e6 > GAP_MAX_S:
            break
        frames += more
        last = n
    return frames


class Rec:
    """One stretch of recording as the rules read it: the EgoLog, its geometry, and per 2 Hz frame time, token, agents, lights and route."""

    def __init__(self, frames: list):
        R = rules()
        B = R.B
        self.frames = frames
        self.row = {f["token"]: i for i, f in enumerate(frames)}
        self.t = snap_times(np.array([f["timestamp"] for f in frames], np.int64))
        p = np.array([f["ego2global_translation"][:2] for f in frames], np.float64)
        q = np.array([f["ego2global_rotation"] for f in frames], np.float64)
        d = np.array([f["ego_dynamic_state"] for f in frames], np.float64)
        self.origin = p[0].copy()                                    # the track is kept near zero; map questions add the origin back
        ts, x, y, yaw, v, rev = dense(self.t, p[:, 0] - self.origin[0], p[:, 1] - self.origin[1], yaw_of(q), d[:, 0], d[:, 1])
        self.log = B.log_from_arrays(ts, x, y, yaw, v, None, rev)
        self.G = B.clip_geo(self.log)
        self.path0 = B.smooth_path(self.G.tr, 0.0)                   # the lead pass of the v10 builder uses the unsmoothed path
        self.city = str(frames[0].get("map_location"))
        self._lead: dict = {}

    def lead(self, i: int) -> tuple:
        """``lead_for_frame`` at the 2 Hz frame ``i`` from its boxes (ego frame of that moment)."""
        if i not in self._lead:
            a = self.frames[i]["anns"]
            box = np.asarray(a["gt_boxes"], np.float64).reshape(-1, 7)
            ag = [{"cls": AGENT_CLASS.get(str(n)), "cx": b[0], "cy": b[1], "l": b[3]} for n, b in zip(a["gt_names"], box)]
            self._lead[i] = rules().B.lead_for_frame(self.log, self.G.tr, self.path0, float(self.t[i]), ag)
        return self._lead[i]

    def lead_table(self, now: float) -> dict:
        """The lead table ``clip_labels`` reads, on its 0.1 s keys counted from NOW: each key takes the annotated frame within 0.25 s of it."""
        out = {}
        for q in range(int(round(LC_TAC[0] * HZ)), int(round(LC_TAC[1] * HZ)) + 1):
            tq = now + q / HZ
            j = int(np.searchsorted(self.t, tq))
            c = [k for k in (j - 1, j) if 0 <= k < len(self.t) and abs(self.t[k] - tq) <= 0.25 + 1e-6]
            if c:
                L, gap, tg, s, v = self.lead(min(c, key=lambda k: abs(self.t[k] - tq)))
                out[q] = (1, int(L), gap, tg, s, v)
        return out


# ------------------------------------------------------------------------------------------------ the map
class CityMap:
    """What the two map rules need of one city. ``lanes`` {id: (polygon, roadblock id, centre line [n, 2])}, ``connectors`` {id: (roadblock id, has a
    signal, centre line [n, 2])}, ``junctions`` [polygon]."""

    def __init__(self, lanes: dict, connectors: dict, junctions: list):
        import shapely
        self.ids = list(lanes)
        self.lanes = lanes
        self.tree = shapely.STRtree([lanes[i][0] for i in self.ids])
        self.connectors = connectors
        self.junctions = shapely.STRtree(junctions)
        sig = [i for i, c in connectors.items() if c[1]]
        self.sig_ids = sig
        self.sig_xy = np.array([connectors[i][2][0] for i in sig], np.float64).reshape(-1, 2)

    @classmethod
    def from_devkit(cls, maps_dir: str, city: str) -> "CityMap":
        from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
        api = get_maps_api(maps_dir, "nuplan-maps-v1.0", MAP_ALIAS.get(city, city))
        layer = lambda n: api._maps_db.load_vector_layer(MAP_ALIAS.get(city, city), n)
        bp = layer("baseline_paths")
        num = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else int(float(v))
        lane_line = {num(a): np.asarray(g.coords)[:, :2] for a, g in zip(bp["lane_fid"], bp.geometry) if num(a) is not None}
        con_line = {num(a): np.asarray(g.coords)[:, :2] for a, g in zip(bp["lane_connector_fid"], bp.geometry) if num(a) is not None}
        lp = layer("lanes_polygons")
        lanes = {int(f): (g, int(float(r)), lane_line[int(f)]) for f, r, g in zip(lp["lane_fid"], lp["lane_group_fid"], lp.geometry) if int(f) in lane_line}
        lc = layer("lane_connectors")
        con = {int(f): (int(float(r)), isinstance(s, str) and s.strip() != "", con_line[int(f)])
               for f, r, s in zip(lc["fid"], lc["lane_group_connector_fid"], lc["traffic_light_stop_line_fids"]) if int(f) in con_line}
        return cls(lanes, con, list(layer("intersections").geometry))

    def lanes_at(self, xy: np.ndarray) -> list:
        """The lanes holding each point of ``xy`` [n, 2] -> list of sets."""
        import shapely
        out = [set() for _ in range(len(xy))]
        i, j = self.tree.query(shapely.points(xy), predicate="intersects")
        for a, b in zip(i, j):
            out[a].add(self.ids[b])
        return out

    def in_junction(self, xy) -> bool:
        import shapely
        return len(self.junctions.query(shapely.Point(*xy), predicate="intersects")) > 0


def side_of(line: np.ndarray, p: np.ndarray) -> float:
    """Cross-track offset of ``p`` from the polyline (left of its direction +); past an end of the line, across the end segment's direction."""
    a, b = line[:-1], line[1:]
    d = b - a
    u = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    near = a + u[:, None] * d
    k = int(np.argmin(((p - near) ** 2).sum(1)))
    cross = d[k, 0] * (p[1] - a[k, 1]) - d[k, 1] * (p[0] - a[k, 0])
    return float(cross / max(math.hypot(*d[k]), 1e-9))


def lane_change(city: CityMap, t: np.ndarray, xy: np.ndarray, band=LC_TAC, dwell=LC_DWELL_S):
    """``t`` [n] seconds from NOW on a 0.1 s grid (it may start before NOW), ``xy`` [n, 2] map places. The first change inside ``band`` from a lane to another lane of the
    SAME roadblock that lasts ``dwell`` s, out of a lane that was held ``dwell`` s itself, and not inside a junction. -> None, or (side +1 left / -1 right, t of crossing, lateral offsets from the old
    centre line at t - 1, t, t + 1, t + 2 s)."""
    at = city.lanes_at(xy)
    need = int(round(dwell * HZ))
    cur, held = None, 0                                                # the lane the car is in, and for how many samples
    for i in range(len(t)):
        if cur in at[i]:
            held += 1
        if not at[i] or cur in at[i]:
            continue
        near = min(at[i], key=lambda k: abs(side_of(city.lanes[k][2], xy[i])))
        if cur is None:
            cur, held = near, 1
            continue
        same = [k for k in at[i] if city.lanes[k][1] == city.lanes[cur][1]]
        if not same:                                                   # the next roadblock: driving on, not a change
            cur, held = near, 1
            continue
        new = min(same, key=lambda k: abs(side_of(city.lanes[k][2], xy[i])))
        if i + need > len(t) or not all(new in at[j] for j in range(i, i + need)):
            continue                                                   # touched, not taken
        old, cur, was, held = cur, new, held, 1
        if was < need or not band[0] - 1e-9 <= t[i] <= band[1] + 1e-9 or city.in_junction(xy[i]):
            continue
        line = city.lanes[old][2]
        off = [side_of(line, xy[j]) for j in range(i, min(i + 2 * need + 1, len(t)))]
        far = max(off, key=abs)
        if abs(far) < LC_MIN_OFF_M:
            continue
        pick = lambda dt: round(side_of(line, xy[min(max(i + int(round(dt * HZ)), 0), len(t) - 1)]), 2)
        return (1 if far > 0 else -1), float(t[i]), [pick(-1), pick(0), pick(1), pick(2)]
    return None


def along(path: np.ndarray, s: np.ndarray, p: np.ndarray):
    """(arc position, distance, segment index) of ``p`` on the polyline ``path`` with arc lengths ``s``."""
    a, d = path[:-1], np.diff(path, axis=0)
    u = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    dist = np.linalg.norm(a + u[:, None] * d - p, axis=1)
    k = int(np.argmin(dist))
    return float(s[k] + u[k] * (s[k + 1] - s[k])), float(dist[k]), k


def light_ahead(city: CityMap, path: np.ndarray, yaw_end: float, lights: list, route: set, rng: float = LIGHT_RANGE_M):
    """The light that rules the car's way. ``path`` [n, 2] the driven places from NOW on (map frame; runs straight on along ``yaw_end`` where it is
    shorter than ``rng``), ``lights`` [(lane connector id, is_red)] of this frame, ``route`` the roadblock ids. -> (class, metres or NaN):
    1 red, 2 green; 0 no signal connector of the route starts in the way; -1 a signal lies ahead and the frame does not tell its state."""
    kept = [path[0]]
    for q in path[1:]:                                                 # a standing car jitters: a new path point only every metre
        if math.hypot(*(q - kept[-1])) >= 1.0:
            kept.append(q)
    path = np.array(kept)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    driven = float(s[-1])
    if driven < rng + 5 or len(path) < 2:
        k = np.arange(1.0, rng + 6 - driven)
        path = np.concatenate([path, path[-1] + k[:, None] * np.array([math.cos(yaw_end), math.sin(yaw_end)])])
        s = np.concatenate([s, driven + k])
    state = {int(i): bool(r) for i, r in lights}
    ids = list(state)
    if len(city.sig_ids):
        near = np.linalg.norm(city.sig_xy - path[0], axis=1) <= rng + LIGHT_LAT_M
        ids += [city.sig_ids[k] for k in np.nonzero(near)[0] if city.sig_ids[k] not in state]
    found = []
    for i in ids:
        c = city.connectors.get(i)
        if c is None or c[0] not in route:
            continue
        line = c[2]
        sa, dist, k = along(path, s, line[0])
        if dist > LIGHT_LAT_M or sa < 0.3 or sa > rng:
            continue
        hp = math.atan2(*(path[k + 1] - path[k])[::-1])
        hc = math.atan2(*(line[min(1, len(line) - 1)] - line[0])[::-1])
        if abs(math.degrees((hc - hp + math.pi) % (2 * math.pi) - math.pi)) > LIGHT_HEAD_DEG:
            continue
        follow = None
        if driven - sa >= 5.0:                                        # the car did drive into the junction: which connector?
            cl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            grid = np.arange(0.0, min(cl[-1], driven - sa) + 1e-9, 1.0)
            pts = np.stack([np.interp(grid, cl, line[:, 0]), np.interp(grid, cl, line[:, 1])], 1)
            follow = float(np.mean([along(path, s, q)[1] for q in pts]))
            if follow > LIGHT_FOLLOW_M:
                continue
        found.append((sa, i, follow))
    if not found:
        return 0, float("nan")
    first = min(f[0] for f in found)
    group = [f for f in found if f[0] <= first + 5.0]
    driven_into = [f for f in group if f[2] is not None]
    if driven_into:
        best = min(f[2] for f in driven_into)
        group = [f for f in driven_into if f[2] <= best + 0.3]
    states = {state[f[1]] for f in group if f[1] in state}
    if len(states) != 1:
        return -1, float("nan")
    return (1 if states.pop() else 2), float(min(f[0] for f in group))


# ------------------------------------------------------------------------------------------------ one scene
def empty(n: int) -> dict:
    a = dict(far_xy=np.full((n, 4, 2), np.nan, np.float32), far_v=np.full((n, 4), np.nan, np.float32), far_ok=np.zeros((n, 4), bool),
             next_id=np.full(n, -1, np.int8), next_t=np.full(n, np.nan, np.float32), next_m=np.full(n, np.nan, np.float32),
             lat=np.full(n, -1, np.int8), lat_lc=np.zeros(n, bool), lon=np.full(n, -1, np.int8),
             light=np.full(n, -1, np.int8), light_m=np.full(n, np.nan, np.float32))
    return a


def scene(rec: Rec, token: str, city: CityMap | None) -> tuple:
    """Every Part L value of one scene -> (dict, checks)."""
    R = rules()
    B = R.B
    i = rec.row[token]
    now = float(rec.t[i])
    log = rec.log
    o = {k: v[0] for k, v in empty(1).items()}
    x0, y0, psi0, v0 = (float(a) for a in B.sample(log, now))
    # ---- far
    for k, h in enumerate(FAR_S):
        if B.h_obs(log, now, horizon=h) >= h - 1e-6:
            x, y, _, v = B.sample(log, now + h)
            o["far_xy"][k] = B.to_now_frame(x, y, x0, y0, psi0)
            o["far_v"][k], o["far_ok"][k] = v, True
    # ---- next (6 .. 30 s)
    G, A = R.vocab
    f = frame_tokens(B, R.S2, log, now, G, A)
    if f["gv"]:
        tok = G[f["g"]]
        o["next_id"] = {"FOLLOW_ROUTE": 0, "TURN_LEFT_FOLLOW_ROUTE": 1, "TURN_RIGHT_FOLLOW_ROUTE": 2, "STOP_AT_FOLLOW_ROUTE": 3}[tok]
        o["next_t"], o["next_m"] = f["by"], f["within"]
    # ---- tactical (2 .. 6 s): the v10 rule, then lane changes from the map
    F = B.clip_labels(rec.G, np.array([now]), np.array([0]), None, rec.lead_table(now), None)
    lat, lon = int(F["lat_cls_a"][0]), int(F["lon_cls"][0])
    o["lon"] = lon if lon >= 0 else -1
    h = B.h_obs(log, now)
    moving_forward = h >= B.LITERALS["h_min_any_s"] and not F["reversing"][0]
    info = {}
    if city is not None:
        o["lat_lc"] = True
        obs = B.h_obs(log, now, horizon=LC_TAC[1] + LC_DWELL_S)
        back = min(int(round((now - log.ts[0]) * HZ)), 15)                # up to 1.5 s of past: how long the car had its lane
        tt = np.arange(-back, int(math.floor(obs * HZ + 1e-6)) + 1) / HZ
        x, y, _, _ = B.sample(log, now + tt)
        change = lane_change(city, tt, np.stack([x, y], 1) + rec.origin) if moving_forward and lat not in (1, 2) and len(tt) > 1 else None
        if change:
            info["lc"] = change
    else:
        change = None
    if lat in (1, 2):
        o["lat"] = lat
    elif change:
        o["lat"] = 3 if change[0] > 0 else 4
    elif moving_forward and h >= B.LITERALS["h_abs_min_s"] - 1e-6:
        o["lat"] = 0
    # ---- light
    if city is not None:
        end = now + B.h_obs(log, now, horizon=60.0)
        tt = np.arange(now, end + 1e-9, 1.0 / HZ)
        x, y, yaw, _ = B.sample(log, tt)
        fr = rec.frames[i]
        if fr.get("roadblock_ids"):
            o["light"], o["light_m"] = light_ahead(city, np.stack([x, y], 1) + rec.origin, float(yaw[-1]), fr["traffic_lights"],
                                                   {int(r) for r in fr["roadblock_ids"]})
    # ---- checks: the first 8 s of this track as the pack writes them
    tt = now + 0.5 * np.arange(1, 17)
    x, y, _, _ = B.sample(log, tt)
    info["xy8"] = np.stack(B.to_now_frame(x, y, x0, y0, psi0), 1).astype(np.float32)
    info["ok8"] = np.array([B.h_obs(log, now, horizon=t - now) >= t - now - 1e-6 for t in tt])
    info["v_to_band"] = np.asarray(B.sample(log, now + np.arange(0, 7))[3], np.float32)
    return o, info


# ------------------------------------------------------------------------------------------------ the set
_W: dict = {}


def _job(job):
    name, items = job
    rec = Rec(chain(_W["logs"], _W["index"], name))
    city = _W["maps"].get(rec.city) if _W["maps"] is not None else None
    return name, [(row, *scene(rec, tok, city)) for row, tok in items], rec.city


def v_check(rec: Rec) -> dict:
    """How plausible the 10 Hz track is: speed by differences of its places against the interpolated speed, and its yaw rate."""
    log = rec.log
    d = np.diff(log.ts)
    m = d < 0.15
    v = np.hypot(np.diff(log.x), np.diff(log.y))[m] / d[m]
    ref = 0.5 * (log.v[1:] + log.v[:-1])[m]
    return dict(dv=np.abs(v - ref), rate=np.abs(np.diff(log.yaw)[m] / d[m]))


def build(pack: str, logs: str, maps: str | None, out: str, workers: int, limit: int = 0, city_maps: dict | None = None) -> dict:
    import multiprocessing as mp
    t0 = time.time()
    rules()
    z = np.load(pack, allow_pickle=False)
    token, log = z["token"].astype(str), z["log"].astype(str)
    have = {f[:-4] for f in os.listdir(logs) if f.endswith(".pkl")}
    jobs = collections.defaultdict(list)
    for r, (t, g) in enumerate(zip(token.tolist(), log.tolist())):
        if g in have:
            jobs[g].append((r, t))
    order = sorted(jobs)
    if limit:
        rng = np.random.default_rng(0)
        order = sorted(rng.choice(order, min(limit, len(order)), replace=False).tolist())
    if city_maps is None and maps and order:
        cities = ("sg-one-north", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "us-nv-las-vegas-strip")
        city_maps = {c: CityMap.from_devkit(maps, c) for c in cities}
        city_maps.update({a: city_maps[c] for a, c in MAP_ALIAS.items()})
    _W.update(logs=logs, index=index_logs(logs), maps=city_maps)
    n = len(token)
    A = empty(n)
    seen = np.zeros(n, bool)
    xy8, ok8 = np.full((n, 16, 2), np.nan, np.float32), np.zeros((n, 16), bool)
    lc_info, v_band, cities = {}, np.full((n, 7), np.nan, np.float32), collections.Counter()
    pool = mp.get_context("fork").Pool(workers) if workers > 1 and os.name != "nt" else None
    try:
        work = [(g, jobs[g]) for g in order]
        for done, (name, rows, c) in enumerate(pool.imap_unordered(_job, work) if pool else map(_job, work)):
            cities[c] += len(rows)
            for r, o, info in rows:
                for k in A:
                    A[k][r] = o[k]
                seen[r], xy8[r], ok8[r], v_band[r] = True, info["xy8"], info["ok8"], info["v_to_band"]
                if "lc" in info:
                    lc_info[r] = info["lc"]
            if (done + 1) % 100 == 0:
                print(f"ZZLEVELS {done + 1}/{len(order)} logs {time.time() - t0:.0f}s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    missing_map = sorted(c for c in cities if city_maps is not None and c not in city_maps)
    if missing_map:
        raise SystemExit(f"ZZREFUSE_levels: no map for {missing_map}")
    R = rules()
    np.savez(out, token=token, **A, lon_names=np.array(R.B.LON9), lat_names=np.array(LAT_NAMES), next_names=np.array(NEXT_NAMES),
             light_names=np.array(LIGHT_NAMES), far_s=np.array(FAR_S, np.float32))
    share = lambda a, names: {("not_known" if v < 0 else names[v]): [int((a == v).sum()), round(float((a == v).mean()), 4)] for v in range(-1, len(names)) if (a == v).any()}
    rep = {"pack": pack, "scenes": n, "scenes_with_log": int(seen.sum()), "scenes_without_log": int(n - np.isin(log, list(have)).sum()), "limit_logs": limit,
           "far_known": {str(int(h)): round(float(A["far_ok"][:, k].mean()), 4) for k, h in enumerate(FAR_S)},
           "next": share(A["next_id"], NEXT_NAMES), "lat": share(A["lat"], LAT_NAMES), "lon": share(A["lon"], R.B.LON9), "light": share(A["light"], LIGHT_NAMES),
           "lat_lc": round(float(A["lat_lc"].mean()), 4)}
    if "log_xy" in z.files and seen.any():
        p, pok = z["log_xy"], z["log_ok"]
        both = pok & ok8 & seen[:, None]
        e = np.linalg.norm(np.where(both[..., None], xy8 - p, 0), axis=-1)
        rep["track_vs_pack_log_xy"] = {"points": int(both.sum()), "max_m": float(e[both].max()) if both.any() else None, "over_2cm": int((e[both] > 0.02).sum()),
                                       "pack_known_here_not": int((pok & ~ok8 & seen[:, None]).sum()), "known_here_pack_not": int((ok8 & ~pok & seen[:, None]).sum())}
    rep["wall_s"] = round(time.time() - t0, 1)
    json.dump(rep, open(out[:-4] + ".json", "w", encoding="utf-8"), indent=1)
    np.savez(out[:-4] + ".checks.npz", lc_rows=np.array(sorted(lc_info), np.int64), lc_t=np.array([lc_info[r][1] for r in sorted(lc_info)], np.float32),
             lc_off=np.array([lc_info[r][2] for r in sorted(lc_info)], np.float32).reshape(-1, 4), v_1s=v_band)
    print("ZZLEVELS_DONE", json.dumps(rep), flush=True)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("--pack", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="only this many logs (a trial)")
    p.add_argument("--rules", default=HERE, help="folder of build_v10_labels.py and siblings")
    a = ap.parse_args(argv)
    rules(a.rules)
    build(a.pack, a.logs, a.maps, a.out, a.workers, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
