"""VAGT checker: predicted agents -> the NAVSIM observation that the scorer's own NC and TTC code runs on (the veto).

Layers
  1. agent geometry (numpy only; tests/test_vagt_checker_geo.py):  agents in the t0 EGO frame -> a per-step track (41 steps at 0.1 s, as the metric cache)
       mode "cv_heading"  constant-velocity forecast exactly as ttcveto/ttc_dump.py variant `a` (speed magnitude along the heading, flipped if the velocity points backwards)
       mode "cv_vel"      constant-velocity forecast along the velocity vector
       mode "fut"         the head's 8 x (dx, dy, dyaw) offsets at 0.5 s, linear between key frames (CV beyond the last)
       mode "gt_sc"       label-store `sc_fut/sc_mask` key frames at 0.5 s, linear between, ABSENT outside the observed span (what the scorer holds; C-OBS)
  2. NAVSIM objects (nuplan devkit; lazy import, NAVSIM venv): Agent / StaticObject per agent, an observation built like ttc_dump.mk_obs.
  3. NAVSIM's own NC / TTC loops: `nc_run`, `ttc_geometry`, `ttc_run` are LINE-FOR-LINE COPIES of the closures in E:/Projects/TanitAD-artifacts/ttcveto/ttc_dump.py (read-only
     source, MM-owned), themselves copies of navsim pdm_scorer.py:293-350 and :414-498.  Attribution: ttcveto/ttc_dump.py (REFe, 2026-11-29).  Do not edit one without the other.

Vision-only: nothing here reads ego state at inference except the t0 ego POSE needed to place agents in the world frame the cache lives in (the scorer's own frame), which is
the same pose the proposals are simulated from.  The head's outputs are the only agent information.
"""
from __future__ import annotations

import copy

import numpy as np

NSTEPS, DT = 41, 0.1                    # the metric cache observation: 41 maps at 0.1 s (0 .. 4.0 s)
KEY_DT = 0.5
CLS_NAMES = {0: "VEHICLE", 1: "PEDESTRIAN", 2: "BICYCLE", 3: "GENERIC_OBJECT"}                      # head classes (static -> GENERIC_OBJECT)
RAW_CLS_NAMES = {0: "VEHICLE", 1: "PEDESTRIAN", 2: "BICYCLE", 3: "TRAFFIC_CONE", 4: "BARRIER", 5: "CZONE_SIGN", 6: "GENERIC_OBJECT"}     # label-store classes
AGENT_CLS = (0, 1, 2)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================ 1. geometry
def agents_from_pred(pred: dict, b: int, tau: float) -> list:
    """predicted agents of batch element b with sigmoid(existence) > tau (torch pred dict of agent_head.VagtHead.forward)."""
    import torch
    p = torch.sigmoid(pred["presence_logit"][b]).detach().cpu().numpy()
    keep = np.nonzero(p > tau)[0]
    box, yv, vel = (pred[k][b].detach().cpu().numpy() for k in ("box", "yaw_vec", "vel"))
    cls = pred["cls_logits"][b].detach().cpu().numpy().argmax(-1)
    fut = pred["fut"][b].detach().cpu().numpy() if "fut" in pred else None
    out = []
    for q in keep:
        a = {"id": f"p{int(q):03d}", "cls": int(cls[q]), "box": (float(box[q, 0]), float(box[q, 1]), float(np.arctan2(yv[q, 0], yv[q, 1])), float(box[q, 2]), float(box[q, 3])),
             "vel": (float(vel[q, 0]), float(vel[q, 1])), "score": float(p[q])}
        if fut is not None:
            a["fut"] = fut[q]
        out.append(a)
    return out


def agents_from_labels(d: dict, raw_cls: bool = True) -> list:
    """agents from one label_lib.build_token dict (control use): ids are the hex track tokens of NAVSIM."""
    out = []
    for i in range(len(d["track"])):
        b = d["box"][i]
        out.append({"id": int(d["track"][i]).to_bytes(8, "little").hex(), "cls": int(d["cls"][i]), "box": (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])),
                    "vel": (float(b[6]), float(b[7])), "sc_fut": d["sc_fut"][i].astype(np.float64), "sc_mask": d["sc_mask"][i].astype(bool)})
    return out


def agent_track(a: dict, mode: str, n_steps: int = NSTEPS, dt: float = DT):
    """-> poses [n_steps, 3] (x, y, yaw) in the t0 ego frame and present [n_steps] bool."""
    x, y, yaw = a["box"][0], a["box"][1], a["box"][2]
    vx, vy = a["vel"]
    t = np.arange(n_steps) * dt
    pres = np.ones(n_steps, bool)
    moving = a["cls"] in AGENT_CLS
    if mode == "cv_heading":
        if moving:
            fwd = abs(wrap(yaw - np.arctan2(vy, vx))) < np.pi / 2
            th = yaw if fwd else wrap(yaw + np.pi)
            sp = float(np.hypot(vx, vy))
            d = np.array([np.cos(th), np.sin(th)]) * sp
        else:
            d = np.zeros(2)
        return np.stack([x + d[0] * t, y + d[1] * t, np.full(n_steps, yaw)], -1), pres
    if mode == "cv_vel":
        v = np.array([vx, vy]) if moving else np.zeros(2)
        return np.stack([x + v[0] * t, y + v[1] * t, np.full(n_steps, yaw)], -1), pres
    if mode == "fut":
        f = np.asarray(a["fut"], np.float64)                                    # [K, 3] offsets from the t0 pose
        K = len(f)
        key_t = np.arange(K + 1) * KEY_DT
        kx = np.concatenate([[x], x + f[:, 0]])
        ky = np.concatenate([[y], y + f[:, 1]])
        kh = np.unwrap(np.concatenate([[yaw], yaw + f[:, 2]]))
        px = np.interp(t, key_t, kx)
        py = np.interp(t, key_t, ky)
        ph = np.interp(t, key_t, kh)
        beyond = t > key_t[-1]
        if beyond.any() and moving:                                              # CV beyond the head's horizon, from the last key frame's finite difference
            v_last = (np.array([kx[-1] - kx[-2], ky[-1] - ky[-2]]) / KEY_DT) if K >= 1 else np.zeros(2)
            px[beyond] = kx[-1] + v_last[0] * (t[beyond] - key_t[-1])
            py[beyond] = ky[-1] + v_last[1] * (t[beyond] - key_t[-1])
        return np.stack([px, py, wrap(ph)], -1), pres
    if mode == "gt_sc":
        m = np.concatenate([[True], a["sc_mask"]])                              # k = 0 (t0) is observed by definition
        k_pose = np.concatenate([[[x, y, yaw]], a["sc_fut"]], 0)
        ok = np.arange(len(m))[m]
        if len(ok) == 1:                                                          # scorer quirk: a track observed once is frozen at every step (sc_* already holds it as present)
            return np.tile(k_pose[0], (n_steps, 1)), pres
        h = np.unwrap(k_pose[ok, 2])
        tk = t / KEY_DT
        px = np.interp(tk, ok, k_pose[ok, 0])
        py = np.interp(tk, ok, k_pose[ok, 1])
        ph = np.interp(tk, ok, h)
        pres = (tk >= ok[0]) & (tk <= ok[-1])
        return np.stack([px, py, wrap(ph)], -1), pres
    raise ValueError(f"mode {mode!r}")


def ego_to_world(poses: np.ndarray, ego_xyh) -> np.ndarray:
    """t0 ego frame -> world, yaw-only about the rear axle (navsim_scenario_utils.py:89-123; agentlab LABELS_REPORT): g = R(h) p + e."""
    ex, ey, eh = ego_xyh
    c, s = np.cos(eh), np.sin(eh)
    x, y, h = poses[..., 0], poses[..., 1], poses[..., 2]
    return np.stack([ex + c * x - s * y, ey + s * x + c * y, h + eh], -1)


def box_corners(cx, cy, h, l, w):
    c, s = np.cos(h), np.sin(h)
    return [(cx + c * a - s * b, cy + s * a + c * b) for a, b in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]


# ============================================================================================ 2. NAVSIM objects and observation
def make_object(a: dict, ego_xyh, timestamp_us: int = 0):
    """a NAVSIM tracked object (nuplan Agent for moving classes, StaticObject otherwise) at the t0 pose of agent dict `a` (world frame)."""
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    names = RAW_CLS_NAMES if a.get("raw_cls", True) and a["cls"] > 3 else CLS_NAMES
    ttype = TrackedObjectType[names.get(a["cls"], "GENERIC_OBJECT")]
    g = ego_to_world(np.array([[a["box"][0], a["box"][1], a["box"][2]]]), ego_xyh)[0]
    box = a["box"]
    h = box[5] if len(box) > 5 else 1.5
    ob = OrientedBox(StateSE2(float(g[0]), float(g[1]), float(g[2])), float(box[3]), float(box[4]), float(h))
    meta = SceneObjectMetadata(timestamp_us, str(a["id"]), None, str(a["id"]))
    if a["cls"] in AGENT_CLS:
        ex, ey, eh = ego_xyh
        vx, vy = a["vel"]
        c, s = np.cos(eh), np.sin(eh)
        return Agent(ttype, ob, StateVector2D(float(c * vx - s * vy), float(s * vx + c * vy)), meta)
    return StaticObject(ttype, ob, meta)


def build_observation(base, ego_xyh, agents: list, mode: str, *, keep_base_red_lights: bool = True):
    """a copy of the cache observation `base` whose occupancy maps / unique objects hold ONLY `agents` (+ the base's red-light polygons).
    Same construction as ttc_dump.mk_obs; collided_track_ids kept from `base` (== [])."""
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
    from shapely.geometry import Polygon
    NM = len(base._occupancy_maps)
    uq, polys = {}, [dict() for _ in range(NM)]
    RL = base.red_light_token
    if keep_base_red_lights:
        for t in range(NM):
            for k in base._occupancy_maps[t].tokens:
                if RL in k:
                    polys[t][k] = base._occupancy_maps[t][k]
        for k, v in base.unique_objects.items():
            if RL in k:
                uq[k] = v
    for a in agents:
        tr, pres = agent_track(a, mode, NM)
        w = ego_to_world(tr, ego_xyh)
        key = str(a["id"])
        uq[key] = make_object(a, ego_xyh)
        l, wd = a["box"][3], a["box"][4]
        for t in range(NM):
            if pres[t]:
                polys[t][key] = Polygon(box_corners(w[t, 0], w[t, 1], w[t, 2], l, wd))
    o = copy.copy(base)
    maps = []
    for d in polys:
        ks = list(d.keys())
        g = np.empty(len(ks), dtype=object)
        for j, k in enumerate(ks):
            g[j] = d[k]
        maps.append(PDMOccupancyMap(ks, g))
    o._occupancy_maps = maps
    o._unique_objects = uq
    return o


def _need_bool(mapfree):
    if not isinstance(mapfree, bool):
        raise TypeError(f"mapfree must be an explicit bool, got {mapfree!r}")


class _MapStub:
    """CTRL-NOMAP stand-in for a scorer map object: ANY use raises (attribute, item, call, iteration, truth value)."""

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def _boom(self, *a, **k):
        raise AssertionError(f"CTRL-NOMAP: the scorer's map object {object.__getattribute__(self, '_name')!r} was touched")

    def __getattribute__(self, k):
        if k in ("_boom", "_name"):
            return object.__getattribute__(self, k)
        return object.__getattribute__(self, "_boom")()

    __getitem__ = __setitem__ = __call__ = __iter__ = __len__ = __bool__ = __contains__ = __array__ = _boom


def forbid_map(sc):
    """CTRL-NOMAP: a shallow copy of the (reset) scorer whose map-derived members `_drivable_area_map` and `_ego_areas` are stubs that raise on any access."""
    s2 = copy.copy(sc)
    s2._drivable_area_map = _MapStub("_drivable_area_map")
    s2._ego_areas = _MapStub("_ego_areas")
    return s2


# ============================================================================================ 3. NAVSIM's own NC / TTC loops (copies of ttcveto/ttc_dump.py closures)
def nc_run(sc, obs, *, mapfree):
    """Line-for-line copy of PDMScorer._calculate_no_at_fault_collision (pdm_scorer.py:293-350); records the first at-fault step.  (ttc_dump.py nc_run)
    `mapfree` is REQUIRED (no default; card D1 / B3).  True = MF-T: `multi = True` and `sc._ego_areas` is never read (mirrors ttcveto/mft/ttc_dump_mft.py:125); every arm that is read uses True.
    False = the scorer's own map logic, for the label-side `vis` definition, CTRL-GT0 and CTRL-MONO (i) only."""
    _need_bool(mapfree)
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    from nuplan.planning.metrics.utils.collision_utils import CollisionType
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
    n = sc._num_proposals
    nc = np.ones(n)
    ft = np.full(n, -1, np.int16)
    proposal_collided_track_ids = {i: copy.deepcopy(obs.collided_track_ids) for i in range(n)}
    for t in range(41):
        inter = obs[t].query(sc._ego_polygons[:, t], predicate="intersects")
        if len(inter) == 0:
            continue
        for pi, gi in zip(inter[0], inter[1]):
            token = obs[t].tokens[gi]
            if (obs.red_light_token in token) or (token in proposal_collided_track_ids[pi]):
                continue
            multi = True if mapfree else (sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA])
            o = obs.unique_objects[token]
            ctype = get_collision_type(sc._states[pi, t], sc._ego_polygons[pi, t], o, obs[t][token])
            front_stop = ctype in (CollisionType.ACTIVE_FRONT_COLLISION, CollisionType.STOPPED_TRACK_COLLISION)
            lat = ctype == CollisionType.ACTIVE_LATERAL_COLLISION
            if front_stop or (multi and lat):
                s = 0.0 if o.tracked_object_type in AGENT_TYPES else 0.5
                nc[pi] = min(nc[pi], s)
                if ft[pi] < 0 or t < ft[pi]:
                    ft[pi] = t
            else:
                proposal_collided_track_ids[pi].append(token)
    return nc, ft


def ttc_geometry(sc):
    """(ttc_dump.py ttc_geometry; pdm_scorer.py:427-454): projection geometry, independent of the observation."""
    from shapely import creation
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import BBCoordsIndex, StateIndex
    future_time_idcs = np.arange(0, 10, 3)
    n_future_steps = len(future_time_idcs)
    coords_exterior = sc._ego_coords.copy()
    coords_exterior[:, :, BBCoordsIndex.CENTER, :] = coords_exterior[:, :, BBCoordsIndex.FRONT_LEFT, :]
    coords_exterior_time_steps = np.repeat(coords_exterior[:, :, None], n_future_steps, axis=2)
    speeds = np.hypot(sc._states[..., StateIndex.VELOCITY_X], sc._states[..., StateIndex.VELOCITY_Y])
    dxy_per_s = np.stack([np.cos(sc._states[..., StateIndex.HEADING]) * speeds, np.sin(sc._states[..., StateIndex.HEADING]) * speeds], axis=-1)
    for idx, future_time_idx in enumerate(future_time_idcs):
        delta_t = float(future_time_idx) * sc.proposal_sampling.interval_length
        coords_exterior_time_steps[:, :, idx] = coords_exterior_time_steps[:, :, idx] + dxy_per_s[:, :, None] * delta_t
    polygons = creation.polygons(coords_exterior_time_steps)
    return future_time_idcs, speeds, polygons


def ttc_run(sc, obs, geo, *, mapfree):
    """Line-for-line copy of PDMScorer._calculate_ttc (pdm_scorer.py:414-498); first infraction step recorded.  (ttc_dump.py ttc_run, detail=False)
    `mapfree` REQUIRED, as nc_run.  True = MF-T: `multi = True` (ttc_dump_mft.py:173), so the `or` short-circuits and `sc._drivable_area_map.is_in_layer(INTERSECTION)` is never evaluated (:179)."""
    _need_bool(mapfree)
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import is_agent_ahead, is_agent_behind
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex, StateIndex
    future_time_idcs, speeds, polygons = geo
    n = sc._num_proposals
    ttc_scores = np.ones(n, dtype=np.float64)
    tf = np.full(n, -1, np.int16)
    temp_collided_track_ids = {i: copy.deepcopy(obs.collided_track_ids) for i in range(n)}
    for time_idx in range(sc.proposal_sampling.num_poses + 1):
        for step_idx, future_time_idx in enumerate(future_time_idcs):
            current_time_idx = time_idx + future_time_idx
            polygons_at_time_step = polygons[:, time_idx, step_idx]
            intersecting = obs[current_time_idx].query(polygons_at_time_step, predicate="intersects")
            if len(intersecting) == 0:
                continue
            for pi, gi in zip(intersecting[0], intersecting[1]):
                token = obs[current_time_idx].tokens[gi]
                if ((obs.red_light_token in token) or (token in temp_collided_track_ids[pi]) or (speeds[pi, time_idx] < sc._config.stopped_speed_threshold)):
                    continue
                multi = True if mapfree else (sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA])
                ego_rear_axle = StateSE2(*sc._states[pi, time_idx, StateIndex.STATE_SE2])
                centroid = obs[current_time_idx][token].centroid
                track_heading = obs.unique_objects[token].box.center.heading
                track_state = StateSE2(centroid.x, centroid.y, track_heading)
                ahead = is_agent_ahead(ego_rear_axle, track_state)
                if ahead or ((multi or sc._drivable_area_map.is_in_layer(ego_rear_axle.point, layer=SemanticMapLayer.INTERSECTION)) and not is_agent_behind(ego_rear_axle, track_state)):
                    ttc_scores[pi] = np.minimum(ttc_scores[pi], 0.0)
                    if tf[pi] < 0 or time_idx < tf[pi]:
                        tf[pi] = time_idx
                else:
                    temp_collided_track_ids[pi].append(token)
    return ttc_scores, tf


def veto_keep(nc: np.ndarray, ttc: np.ndarray) -> np.ndarray:
    """True = the proposal survives the veto (neither an at-fault collision nor a TTC infraction against the predicted agents)."""
    return (np.asarray(nc) > 0.0) & (np.asarray(ttc) > 0.0)
