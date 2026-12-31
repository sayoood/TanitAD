#!/usr/bin/env python3
"""nc_dump.py -- NC-VETO feasibility (descriptive, CPU). Runs in the NAVSIM v1.1 venv (same PYTHONPATH as trk_dump_c1.py).
For every navtest token: re-simulate C1's 64 proposals with NAVSIM's tracker (identical call chain to trk_dump_c1.py), then run
NAVSIM's own at-fault-collision logic (pdm_scorer.py:293-358 of navsim-3e8291bf) against several OBSERVATIONS:
  c   : the metric cache's own observation (GT future boxes)           -> must reproduce the table's tr.nc exactly (control)
  c2  : GT future boxes rebuilt through update_detections_tracks       -> control for the rebuild path (== c)
  d   : GT future boxes, restricted to tracks present at t0             -> perception perfect, forecast perfect
  a   : tracks present at t0, constant-velocity forecast (PDMObservation.update) -> perception perfect, forecast = CV
  b   : stationary-at-t0 agents (|v|<=0.05) + static objects, held still
  b2  : agents with |v|<=0.5 held still (velocity zeroed) + static objects
Per proposal it stores nc score + first at-fault step per variant; for variant c it also stores the first AGENT at-fault event detail.
Reads only; selects nothing."""
from __future__ import annotations
import argparse, copy, lzma, pickle, sys, time
from pathlib import Path
import numpy as np

PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
TABLES = ["E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl",
          "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]
MC_ROOT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
CHUNK = 100
CLS = {"VEHICLE": 0, "PEDESTRIAN": 1, "BICYCLE": 2, "TRAFFIC_CONE": 3, "BARRIER": 4, "CZONE_SIGN": 5, "GENERIC_OBJECT": 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    import json
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES, TrackedObjectType
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.observation.idm.utils import is_track_stopped
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
    from nuplan.planning.metrics.utils.collision_utils import CollisionType

    future = TrajectorySampling(num_poses=40, interval_length=0.1)
    model_sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
    simulator = PDMSimulator(future)
    scorer = PDMScorer(future, PDMScorerConfig())
    CT = {CollisionType.ACTIVE_FRONT_COLLISION: 0, CollisionType.STOPPED_TRACK_COLLISION: 1, CollisionType.ACTIVE_LATERAL_COLLISION: 2,
          CollisionType.ACTIVE_REAR_COLLISION: 3, CollisionType.STOPPED_EGO_COLLISION: 4}

    prp = np.load(PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in prp["token"]]
    logs, nc_tab = {}, {}
    for f in TABLES:
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln); logs[r["token"]] = r["log"]; nc_tab[r["token"]] = np.asarray(r["tr"]["nc"], float)
    order = sorted(range(len(tok)), key=lambda i: tok[i])
    if a.limit: order = order[:a.limit]
    mine = [i for k, i in enumerate(order) if k % sn == si]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    props_all = prp["proposals"]
    VARS = ["c", "c2", "d", "a", "b", "b2"]
    EK = ("e_t", "e_cls", "e_ctype", "e_speed", "e_int0", "e_dist", "e_bear", "e_stopped", "e_multi", "e_x", "e_y")

    from shapely.affinity import translate
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap

    def mk_obs(base, polys41, uniq):
        """polys41: list of 41 dicts token->polygon. Shallow copy of the cache observation with maps/unique objects swapped."""
        o = copy.copy(base)
        maps = []
        for d in polys41:
            ks = list(d.keys())
            g = np.empty(len(ks), dtype=object)
            for j, k in enumerate(ks): g[j] = d[k]
            maps.append(PDMOccupancyMap(ks, g))
        o._occupancy_maps = maps; o._collided_track_ids = []; o._unique_objects = uniq
        return o

    def norm(x): return (x + np.pi) % (2 * np.pi) - np.pi

    def nc_run(sc, obs, detail=False):
        n = sc._num_proposals
        nc = np.ones(n); ft = np.full(n, -1, np.int16)
        collided = {i: list(obs.collided_track_ids) for i in range(n)}
        ev = {}
        for t in range(41):
            inter = obs[t].query(sc._ego_polygons[:, t], predicate="intersects")
            if len(inter) == 0: continue
            for pi, gi in zip(inter[0], inter[1]):
                token = obs[t].tokens[gi]
                if (obs.red_light_token in token) or (token in collided[pi]): continue
                multi = sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA]
                o = obs.unique_objects[token]
                ctype = get_collision_type(sc._states[pi, t], sc._ego_polygons[pi, t], o, obs[t][token])
                front_stop = ctype in (CollisionType.ACTIVE_FRONT_COLLISION, CollisionType.STOPPED_TRACK_COLLISION)
                lat = ctype == CollisionType.ACTIVE_LATERAL_COLLISION
                if front_stop or (multi and lat):
                    s = 0.0 if o.tracked_object_type in AGENT_TYPES else 0.5
                    nc[pi] = min(nc[pi], s)
                    if ft[pi] < 0 or t < ft[pi]: ft[pi] = t
                    if detail and s == 0.0 and pi not in ev:
                        ev[pi] = (t, token, ctype, o, bool(multi))
                else:
                    collided[pi].append(token)
        return nc, ft, ev

    t_start = time.time(); nbad = 0
    for c0 in range(0, len(mine), CHUNK):
        part = out / f"nc_{si}of{sn}_part{c0 // CHUNK:04d}.npz"
        if part.exists(): continue
        R = {"idx": [], "token": [], "nt0": [], "nt0_stat": []}
        for v in VARS: R["nc_" + v] = []; R["ft_" + v] = []
        for k in EK: R[k] = []
        for n, i in enumerate(mine[c0:c0 + CHUNK]):
            t0c = time.time(); t = tok[i]
            mc = pickle.loads(lzma.decompress(open(Path(MC_ROOT) / logs[t] / "unknown" / t / "metric_cache.pkl", "rb").read()))
            ego = mc.ego_state
            props = props_all[i].astype(np.float64)
            timesteps = _get_fixed_timesteps(ego, model_sampling.time_horizon, model_sampling.interval_length)
            arrs = []
            for p in props:
                absolute = relative_to_absolute_poses(ego.rear_axle, [StateSE2.deserialize(q) for q in p])
                agents = [_se2_vel_acc_to_ego_state(s, [0.0, 0.0], [0.0, 0.0], ts, ego.car_footprint.vehicle_parameters) for s, ts in zip(absolute, timesteps)]
                arrs.append(get_trajectory_as_array(InterpolatedTrajectory([ego] + agents), future, ego.time_point))
            sim = simulator.simulate_proposals(np.stack(arrs), ego)
            scorer._reset(sim, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map)
            scorer._calculate_ego_area()
            ob = mc.observation
            NM = len(ob._occupancy_maps)
            uq = ob.unique_objects
            RL = ob.red_light_token
            t0tok = [k for k in ob[0].tokens if RL not in k]
            t0set = set(t0tok)
            cur = [uq[k] for k in t0tok]
            poly0 = {k: ob[0][k] for k in t0tok}
            res = {}
            res["c"] = nc_run(scorer, ob, detail=True)
            res["c2"] = nc_run(scorer, mk_obs(ob, [{k: m[k] for k in m.tokens} for m in ob._occupancy_maps], uq))   # rebuild-path control (must == c)
            # d: GT future, only tracks present at t0
            res["d"] = nc_run(scorer, mk_obs(ob, [{k: m[k] for k in m.tokens if k in t0set} for m in ob._occupancy_maps], uq))
            # a: constant-velocity forecast from t0 (PDMObjectManager.add_object heading rule), objects at their t0 polygon
            polys = [dict() for _ in range(NM)]
            for k in t0tok:
                o = uq[k]
                if o.tracked_object_type in AGENT_TYPES:
                    v = o.velocity
                    fwd = abs(norm(o.center.heading - np.arctan2(v.y, v.x))) < np.pi / 2
                    th = o.center.heading if fwd else norm(o.center.heading + np.pi)
                    dxy = np.array([np.cos(th), np.sin(th)]) * v.magnitude()
                else:
                    dxy = np.zeros(2)
                for tt in range(NM):
                    polys[tt][k] = translate(poly0[k], dxy[0] * tt * 0.1, dxy[1] * tt * 0.1) if dxy.any() else poly0[k]
            res["a"] = nc_run(scorer, mk_obs(ob, polys, uq))
            # b: stationary (|v|<=0.05, i.e. NAVSIM is_track_stopped) agents + static objects, held still
            st = [k for k in t0tok if (uq[k].tracked_object_type not in AGENT_TYPES) or uq[k].velocity.magnitude() <= 0.05]
            res["b"] = nc_run(scorer, mk_obs(ob, [{k: poly0[k] for k in st} for _ in range(NM)], uq))
            # b2: |v|<=0.5 held still, velocity zeroed (so NAVSIM classes them STOPPED_TRACK)
            st2 = [k for k in t0tok if (uq[k].tracked_object_type not in AGENT_TYPES) or uq[k].velocity.magnitude() <= 0.5]
            uq2 = dict(uq)
            for k in st2:
                if uq[k].tracked_object_type in AGENT_TYPES:
                    o2 = copy.copy(uq[k]); o2._velocity = StateVector2D(0.0, 0.0); uq2[k] = o2
            res["b2"] = nc_run(scorer, mk_obs(ob, [{k: poly0[k] for k in st2} for _ in range(NM)], uq2))
            stat = st
            ok = int((res["c"][0] == nc_tab[t]).sum()); nbad += 64 - ok
            R["idx"].append(i); R["token"].append(t)
            for v in VARS: R["nc_" + v].append(res[v][0]); R["ft_" + v].append(res[v][1])
            E = {k: np.full(64, np.nan, np.float32) for k in EK}
            for pi, (tt, token, ctype, o, multi) in res["c"][2].items():
                E["e_t"][pi] = tt; E["e_cls"][pi] = CLS.get(o.tracked_object_type.name, 9); E["e_ctype"][pi] = CT.get(ctype, 9)
                E["e_speed"][pi] = o.velocity.magnitude() if hasattr(o, "velocity") else 0.0
                E["e_int0"][pi] = float(token in t0set); E["e_stopped"][pi] = float(is_track_stopped(o)); E["e_multi"][pi] = float(multi)
                dx, dy = o.center.x - ego.center.x, o.center.y - ego.center.y
                h = ego.center.heading
                lx, ly = dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)
                E["e_dist"][pi] = np.hypot(lx, ly); E["e_bear"][pi] = np.degrees(np.arctan2(ly, lx)); E["e_x"][pi] = lx; E["e_y"][pi] = ly
            for k in E: R[k].append(E[k])
            R["nt0"].append(len(cur)); R["nt0_stat"].append(len(stat))
            print(f"[{c0 + n + 1}/{len(mine)}] {t} {time.time() - t0c:.1f}s c==table {ok}/64 nc0: " + " ".join(f"{v}={int((res[v][0] == 0).sum())}" for v in VARS), flush=True)
        tmp = str(part) + ".tmp.npz"
        np.savez(tmp, **{k: np.array(v) for k, v in R.items()})
        Path(tmp).replace(part)
    (out / f"DONE_{si}of{sn}").write_text(f"n={len(mine)} c_table_mismatch={nbad} wall={time.time() - t_start:.0f}s\n")
    print(f"ZZNC_DONE {si}/{sn} n={len(mine)} mismatch={nbad}", flush=True)


if __name__ == "__main__":
    main()
