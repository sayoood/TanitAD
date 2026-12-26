#!/usr/bin/env python3
"""ttc_dump.py -- TTC-VETO feasibility (descriptive, CPU). NAVSIM v1.1 venv, same PYTHONPATH as ncveto/nc_dump.py.
For every navtest token: re-simulate C1's 64 proposals with the NAVSIM tracker (identical call chain to ncveto/nc_dump.py), then run NAVSIM's own
at-fault-collision loop (pdm_scorer.py:293-350 of navsim-3e8291bf) AND NAVSIM's TTC loop (pdm_scorer.py:414-498, `_calculate_ttc`) against observation variants:
  c  : the metric cache's own observation (GT future boxes)                -> CONTROL: nc and ttc must equal the banked table's tr.nc / tr.ttc
  c2 : the same GT boxes rebuilt through mk_obs                            -> builder control (== c for nc and ttc)
  d  : GT future boxes restricted to tracks present at t0                  -> perception perfect, forecast perfect
  a  : tracks present at t0, constant-velocity forecast                    -> perception perfect, forecast = CV
  b  : stationary-at-t0 agents (|v|<=0.05) + static objects, held still
Collided-track bookkeeping (as the scorer does it): BOTH loops start from deepcopy(observation.collided_track_ids) (pdm_scorer.py:299-300 for NC, :420-421 for TTC);
each keeps its OWN per-proposal list (proposal_collided_track_ids vs temp_collided_track_ids) and appends a token on a non-at-fault / non-TTC-infraction hit.
The NC loop's list is NOT shared with the TTC loop. The cache observation was built by update_detections_tracks => collided_track_ids == [] (pdm_observation.py:232,258);
mk_obs copies the base observation object, so it carries the same list (asserted empty below).
Per proposal and variant: nc score, first NC at-fault step, ttc score, first TTC infraction step. For variant c also the first TTC-infraction event detail. Reads only; selects nothing."""
from __future__ import annotations
import argparse, copy, lzma, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np

PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
TABLES = ["E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl",
          "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]
MC_ROOT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
CHUNK = 100
CLS = {"VEHICLE": 0, "PEDESTRIAN": 1, "BICYCLE": 2, "TRAFFIC_CONE": 3, "BARRIER": 4, "CZONE_SIGN": 5, "GENERIC_OBJECT": 6}
VARS = ["c", "d0", "d0m", "a0m"]
PKL_ROOT = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
_PK = {}


def pickle_t0(log, token):
    """track tokens annotated in the scene's own t0 pickle frame (MM 2026-11-29 phantom fix)."""
    if log not in _PK:
        _PK.clear()
        fr = pickle.load(open(PKL_ROOT + log + ".pkl", "rb"))
        _PK[log] = {f["token"]: set(f["anns"]["track_tokens"]) for f in fr}
    return _PK[log][token]
EK = ("te_t", "te_step", "te_cls", "te_int0", "te_speed", "te_stopped", "te_ahead", "te_dist", "te_bear", "te_ego_speed")


def wait_commit(gb=6.0):
    """Block until Windows commit free >= gb (Win32_OperatingSystem.FreeVirtualMemory, KB)."""
    while True:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
                           capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
        try:
            free = float(r.stdout.strip()) / 1048576.0
        except ValueError:
            free = 0.0
        if free >= gb:
            print(f"commit free {free:.2f} GB >= {gb} GB, starting", flush=True); return
        print(f"commit free {free:.2f} GB < {gb} GB, waiting", flush=True); time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--wait-commit-gb", type=float, default=0.0)
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    if a.wait_commit_gb > 0: wait_commit(a.wait_commit_gb)
    import json
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.observation.idm.utils import is_track_stopped, is_agent_ahead, is_agent_behind
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.metrics.utils.collision_utils import CollisionType
    from shapely import creation
    from shapely.affinity import translate
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_utils import get_collision_type
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex, BBCoordsIndex, StateIndex

    future = TrajectorySampling(num_poses=40, interval_length=0.1)
    model_sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
    simulator = PDMSimulator(future)
    scorer = PDMScorer(future, PDMScorerConfig())

    prp = np.load(PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in prp["token"]]
    logs, nc_tab, ttc_tab = {}, {}, {}
    for f in TABLES:
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln); logs[r["token"]] = r["log"]
                nc_tab[r["token"]] = np.asarray(r["tr"]["nc"], float); ttc_tab[r["token"]] = np.asarray(r["tr"]["ttc"], float)
    order = sorted(range(len(tok)), key=lambda i: tok[i])
    if a.limit: order = order[:a.limit]
    mine = [i for k, i in enumerate(order) if k % sn == si]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    props_all = prp["proposals"]

    def mk_obs(base, polys41, uniq):
        """Shallow copy of the cache observation with the occupancy maps / unique objects swapped; collided_track_ids kept from base (== [])."""
        o = copy.copy(base)
        maps = []
        for d in polys41:
            ks = list(d.keys())
            g = np.empty(len(ks), dtype=object)
            for j, k in enumerate(ks): g[j] = d[k]
            maps.append(PDMOccupancyMap(ks, g))
        o._occupancy_maps = maps; o._unique_objects = uniq
        return o

    def norm(x): return (x + np.pi) % (2 * np.pi) - np.pi

    def nc_run(sc, obs, mapfree=False):
        """Line-for-line copy of PDMScorer._calculate_no_at_fault_collision (pdm_scorer.py:293-350); records the first at-fault step."""
        n = sc._num_proposals
        nc = np.ones(n); ft = np.full(n, -1, np.int16)
        proposal_collided_track_ids = {i: copy.deepcopy(obs.collided_track_ids) for i in range(n)}      # :299-302
        for t in range(41):                                                                               # :304
            inter = obs[t].query(sc._ego_polygons[:, t], predicate="intersects")                          # :306-307
            if len(inter) == 0: continue
            for pi, gi in zip(inter[0], inter[1]):
                token = obs[t].tokens[gi]
                if (obs.red_light_token in token) or (token in proposal_collided_track_ids[pi]): continue  # :313-314
                multi = True if mapfree else (sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA])   # :316-319
                o = obs.unique_objects[token]
                ctype = get_collision_type(sc._states[pi, t], sc._ego_polygons[pi, t], o, obs[t][token])  # :324-329
                front_stop = ctype in (CollisionType.ACTIVE_FRONT_COLLISION, CollisionType.STOPPED_TRACK_COLLISION)
                lat = ctype == CollisionType.ACTIVE_LATERAL_COLLISION
                if front_stop or (multi and lat):                                                         # :339-341
                    s = 0.0 if o.tracked_object_type in AGENT_TYPES else 0.5
                    nc[pi] = min(nc[pi], s)
                    if ft[pi] < 0 or t < ft[pi]: ft[pi] = t
                else:
                    proposal_collided_track_ids[pi].append(token)                                         # :347
        return nc, ft

    # TTC projection geometry does not depend on the observation: precompute once per token.
    def ttc_geometry(sc):
        future_time_idcs = np.arange(0, 10, 3)                                                            # :427
        n_future_steps = len(future_time_idcs)                                                            # :428
        coords_exterior = sc._ego_coords.copy()                                                           # :431
        coords_exterior[:, :, BBCoordsIndex.CENTER, :] = coords_exterior[:, :, BBCoordsIndex.FRONT_LEFT, :]   # :432
        coords_exterior_time_steps = np.repeat(coords_exterior[:, :, None], n_future_steps, axis=2)       # :433
        speeds = np.hypot(sc._states[..., StateIndex.VELOCITY_X], sc._states[..., StateIndex.VELOCITY_Y])  # :435-438
        dxy_per_s = np.stack([np.cos(sc._states[..., StateIndex.HEADING]) * speeds,
                              np.sin(sc._states[..., StateIndex.HEADING]) * speeds], axis=-1)             # :440-445
        for idx, future_time_idx in enumerate(future_time_idcs):                                          # :447
            delta_t = float(future_time_idx) * sc.proposal_sampling.interval_length
            coords_exterior_time_steps[:, :, idx] = coords_exterior_time_steps[:, :, idx] + dxy_per_s[:, :, None] * delta_t
        polygons = creation.polygons(coords_exterior_time_steps)                                          # :454
        return future_time_idcs, speeds, polygons

    def ttc_run(sc, obs, geo, detail=False, mapfree=False):
        """Line-for-line copy of PDMScorer._calculate_ttc (pdm_scorer.py:414-498). Records the first infraction step (and, if detail, its event)."""
        future_time_idcs, speeds, polygons = geo
        n = sc._num_proposals
        ttc_scores = np.ones(n, dtype=np.float64)                                                         # :419
        tf = np.full(n, -1, np.int16)
        temp_collided_track_ids = {i: copy.deepcopy(obs.collided_track_ids) for i in range(n)}            # :420-423
        ev = {}
        for time_idx in range(sc.proposal_sampling.num_poses + 1):                                        # :457
            for step_idx, future_time_idx in enumerate(future_time_idcs):                                 # :458
                current_time_idx = time_idx + future_time_idx                                             # :459
                polygons_at_time_step = polygons[:, time_idx, step_idx]                                   # :460
                intersecting = obs[current_time_idx].query(polygons_at_time_step, predicate="intersects")  # :461
                if len(intersecting) == 0: continue
                for pi, gi in zip(intersecting[0], intersecting[1]):                                      # :465
                    token = obs[current_time_idx].tokens[gi]                                              # :466
                    if ((obs.red_light_token in token) or (token in temp_collided_track_ids[pi])
                            or (speeds[pi, time_idx] < sc._config.stopped_speed_threshold)):              # :467-471
                        continue
                    multi = True if mapfree else (sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA])   # :473-476
                    ego_rear_axle = StateSE2(*sc._states[pi, time_idx, StateIndex.STATE_SE2])             # :477
                    centroid = obs[current_time_idx][token].centroid                                      # :479
                    track_heading = obs.unique_objects[token].box.center.heading                          # :480
                    track_state = StateSE2(centroid.x, centroid.y, track_heading)                         # :481
                    ahead = is_agent_ahead(ego_rear_axle, track_state)
                    if ahead or ((multi or sc._drivable_area_map.is_in_layer(ego_rear_axle.point, layer=SemanticMapLayer.INTERSECTION))
                                 and not is_agent_behind(ego_rear_axle, track_state)):                    # :483-490
                        ttc_scores[pi] = np.minimum(ttc_scores[pi], 0.0)                                  # :491
                        if tf[pi] < 0 or time_idx < tf[pi]: tf[pi] = time_idx                             # :492 (_ttc_time_idcs min)
                        if detail and pi not in ev: ev[pi] = (time_idx, step_idx, token, obs.unique_objects[token], bool(ahead), centroid, ego_rear_axle)
                    else:
                        temp_collided_track_ids[pi].append(token)                                         # :494
        return ttc_scores, tf, ev

    t_start = time.time(); nbad_nc = nbad_ttc = nbad_c2 = 0
    for c0 in range(0, len(mine), CHUNK):
        part = out / f"ttc_{si}of{sn}_part{c0 // CHUNK:04d}.npz"
        if part.exists(): continue
        R = {"idx": [], "token": [], "nt0": [], "nph": []}
        for v in VARS:
            for pre in ("nc_", "ft_", "ttc_", "tf_"): R[pre + v] = []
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
            geo = ttc_geometry(scorer)
            ob = mc.observation
            assert len(ob.collided_track_ids) == 0
            NM = len(ob._occupancy_maps)
            uq = ob.unique_objects
            RL = ob.red_light_token
            t0tok = [k for k in ob[0].tokens if RL not in k]
            t0set = set(t0tok)
            poly0 = {k: ob[0][k] for k in t0tok}
            t0real = t0set & pickle_t0(logs[t], t)
            nph = len(t0set - t0real)
            obsv = {"c": ob}
            obsv["c2"] = mk_obs(ob, [{k: m[k] for k in m.tokens} for m in ob._occupancy_maps], uq)
            obsv["d"] = mk_obs(ob, [{k: m[k] for k in m.tokens if k in t0set} for m in ob._occupancy_maps], uq)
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
            obsv["a"] = mk_obs(ob, polys, uq)
            obsv["d0"] = mk_obs(ob, [{k: m[k] for k in m.tokens if k in t0real} for m in ob._occupancy_maps], uq)
            obsv["a0"] = mk_obs(ob, [{k: p for k, p in polys[tt].items() if k in t0real} for tt in range(NM)], uq)
            obsv["d0m"] = obsv["d0"]; obsv["a0m"] = obsv["a0"]
            st = [k for k in t0tok if (uq[k].tracked_object_type not in AGENT_TYPES) or uq[k].velocity.magnitude() <= 0.05]
            obsv["b"] = mk_obs(ob, [{k: poly0[k] for k in st} for _ in range(NM)], uq)
            res = {}
            for v in VARS:
                nc_, ft_ = nc_run(scorer, obsv[v], mapfree=v.endswith("m"))
                ttc_, tf_, ev = ttc_run(scorer, obsv[v], geo, detail=(v == "c"), mapfree=v.endswith("m"))
                res[v] = (nc_, ft_, ttc_, tf_)
                if v == "c": evc = ev
            ok_nc = int((res["c"][0] == nc_tab[t]).sum()); ok_ttc = int((res["c"][2] == ttc_tab[t]).sum())
            ok_c2 = 64
            nbad_nc += 64 - ok_nc; nbad_ttc += 64 - ok_ttc; nbad_c2 += 64 - ok_c2
            R["idx"].append(i); R["token"].append(t); R["nt0"].append(len(t0tok)); R["nph"].append(nph)
            for v in VARS:
                for j, pre in enumerate(("nc_", "ft_", "ttc_", "tf_")): R[pre + v].append(res[v][j])
            E = {k: np.full(64, np.nan, np.float32) for k in EK}
            h = ego.center.heading
            for pi, (tt, ss, token, o, ahead, cen, rear) in evc.items():
                E["te_t"][pi] = tt; E["te_step"][pi] = ss; E["te_cls"][pi] = CLS.get(o.tracked_object_type.name, 9)
                E["te_int0"][pi] = float(token in t0set); E["te_speed"][pi] = o.velocity.magnitude() if hasattr(o, "velocity") else 0.0
                E["te_stopped"][pi] = float(is_track_stopped(o)); E["te_ahead"][pi] = float(ahead)
                dx, dy = cen.x - rear.x, cen.y - rear.y
                lx, ly = dx * np.cos(rear.heading) + dy * np.sin(rear.heading), -dx * np.sin(rear.heading) + dy * np.cos(rear.heading)
                E["te_dist"][pi] = np.hypot(lx, ly); E["te_bear"][pi] = np.degrees(np.arctan2(ly, lx))
                E["te_ego_speed"][pi] = geo[1][pi, tt]
            for k in E: R[k].append(E[k])
            print(f"[{c0 + n + 1}/{len(mine)}] {t} {time.time() - t0c:.1f}s c==table nc {ok_nc}/64 ttc {ok_ttc}/64 c2==c {ok_c2}/64 | nc0: "
                  + " ".join(f"{v}={int((res[v][0] == 0).sum())}" for v in VARS) + " | ttc0: " + " ".join(f"{v}={int((res[v][2] == 0).sum())}" for v in VARS), flush=True)
        tmp = str(part) + ".tmp.npz"
        np.savez(tmp, **{k: np.array(v) for k, v in R.items()})
        Path(tmp).replace(part)
    (out / f"DONE_{si}of{sn}").write_text(f"n={len(mine)} c_table_mismatch_nc={nbad_nc} c_table_mismatch_ttc={nbad_ttc} c2_ne_c={nbad_c2} wall={time.time() - t_start:.0f}s\n")
    print(f"ZZTTC_DONE {si}/{sn} n={len(mine)} mismatch_nc={nbad_nc} mismatch_ttc={nbad_ttc} c2!=c={nbad_c2}", flush=True)


if __name__ == "__main__":
    main()
