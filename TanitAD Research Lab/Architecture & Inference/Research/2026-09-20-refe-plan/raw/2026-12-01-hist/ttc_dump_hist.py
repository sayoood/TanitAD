#!/usr/bin/env python3
"""ttc_dump_hist.py -- PREREG_HIST (ttcveto/hist/PREREG_HIST.md, frozen sha256 ed0c7918355586d7a41e7361511853bcf442541895625dc7ad627be33f3b5249).
A COPY of ttcveto/mft/ttc_dump_mft.py (source sha256 ed4ba45d8d6a8819f4c3bf48bf925ac6c00fcc8042d91704dcf77e4ebbb177b8), extended with the history variants
h1m, h2m and the PREREG s3 control variants. NAVSIM v1.1 venv. Variants run per token (C1's 64 proposals; all but c are MAP-FREE, as a0m / d0m in the F2 dump):
  c       : the metric cache's own observation                                  -> CTRL-H-C (nc/ttc == banked table)
  d0m     : tracks annotated in the t0 pickle frame (t0real), TRUE future        -> reference (re-dumped; CTRL-H-REF vs banked F2 in the analyser)
  a0m     : t0real agents, constant velocity with the TRUE t0 velocity (a0)      -> reference (re-dumped; CTRL-H-REF)
  h1m     : t0real agents, CV with v = (p(t0)-p(t0-0.5))/0.5 from the pickle GT centres, box translated not rotated; track absent at t0-0.5 -> a0m forecast
  h2m     : CTRA from p(t0-1.0), p(t0-0.5), p(t0) (explicit Euler, 0.1 s step: s_k=max(|v_b|+s'*0.1k,0), theta_k=theta_b+w*0.1k, p_{k+1}=p_k+s_k*0.1*(cos,sin)(theta_k));
            box translated and rotated about its t0 centre by w*0.1k; |v_b|<0.2 -> w=0; absent at t0-0.5 or t0-1.0 -> a0m forecast
  h1m_id1 : CTRL-H-ID1, h1m with p(t0-0.5) := p(t0) - 0.5*dxy_a0 for EVERY t0real agent (no fallback)  -> must equal a0m
  h2m_id2 : CTRL-H-ID2, h2m with p(t0-1.0) := p(t0-0.5) - (p(t0)-p(t0-0.5)) (s'=0, w=0), fallback only where t0-0.5 absent -> must equal h1m
  h1sh    : deliberate regression, h1m with the observed displacement vectors p(t0)-p(t0-0.5) cyclically shuffled (sorted-track-token order, shift 1) across the tracks of
            the same token that have a t0-0.5 history (INTERPRETATION: displacements, not absolute positions; positions would give absurd 100 m/s velocities)
History = scene-pickle frames t0-1, t0-2 (2 Hz); boxes (ego frame) -> global with THAT frame's own `ego2global` 4x4, planar yaw-only (CTRL-H-ALIGN proves it against the cache t0 centres).
A history frame counts as present only if it exists and is 0.5 s (0.45-0.55 s) before the next one.
HIST_RED=<mode> env var runs a DELIBERATELY BROKEN instrument for the red runs: align (wrong pose) | drop (history dropped) | noshuf (shuffle = identity) | id1 | id2 | ref | c.
Original mft docstring follows.
ttc_dump.py -- TTC-VETO feasibility (descriptive, CPU). NAVSIM v1.1 venv, same PYTHONPATH as ncveto/nc_dump.py.
For every navtest token: re-simulate C1's 64 proposals with the NAVSIM tracker (identical call chain to ncveto/nc_dump.py), then run NAVSIM's own
at-fault-collision loop (pdm_scorer.py:293-350 of navsim-3e8291bf) AND NAVSIM's TTC loop (pdm_scorer.py:414-498, `_calculate_ttc`) against observation variants.
Collided-track bookkeeping (as the scorer does it): BOTH loops start from deepcopy(observation.collided_track_ids); each keeps its OWN per-proposal list.
Reads only; selects nothing."""
from __future__ import annotations
import argparse, copy, lzma, os, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np

PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
TABLES = ["E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl",
          "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]
MC_ROOT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
CHUNK = 100
VARS = ["c", "d0m", "a0m", "h1m", "h2m", "h1m_id1", "h2m_id2", "h1sh"]
RED = os.environ.get("HIST_RED", "")
PKL_ROOT = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
_PK = {}
DT_LO, DT_HI = 0.45e6, 0.55e6      # frame spacing must be 0.5 s (timestamps in us), else the history is treated as MISSING
ALIGN_TOL = 0.05


def pk_log(log):
    """Per-log pickle index (LRU of 8 logs): token->frame idx, timestamps, ego2global 4x4, per-frame track tokens and ego-frame box xyz."""
    if log in _PK:
        _PK[log] = _PK.pop(log); return _PK[log]
    fr = pickle.load(open(PKL_ROOT + log + ".pkl", "rb"))
    d = {"idx": {f["token"]: i for i, f in enumerate(fr)}, "ts": np.array([f["timestamp"] for f in fr], np.float64),
         "T": [np.asarray(f["ego2global"], np.float64) for f in fr], "trk": [list(f["anns"]["track_tokens"]) for f in fr],
         "box": [np.asarray(f["anns"]["gt_boxes"], np.float64)[:, :3] for f in fr], "map": {}}
    del fr
    while len(_PK) >= 8: _PK.pop(next(iter(_PK)))
    _PK[log] = d
    return d


def pickle_t0(log, token):
    """track tokens annotated in the scene's own t0 pickle frame (MM 2026-11-29 phantom fix)."""
    d = pk_log(log)
    return set(d["trk"][d["idx"][token]])


def pk_gpos(d, fi, k):
    """Global xy of track k in pickle frame fi (None if absent): ego-frame box centre through that frame's ego2global."""
    m = d["map"].get(fi)
    if m is None:
        m = d["map"][fi] = {t: j for j, t in enumerate(d["trk"][fi])}
    j = m.get(k)
    if j is None: return None
    T = d["T"][fi]
    yaw = np.arctan2(T[1, 0], T[0, 0])             # PLANAR (yaw-only) transform: the cache boxes are 2D; the full 3D rotation misaligns by up to 0.21 m (probe_align.py)
    if RED == "align": yaw = -yaw                   # RED: wrong pose transform
    c, s = np.cos(yaw), np.sin(yaw); xy = d["box"][fi][j][:2]
    return np.array([c * xy[0] - s * xy[1] + T[0, 3], s * xy[0] + c * xy[1] + T[1, 3]])


def frame_ok(d, fa, fb):
    """fa is the later frame, fb the earlier: fb exists and is 0.5 s before fa."""
    return fb >= 0 and DT_LO <= d["ts"][fa] - d["ts"][fb] <= DT_HI


def peak_commit_mb():
    """(peak commit charge, current private bytes) of this process in MB."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    m = PMC(); m.cb = ctypes.sizeof(PMC)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(m), m.cb)
    return m.PeakPagefileUsage / 1048576.0, m.PrivateUsage / 1048576.0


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
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.observation.idm.utils import is_agent_ahead, is_agent_behind
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.metrics.utils.collision_utils import CollisionType
    from shapely import creation
    from shapely.affinity import translate, rotate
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

    def ttc_run(sc, obs, geo, mapfree=False):
        """Line-for-line copy of PDMScorer._calculate_ttc (pdm_scorer.py:414-498). Records the first infraction step."""
        future_time_idcs, speeds, polygons = geo
        n = sc._num_proposals
        ttc_scores = np.ones(n, dtype=np.float64)                                                         # :419
        tf = np.full(n, -1, np.int16)
        temp_collided_track_ids = {i: copy.deepcopy(obs.collided_track_ids) for i in range(n)}            # :420-423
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
                        if tf[pi] < 0 or time_idx < tf[pi]: tf[pi] = time_idx                             # :492
                    else:
                        temp_collided_track_ids[pi].append(token)                                         # :494
        return ttc_scores, tf

    # ---------------- history forecasts (PREREG_HIST s1). All positions are pickle GT centres in the GLOBAL frame.
    def ctra(vb, va, nm):
        """h2m motion: list of (dx, dy, dtheta) per step (explicit Euler, see docstring)."""
        sb = float(np.hypot(*vb)); sa = float(np.hypot(*va))
        sp = (sb - sa) / 0.5
        th = float(np.arctan2(vb[1], vb[0]))
        om = 0.0 if sb < 0.2 else float(norm(np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0])) / 0.5)
        pos = np.zeros(2); res = []
        for k in range(nm):
            res.append((pos[0], pos[1], om * 0.1 * k))
            s = max(sb + sp * 0.1 * k, 0.0); thk = th + om * 0.1 * k
            pos = pos + s * 0.1 * np.array([np.cos(thk), np.sin(thk)])
        return res

    def realise(poly0, center, mot, tt):
        """polygon at step tt for a motion spec: ('lin', v) | ('ctra', steps) | None (static)."""
        if mot is None: return poly0
        if mot[0] == "lin":
            v = mot[1]
            return translate(poly0, v[0] * tt * 0.1, v[1] * tt * 0.1) if v.any() else poly0
        dx, dy, dth = mot[1][tt]
        p = rotate(poly0, dth, origin=center, use_radians=True) if dth != 0.0 else poly0
        return translate(p, dx, dy) if (dx != 0.0 or dy != 0.0) else p

    t_start = time.time(); tot = {"nbad_nc": 0, "nbad_ttc": 0, "id1_ne": 0, "id2_ne": 0, "tok": 0, "shuf_diff_tok": 0, "al_n": 0, "al_ok": 0, "alall_n": 0, "alall_ok": 0,
                                  "ag": 0, "fb1": 0, "fb2": 0, "dtbad": 0}
    scal = ["nt0", "nph", "n_ag", "n_ag_cache", "al_n", "al_ok", "alall_n", "alall_ok", "al_max", "fb1", "fb2", "dtbad", "n_hist1", "n_hist2", "n_shuf_tracks"]
    for c0 in range(0, len(mine), CHUNK):
        part = out / f"ttc_{si}of{sn}_part{c0 // CHUNK:04d}.npz"
        if part.exists(): continue
        R = {"idx": [], "token": []}
        for k in scal: R[k] = []
        for v in VARS:
            for pre in ("nc_", "ft_", "ttc_", "tf_"): R[pre + v] = []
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
            d = pk_log(logs[t]); ti = d["idx"][t]
            t0real = t0set & set(d["trk"][ti])
            nph = len(t0set - t0real)
            # ---- a0 construction (verbatim from the mft dump) + per-agent history
            dxy_a0, agent_ks = {}, []
            for k in t0tok:
                o = uq[k]
                if k in t0real and o.tracked_object_type in AGENT_TYPES:
                    v = o.velocity
                    fwd = abs(norm(o.center.heading - np.arctan2(v.y, v.x))) < np.pi / 2
                    th = o.center.heading if fwd else norm(o.center.heading + np.pi)
                    dxy_a0[k] = np.array([np.cos(th), np.sin(th)]) * v.magnitude()
                    agent_ks.append(k)
            n_ag_cache = sum(1 for k in t0tok if uq[k].tracked_object_type in AGENT_TYPES)
            # CTRL-H-ALIGN: pickle t0 global position vs the cache t0 centre, over all matched (t0real) tracks and the agent subset
            al_n = al_ok = alall_n = alall_ok = 0; al_max = 0.0
            for k in t0real:
                pp = pk_gpos(d, ti, k)
                err = float(np.hypot(pp[0] - uq[k].center.x, pp[1] - uq[k].center.y))
                alall_n += 1; alall_ok += err <= ALIGN_TOL
                if k in dxy_a0:
                    al_n += 1; al_ok += err <= ALIGN_TOL; al_max = max(al_max, err)
            # history availability
            ok1 = frame_ok(d, ti, ti - 1)
            ok2 = ok1 and frame_ok(d, ti - 1, ti - 2)
            dtbad = int(ti >= 1 and not ok1) + int(ok1 and ti >= 2 and not ok2)
            if RED == "drop": ok1 = ok2 = False
            H = {}
            for k in agent_ks:
                p0 = pk_gpos(d, ti, k)
                pm1 = pk_gpos(d, ti - 1, k) if ok1 else None
                pm2 = pk_gpos(d, ti - 2, k) if (ok2 and pm1 is not None) else None
                H[k] = (p0, pm1, pm2)
            mot = {v: {} for v in ("a0m", "h1m", "h2m", "h1m_id1", "h2m_id2", "h1sh")}
            fb1 = fb2 = 0
            have1 = sorted(k for k in agent_ks if H[k][1] is not None)
            disp = {k: H[k][0] - H[k][1] for k in have1}
            shuf = {}
            if len(have1) >= 2 and RED != "noshuf":
                for j, k in enumerate(have1): shuf[k] = disp[have1[(j + 1) % len(have1)]]
            else:
                shuf = dict(disp)
            for k in agent_ks:
                p0, pm1, pm2 = H[k]; dxy = dxy_a0[k]
                a0true = ("lin", dxy)
                mot["a0m"][k] = ("lin", dxy * 0.5) if RED == "ref" else a0true
                # h1m
                if pm1 is None: mot["h1m"][k] = a0true; fb1 += 1
                else: mot["h1m"][k] = ("lin", (p0 - pm1) / 0.5)
                # h1sh
                mot["h1sh"][k] = a0true if pm1 is None else ("lin", shuf[k] / 0.5)
                # ID1: synthetic p(t0-0.5) for every agent
                pm1s = p0 - (0.4 if RED == "id1" else 0.5) * dxy
                mot["h1m_id1"][k] = ("lin", (p0 - pm1s) / 0.5)
                # h2m
                if pm1 is None or pm2 is None: mot["h2m"][k] = a0true; fb2 += 1
                else: mot["h2m"][k] = ("ctra", ctra((p0 - pm1) / 0.5, (pm1 - pm2) / 0.5, NM))
                # ID2: synthetic p(t0-1.0); fallback only where t0-0.5 is absent
                if pm1 is None: mot["h2m_id2"][k] = a0true
                else:
                    pm2s = pm1 - (1.3 if RED == "id2" else 1.0) * (p0 - pm1)
                    mot["h2m_id2"][k] = ("ctra", ctra((p0 - pm1) / 0.5, (pm1 - pm2s) / 0.5, NM))
            n_h1 = len(have1); n_h2 = sum(1 for k in agent_ks if H[k][2] is not None)

            def obs_for(mk):
                polys = [dict() for _ in range(NM)]
                for k in t0real:
                    m = mk.get(k)
                    c = uq[k].center
                    for tt in range(NM):
                        polys[tt][k] = realise(poly0[k], (c.x, c.y), m, tt)
                return mk_obs(ob, polys, uq)

            d0obs = mk_obs(ob, [{k: m[k] for k in m.tokens if k in t0real} for m in ob._occupancy_maps], uq)
            obsv = {"c": d0obs if RED == "c" else ob, "d0m": d0obs}
            for v in ("a0m", "h1m", "h2m", "h1m_id1", "h2m_id2", "h1sh"): obsv[v] = obs_for(mot[v])
            res = {}
            for v in VARS:
                nc_, ft_ = nc_run(scorer, obsv[v], mapfree=(v != "c"))
                ttc_, tf_ = ttc_run(scorer, obsv[v], geo, mapfree=(v != "c"))
                res[v] = (nc_, ft_, ttc_, tf_)
            ok_nc = int((res["c"][0] == nc_tab[t]).sum()); ok_ttc = int((res["c"][2] == ttc_tab[t]).sum())
            tot["nbad_nc"] += 64 - ok_nc; tot["nbad_ttc"] += 64 - ok_ttc
            e1 = int((res["h1m_id1"][0] != res["a0m"][0]).sum() + (res["h1m_id1"][2] != res["a0m"][2]).sum())
            e2 = int((res["h2m_id2"][0] != res["h1m"][0]).sum() + (res["h2m_id2"][2] != res["h1m"][2]).sum())
            sd = int((res["h1sh"][0] != res["h1m"][0]).any() or (res["h1sh"][2] != res["h1m"][2]).any())
            tot["id1_ne"] += e1; tot["id2_ne"] += e2; tot["shuf_diff_tok"] += sd; tot["tok"] += 1
            for kk, vv in (("al_n", al_n), ("al_ok", al_ok), ("alall_n", alall_n), ("alall_ok", alall_ok), ("ag", len(agent_ks)), ("fb1", fb1), ("fb2", fb2), ("dtbad", dtbad)): tot[kk] += vv
            R["idx"].append(i); R["token"].append(t)
            for k, vv in zip(scal, (len(t0tok), nph, len(agent_ks), n_ag_cache, al_n, al_ok, alall_n, alall_ok, al_max, fb1, fb2, dtbad, n_h1, n_h2, len(have1) if len(have1) >= 2 else 0)):
                R[k].append(vv)
            for v in VARS:
                for j, pre in enumerate(("nc_", "ft_", "ttc_", "tf_")): R[pre + v].append(res[v][j])
            print(f"[{c0 + n + 1}/{len(mine)}] {t} {time.time() - t0c:.1f}s c==table nc {ok_nc}/64 ttc {ok_ttc}/64 | id1!=a0m {e1} id2!=h1m {e2} shuf!=h1m {sd} | agents {len(agent_ks)} fb1 {fb1} fb2 {fb2} align {al_ok}/{al_n} max {al_max:.3f} | nc0: "
                  + " ".join(f"{v}={int((res[v][0] == 0).sum())}" for v in VARS) + " | ttc0: " + " ".join(f"{v}={int((res[v][2] == 0).sum())}" for v in VARS), flush=True)
        tmp = str(part) + ".tmp.npz"
        np.savez(tmp, **{k: np.array(v) for k, v in R.items()})
        Path(tmp).replace(part)
        print(f"PEAK_COMMIT_MB {peak_commit_mb()[0]:.0f} private_now_MB {peak_commit_mb()[1]:.0f} after part {c0 // CHUNK}", flush=True)
    pk, pv = peak_commit_mb()
    (out / f"DONE_{si}of{sn}").write_text(
        f"n={len(mine)} RED={RED!r} c_table_mismatch_nc={tot['nbad_nc']} c_table_mismatch_ttc={tot['nbad_ttc']} id1_ne={tot['id1_ne']} id2_ne={tot['id2_ne']} "
        f"shuf_differs_tokens={tot['shuf_diff_tok']} align_agents={tot['al_ok']}/{tot['al_n']} align_all={tot['alall_ok']}/{tot['alall_n']} agents={tot['ag']} fb1={tot['fb1']} fb2={tot['fb2']} "
        f"dt_bad={tot['dtbad']} peak_commit_mb={pk:.0f} wall={time.time() - t_start:.0f}s\n")
    print(f"ZZHIST_DONE {si}/{sn} n={len(mine)} RED={RED!r} mismatch_nc={tot['nbad_nc']} mismatch_ttc={tot['nbad_ttc']} id1_ne={tot['id1_ne']} id2_ne={tot['id2_ne']} "
          f"shuf_differs={tot['shuf_diff_tok']}/{tot['tok']} align={tot['al_ok']}/{tot['al_n']} fb1={tot['fb1']}/{tot['ag']} fb2={tot['fb2']}/{tot['ag']} peak_commit_mb={pk:.0f}", flush=True)


if __name__ == "__main__":
    main()
