#!/usr/bin/env python3
"""trk_dump_db.py -- B2b of PREREG_VDAC_TRK: TRACKED states for a props8 dump via the nuPlan-DB route (sh_label.py's scenario), in trk_dump_c1.py's PARTS format.

Navtest route (trk_dump_c1.py): scenario parts come from the prebuilt navtest metric cache.  HC40 / navtrain route (this file): the scenario is built at the token
from the nuPlan DB exactly as sh_label.py does (navtrain_scenarios.build_scenarios_for_log, history 40 / future 100 rows -> navsim_pdm_targets.metric_cache_parts),
then the SAME tracker block as trk_dump_c1.py main() lines 139-155 runs on those parts (PDMSimulator.simulate_proposals = LQR + bicycle, then NAVSIM's DAC rule).
The tracker block is BYTE-COPIED (function `track_token`), the corner rebuild / VP / CHUNK are IMPORTED from the byte-copy `trk_dump_c1.py` beside this file
(sha256 pinned below), so nothing of the simulator is re-implemented.

Input : --dump <npz>: `token` [N], `props8` [N,64,8,3] (and `log` [N] if it holds several logs).  --db <file.db> (one log) or --db-root <splits dir> (log -> <log>.db).
Output: <out>/trk_<log>_0of1_part<k>.npz (keys exactly trk_dump_c1's: idx token origin vp raw_xyh trk_xyh d0 d1 sec corners_chk_global; idx = row in the --dump file),
        <out>/<log>.report.json (asked / tracked / failed tokens with reason -- never silently dropped), <out>/DONE_<log> ("log= n_asked= n_tracked= n_failed= ...").
        Resumable per log (DONE_<log> present => skipped) and per chunk (an existing part is skipped).
Run in the NAVSIM venv, CPU:  PYTHONPATH=<NAV>;<PK>/refe;<PK>/eval/instruments  NUPLAN_MAPS_ROOT=... (see hc40_trk_run.py:nenv / gate_db.sh).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRK_DUMP_C1_SHA256 = "57516314c2084e56aea2ed79de4420dc2ac289e6e891d52826bab7117f3ea6a3"   # b23/raw/2026-11-28-vdactrk/trk_dump_c1.py (G0-TRK-C1 PASS)
MAPS = "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
HIST_ROWS, FUT_ROWS = 40, 100                      # sh_lib.HIST_ROWS / FUT_ROWS (the labeller's scenario window)
KEYS = ("idx", "token", "origin", "vp", "raw_xyh", "trk_xyh", "d0", "d1", "sec")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if _sha(HERE / "trk_dump_c1.py") != TRK_DUMP_C1_SHA256:
    sys.exit("FATAL trk_dump_c1.py beside this file is not the G0-TRK-C1-gated byte copy")
sys.path.insert(0, str(HERE))
import trk_dump_c1 as T  # noqa: E402


def db_path(log, root=DB_ROOT):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(root, sub, f"{log}.db")
        if os.path.exists(p):
            return p.replace("\\", "/")
    return None


def make_tracker():
    """The simulator/scorer objects of trk_dump_c1.main() lines 107-113."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    future = TrajectorySampling(num_poses=40, interval_length=0.1)
    model_sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
    return {"future": future, "model_sampling": model_sampling, "simulator": PDMSimulator(future), "scorer": PDMScorer(future, PDMScorerConfig())}


def track_token(K, props, ego, observation, centerline, route_lane_ids, drivable_area_map):
    """BYTE-COPY of trk_dump_c1.py lines 138-155 (mc.* -> arguments).  props [64,8,3] float64 in the ego frame; returns (raw, sim, d0, d1, vp)."""
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    simulator, scorer, future, model_sampling = K["simulator"], K["scorer"], K["future"], K["model_sampling"]
    timesteps = _get_fixed_timesteps(ego, model_sampling.time_horizon, model_sampling.interval_length)
    arrs = []
    for p in props:
        absolute = relative_to_absolute_poses(ego.rear_axle, [StateSE2.deserialize(q) for q in p])
        agents = [_se2_vel_acc_to_ego_state(s, [0.0, 0.0], [0.0, 0.0], ts, ego.car_footprint.vehicle_parameters) for s, ts in zip(absolute, timesteps)]
        arrs.append(get_trajectory_as_array(InterpolatedTrajectory([ego] + agents), future, ego.time_point))
    raw = np.stack(arrs)
    sim = simulator.simulate_proposals(raw, ego)
    scorer.score_proposals(sim, observation, centerline, route_lane_ids, drivable_area_map)
    d0 = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA].copy()
    vp = ego.car_footprint.vehicle_parameters
    dm = drivable_area_map
    idcs = dm.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION, SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA])
    coords = state_array_to_coords_array(raw, vp)
    inp = dm.points_in_polygons(coords).transpose(1, 2, 0, 3)
    nondriv = (inp[..., :-1][:, :, idcs].sum(axis=-2) > 0).sum(axis=-1) < 4  # pdm_scorer.py:284-286
    d1 = (~nondriv.any(axis=-1)).astype(np.float64)
    return raw, sim, d0, d1, vp


def _import_utils():
    """navsim_pdm_targets._alias_ml_planner_transform_utils: only needed when the venv's nuplan lacks ml_planner.transform_utils; harmless otherwise."""
    import navsim_pdm_targets as PT
    PT._stub_cache_metadata_entry()
    PT._alias_ml_planner_transform_utils()


def run_log(K, log, db, toks, p8, rowids, out, chunk, say):
    """tokens/props8 of ONE log -> parts.  Returns the report dict."""
    import navsim_pdm_targets as PT
    import navtrain_scenarios as NS
    n = len(toks)
    fails, ntrk = [], 0
    t_log = time.time()
    for c0 in range(0, n, chunk):
        part = out / f"trk_{log}_0of1_part{c0 // chunk:04d}.npz"
        ids = list(range(c0, min(c0 + chunk, n)))
        if part.exists():
            ntrk += int(len(np.load(part)["idx"]))
            continue
        try:
            scs = {sc.scenario_name: sc for sc in NS.build_scenarios_for_log(db, [toks[i] for i in ids], map_root=MAPS, history_rows=HIST_ROWS, future_rows=FUT_ROWS)}
        except Exception as e:  # noqa: BLE001
            fails += [(toks[i], f"scenario build {type(e).__name__}: {str(e)[:120]}") for i in ids]
            continue
        rows = {k: [] for k in KEYS}
        corners_chk = []
        for i in ids:
            t0 = time.time()
            sc = scs.get(toks[i])
            if sc is None:
                fails.append((toks[i], "scenario builder skipped the token (5 s future guard)"))
                continue
            try:
                pdm_traj, ego, obs, centerline, lanes, dam = PT.metric_cache_parts(sc)
                raw, sim, d0, d1, vp = track_token(K, np.asarray(p8[i], np.float64), ego, obs, centerline, lanes, dam)
            except Exception:  # noqa: BLE001
                fails.append((toks[i], traceback.format_exc()[-300:]))
                continue
            rows["idx"].append(rowids[i])
            rows["token"].append(toks[i])
            rows["origin"].append([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading])
            rows["vp"].append([vp.half_length, vp.half_width, vp.rear_axle_to_center, vp.length, vp.width, vp.wheel_base])
            rows["raw_xyh"].append(raw[..., :3])
            rows["trk_xyh"].append(sim[..., :3])
            rows["d0"].append(d0)
            rows["d1"].append(d1)
            rows["sec"].append(time.time() - t0)
            if len(rows["idx"]) <= T.NCORNER_CHECK:
                from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
                corners_chk.append(state_array_to_coords_array(sim, vp))
            say(f"[{log} {i + 1}/{n}] {toks[i]} {time.time() - t0:.1f}s")
        if rows["idx"]:
            tmp = str(part) + ".tmp.npz"
            np.savez(tmp, idx=np.array(rows["idx"]), token=np.array(rows["token"], dtype="U16"), origin=np.array(rows["origin"]), vp=np.array(rows["vp"]),
                     raw_xyh=np.stack(rows["raw_xyh"]), trk_xyh=np.stack(rows["trk_xyh"]), d0=np.stack(rows["d0"]), d1=np.stack(rows["d1"]),
                     sec=np.array(rows["sec"]), corners_chk_global=np.stack(corners_chk))
            Path(tmp).replace(part)
            ntrk += len(rows["idx"])
    rep = {"log": log, "n_asked": n, "n_tracked": ntrk, "n_failed": len(fails), "failed": fails, "seconds": round(time.time() - t_log, 1)}
    (out / f"{log}.report.json").write_text(json.dumps(rep, indent=0))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="npz: token [N], props8 [N,64,8,3] (+ log [N] when it holds several logs)")
    ap.add_argument("--db", default=None, help="one log's .db (then the dump is ONE log named by the db file; or pass --log)")
    ap.add_argument("--log", default=None, help="process only this log (dump with a `log` key) / name the log of a single-log dump")
    ap.add_argument("--db-root", default=DB_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=T.CHUNK)
    a = ap.parse_args()
    z = np.load(a.dump, allow_pickle=False)
    toks, p8 = [str(t) for t in z["token"]], z["props8"]
    if p8.ndim != 4 or p8.shape[1:] != (64, 8, 3) or p8.shape[0] != len(toks):
        sys.exit(f"FATAL props8 shape {p8.shape} vs {len(toks)} tokens")
    if "log" in z.files:
        logs = [str(x) for x in z["log"]]
    elif a.db or a.log:
        logs = [a.log or os.path.basename(a.db)[:-3]] * len(toks)
    else:
        sys.exit("FATAL the dump has no `log` key; pass --db (one log)")
    by = {}
    for i, lg in enumerate(logs):
        by.setdefault(lg, []).append(i)
    if a.log:
        by = {a.log: by[a.log]} if a.log in by else sys.exit(f"FATAL log {a.log} not in the dump")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _import_utils()
    K = make_tracker()
    say = lambda m: print(m, flush=True)  # noqa: E731
    for lg, ix in by.items():
        if (out / f"DONE_{lg}").exists():
            say(f"SKIP {lg} (DONE)")
            continue
        db = a.db if (a.db and len(by) == 1) else db_path(lg, a.db_root)
        if db is None:
            sys.exit(f"FATAL no nuPlan DB for log {lg} under {a.db_root}")
        rep = run_log(K, lg, db, [toks[i] for i in ix], p8[ix], ix, out, a.chunk, say)
        (out / f"DONE_{lg}").write_text(f"log={lg} n_asked={rep['n_asked']} n_tracked={rep['n_tracked']} n_failed={rep['n_failed']} wall={rep['seconds']:.0f}s\n")
        say(f"ZZTRKDB {lg} tracked {rep['n_tracked']}/{rep['n_asked']} failed {rep['n_failed']} {rep['seconds']:.0f}s")


if __name__ == "__main__":
    main()
