#!/usr/bin/env python3
"""CONTROL for vagt_checker.py: GT label boxes fed THROUGH the adapter must reproduce the scorer's NC / TTC of ttcveto's variants.

Run in the NAVSIM venv (read-only on ttcveto/, agentlab/, the metric cache):
  C:/Users/Admin/navsim-crun/venv/Scripts/python.exe vagt_checker_control.py --n 6 --out E:/Projects/TanitAD-artifacts/vagt/CHECKER_CONTROL.json
  PYTHONPATH = F:\\Archive\\devbox-C\\navsim\\navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:\\Users\\Admin\\navsim-crun\\nuplan-devkit;E:\\Projects\\TanitAD-artifacts\\vagt\\build;E:\\Projects\\TanitAD-artifacts\\agentlab\\build
Per token (first N tokens of ttcveto/smoke part 0, 64 proposals each; the simulation block is ttc_dump.py's, copied):
  c      the cache's own observation through the copied nc/ttc loops  == ttcveto's nc_c / ttc_c   (the harness control; must be 64/64)
  d      labels (sc_fut key frames, agents present at t0) -> adapter mode gt_sc                      vs ttcveto nc_d / ttc_d   (perfect perception + perfect future)
  a      labels (t0 box + velocity) -> adapter mode cv_heading                                        vs ttcveto nc_a / ttc_a   (perfect perception + CV forecast)
  REG    the d feed with every agent shifted +3 m in x (deliberate regression): its match count must DROP below d's, or the control is vacuous.
Reports match counts per variant (proposal-level equality of the score), never a pass without them.  Labels are built by agentlab label_lib.build_token (clip=False,
as C-OBS), NOT read from the store (navtest logs are not in it).  C-OBS currently reads FAIL on 102 of 15,568 future boxes: a d mismatch may come from there.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import lzma
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/agentlab/build")
import vagt_checker as K  # noqa: E402

PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
MC_ROOT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
SMOKE = "E:/Projects/TanitAD-artifacts/ttcveto/smoke/ttc_0of1_part0000.npz"
DBROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    import label_lib as L

    future = TrajectorySampling(num_poses=40, interval_length=0.1)
    model_sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
    simulator, scorer = PDMSimulator(future), PDMScorer(future, PDMScorerConfig())
    sm = np.load(SMOKE, allow_pickle=True)
    sm_tok = [str(t) for t in sm["token"]]
    prp = np.load(PROPOSALS, allow_pickle=True)
    ptok = {str(t): i for i, t in enumerate(prp["token"])}
    logs_of = {}
    for lg in os.listdir(MC_ROOT):
        if not os.path.isdir(f"{MC_ROOT}/{lg}/unknown"):
            continue                                                      # e.g. the cache's `metadata` dir
        for t in os.listdir(f"{MC_ROOT}/{lg}/unknown"):
            logs_of[t] = lg
    dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), "/") for p in glob.glob(DBROOT + "/**/*.db", recursive=True)}
    dbc = {}
    M = {k: [0, 0] for k in ("c_nc", "c_ttc", "d_nc", "d_ttc", "a_nc", "a_ttc", "REG_d_nc", "REG_d_ttc")}      # [matches, total]
    per_token, skipped = [], []
    done = 0
    for j, t in enumerate(sm_tok):
        if done >= a.n:
            break
        lg = logs_of.get(t)
        if lg is None or lg not in dbs:
            skipped.append((t, "no log / DB"))
            continue
        if lg not in dbc:
            dbc[lg] = L.LogDB(dbs[lg])
        db = dbc[lg]
        if bytes.fromhex(t) not in db.idx:
            skipped.append((t, "token not in DB"))
            continue
        t0 = time.time()
        mc = pickle.loads(lzma.decompress(open(f"{MC_ROOT}/{lg}/unknown/{t}/metric_cache.pkl", "rb").read()))
        ego = mc.ego_state
        props = prp["proposals"][ptok[t]].astype(np.float64)
        timesteps = _get_fixed_timesteps(ego, model_sampling.time_horizon, model_sampling.interval_length)
        arrs = []
        for p in props:
            absolute = relative_to_absolute_poses(ego.rear_axle, [StateSE2.deserialize(q) for q in p])
            agents = [_se2_vel_acc_to_ego_state(s, [0.0, 0.0], [0.0, 0.0], ts, ego.car_footprint.vehicle_parameters) for s, ts in zip(absolute, timesteps)]
            arrs.append(get_trajectory_as_array(InterpolatedTrajectory([ego] + agents), future, ego.time_point))
        sim = simulator.simulate_proposals(np.stack(arrs), ego)
        scorer._reset(sim, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map)
        scorer._calculate_ego_area()
        geo = K.ttc_geometry(scorer)
        ob = mc.observation
        ego_xyh = (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading)
        r = L.build_token(db, bytes.fromhex(t), clip=False)
        ag_all = K.agents_from_labels(r)
        row = {"token": t, "log": lg, "n_label_agents": len(ag_all), "cache_t0_objects": len([k for k in ob[0].tokens if ob.red_light_token not in k])}
        k = sm_tok.index(t)
        ref = {v: (sm[f"nc_{v}"][k], sm[f"ttc_{v}"][k]) for v in ("c", "d", "a")}

        def score(obs):
            nc, _ = K.nc_run(scorer, obs)
            ttc, _ = K.ttc_run(scorer, obs, geo)
            return nc, ttc

        res = {"c": score(ob)}
        res["d"] = score(K.build_observation(ob, ego_xyh, ag_all, "gt_sc"))
        res["a"] = score(K.build_observation(ob, ego_xyh, ag_all, "cv_heading"))
        shifted = []
        for g in ag_all:
            g2 = dict(g)
            g2["box"] = (g["box"][0] + 3.0,) + tuple(g["box"][1:])
            g2["sc_fut"] = g["sc_fut"] + np.array([3.0, 0.0, 0.0])
            shifted.append(g2)
        res["REG_d"] = score(K.build_observation(ob, ego_xyh, shifted, "gt_sc"))
        for v, key in (("c", "c"), ("d", "d"), ("a", "a"), ("REG_d", "d")):
            nm, tm = int((res[v][0] == ref[key][0]).sum()), int((res[v][1] == ref[key][1]).sum())
            M[f"{v}_nc"][0] += nm; M[f"{v}_nc"][1] += 64; M[f"{v}_ttc"][0] += tm; M[f"{v}_ttc"][1] += 64
            row[f"{v}_nc_match"], row[f"{v}_ttc_match"] = nm, tm
        row["seconds"] = round(time.time() - t0, 1)
        per_token.append(row)
        done += 1
        print(json.dumps(row), flush=True)
    summary = {"tool": "vagt_checker_control/1", "tokens": done, "proposals_per_token": 64, "matches": {k: f"{v[0]}/{v[1]}" for k, v in M.items()}, "skipped": skipped, "per_token": per_token,
               "regression_arm_drops": bool(M["REG_d_nc"][0] + M["REG_d_ttc"][0] < M["d_nc"][0] + M["d_ttc"][0]),
               "harness_control_c_exact": bool(M["c_nc"][0] == M["c_nc"][1] and M["c_ttc"][0] == M["c_ttc"][1]),
               "note": "score equality over proposals vs ttcveto smoke arrays (nc_*/ttc_*); labels via label_lib.build_token clip=False; C-OBS FAIL (102/15568) may explain d/a mismatches"}
    Path(a.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_token"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
