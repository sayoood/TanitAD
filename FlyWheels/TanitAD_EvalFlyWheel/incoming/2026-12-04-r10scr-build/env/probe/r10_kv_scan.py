#!/usr/bin/env python3
"""R10-LABEL-ENV scan (MM 2026-12-04), navsim-cpu venv. For every given token: the reference path (PDM-Closed resampled
at the knot times, through the labeller's own _job = A1's spline + score_plans) vs PDM-Closed's OWN metrics (index 0 of
the same simulate/score call, which score_plans drops). If the labeller chain (frame, units, spline, transform) is right,
the ref path's nc/dac agree with PDM-Closed's on almost every token and its ep is ~1; a frame or unit error would make
them disagree wholesale. argv: probe_dir code_dir out_json pkl...  (identical to r10_known_value_probe.py's resampling)"""
import importlib.util
import json
import sys

import numpy as np

probe_dir, code_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("refcv10_labeller_w", f"{probe_dir}/refcv10_labeller.py")
L = importlib.util.module_from_spec(spec)
sys.modules["refcv10_labeller_w"] = L
spec.loader.exec_module(L)
L._pdm_init(code_dir)
PT = L._W["PT"]
from navsim.common.dataclasses import Trajectory  # noqa: E402
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as MI  # noqa: E402

T = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
rows = []
for mc in sys.argv[4:]:
    parts = L.load_parts(mc)
    pdm_traj, ego = parts[0], parts[1]
    x0, y0, h0 = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading
    st = pdm_traj.get_sampled_trajectory()
    t = np.array([(s.time_point.time_us - ego.time_point.time_us) / 1e6 for s in st])
    dx = np.array([s.rear_axle.x - x0 for s in st]); dy = np.array([s.rear_axle.y - y0 for s in st])
    xe = np.cos(h0) * dx + np.sin(h0) * dy; ye = -np.sin(h0) * dx + np.cos(h0) * dy
    k = t > 1e-6; t, xe, ye = t[k], xe[k], ye[k]

    def at(tq, arr):
        if tq <= t[-1]:
            return float(np.interp(tq, t, arr))
        return float(arr[-1] + (arr[-1] - arr[-2]) / (t[-1] - t[-2]) * (tq - t[-1]))
    ref = np.array([[at(tq, xe), at(tq, ye)] for tq in T])
    lab = L._job("pdm", {"path": mc}, ref[None].astype(np.float64))["labels"][0]
    # PDM-Closed's own row (index 0), same code path as score_plans
    S = PT._setup()
    pdm_t, eg, obs, cl, lanes, dam = parts
    plans8 = np.stack([L._W["conv"](ref)]).astype(np.float32)
    states = [get_trajectory_as_array(pdm_t, S["samp"], eg.time_point)]
    for p in plans8:
        states.append(get_trajectory_as_array(transform_trajectory(Trajectory(p, S["samp8"]), eg), S["samp"], eg.time_point))
    sim = S["sim"].simulate_proposals(np.stack(states, 0), eg)
    sc = S["scorer"]; sc.score_proposals(sim, obs, cl, lanes, dam)
    i = {c: j for j, c in enumerate(L.TERMS)}
    rows.append({"mc": mc.split("/")[-2], "v": round(float(eg.dynamic_car_state.rear_axle_velocity_2d.x), 2),
                 "ref_nc": float(lab[i["nc"]]), "ref_dac": float(lab[i["dac"]]), "ref_ep": round(float(lab[i["ep"]]), 4),
                 "pdmc_nc": float(sc._multi_metrics[MI.NO_COLLISION][0]), "pdmc_dac": float(sc._multi_metrics[MI.DRIVABLE_AREA][0])})
n = len(rows)
agree_nc = sum(r["ref_nc"] == r["pdmc_nc"] for r in rows)
agree_dac = sum(r["ref_dac"] == r["pdmc_dac"] for r in rows)
summ = {"n_tokens": n, "nc_agree": agree_nc, "dac_agree": agree_dac,
        "ref_ep_median": float(np.median([r["ref_ep"] for r in rows])),
        "ref_ep_ge_0p95": sum(r["ref_ep"] >= 0.95 for r in rows),
        "pdmc_nc0": sum(r["pdmc_nc"] == 0 for r in rows), "ref_nc0": sum(r["ref_nc"] == 0 for r in rows),
        "pdmc_dac0": sum(r["pdmc_dac"] == 0 for r in rows), "ref_dac0": sum(r["ref_dac"] == 0 for r in rows)}
json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1)
print(json.dumps(summ, indent=1))
print("disagreements:", [r for r in rows if r["ref_nc"] != r["pdmc_nc"] or r["ref_dac"] != r["pdmc_dac"]][:12])
