#!/usr/bin/env python3
"""R10-LABEL-ENV known-value controls (MM 2026-12-04), run IN the navsim-cpu venv (py3.9), the worker's interpreter.
The labeller's _job on candidates whose labels are known by construction:
  KV1 the PDM-Closed reference path itself (parts[0], resampled at the knot times into the ego frame) must read
      nc == 1, dac == 1 and ep >= 0.95 (ep is progress relative to PDM-Closed; only the spline separates them);
  KV2 a stationary candidate (every knot at the origin) must read ep == 0 (no progress).
Also prints the scene: ego speed, PDM-Closed endpoint, so the three earlier hand-made candidates can be read.
argv: probe_dir code_dir metric_cache_pkl [more pkl ...]"""
import importlib.util
import json
import sys

import numpy as np

probe_dir, code_dir = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("refcv10_labeller_w", f"{probe_dir}/refcv10_labeller.py")
L = importlib.util.module_from_spec(spec)
sys.modules["refcv10_labeller_w"] = L
spec.loader.exec_module(L)
L._pdm_init(code_dir)
import navsim  # noqa: E402
T = np.array(L.KNOT_T if hasattr(L, "KNOT_T") else [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
out = {"navsim_file": navsim.__file__, "tokens": []}
for mc in sys.argv[3:]:
    parts = L.load_parts(mc)
    pdm_traj, ego = parts[0], parts[1]
    x0, y0, h0 = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading
    st = pdm_traj.get_sampled_trajectory()
    t = np.array([(s.time_point.time_us - ego.time_point.time_us) / 1e6 for s in st])
    dx = np.array([s.rear_axle.x - x0 for s in st])
    dy = np.array([s.rear_axle.y - y0 for s in st])
    xe = np.cos(h0) * dx + np.sin(h0) * dy
    ye = -np.sin(h0) * dx + np.cos(h0) * dy
    keep = t > 1e-6
    t, xe, ye = t[keep], xe[keep], ye[keep]

    def at(tq, arr):
        if tq <= t[-1]:
            return float(np.interp(tq, t, arr))
        v = (arr[-1] - arr[-2]) / (t[-1] - t[-2])
        return float(arr[-1] + v * (tq - t[-1]))
    ref = np.array([[at(tq, xe), at(tq, ye)] for tq in T])
    stat = np.zeros((8, 2))
    knots = np.stack([ref, stat]).astype(np.float64)
    res = L._job("pdm", {"path": mc}, knots)
    lab = res["labels"]
    rec = {"metric_cache": mc, "ego_speed_mps": round(float(ego.dynamic_car_state.rear_axle_velocity_2d.x), 3),
           "pdm_horizon_s": round(float(t[-1]), 2), "pdm_end_ego_xy_m": [round(float(xe[-1]), 2), round(float(ye[-1]), 2)],
           "terms": list(L.TERMS), "KV1_ref_labels": np.round(lab[0], 4).tolist(), "KV2_stationary_labels": np.round(lab[1], 4).tolist()}
    i = {c: k for k, c in enumerate(L.TERMS)}
    rec["KV1_pass"] = bool(lab[0, i["nc"]] == 1.0 and lab[0, i["dac"]] == 1.0 and lab[0, i["ep"]] >= 0.95)
    rec["KV2_pass"] = bool(lab[1, i["ep"]] == 0.0)
    out["tokens"].append(rec)
out["all_pass"] = all(r["KV1_pass"] and r["KV2_pass"] for r in out["tokens"])
print(json.dumps(out, indent=1))
