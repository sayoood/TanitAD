"""PI 12-06 on reel v3: "the map has the effect of seeing roadmarkings always as solid and the roadmarkings are much thicker especially in mid
and far range" + "does this mean that we gave the planner the wrong map in refcv9?".
Per band (near 0-20 m @0.10 m, mid 20-40 m @0.25 m, far 40-100 m @0.50 m), on observed cells, E3 K2DC02 EMA 73,280, T0 open loop, 10 Hz heads (v3):
  1. marking AREA ratio pred / GT  (> 1 = more marking predicted than painted)
  2. mean marking RUN WIDTH across each row (m), pred vs GT   (thickness)
  3. ROW COVERAGE: share of x-rows with >= 1 marking run inside |y| <= 6 m, pred vs GT  (a solid line fills the gaps of a dashed one)
  4. the PLANNER's view: `map_chan_1m` lane channel (1 m observed-weighted mean of p(lane)) on 1 m cells that contain a GT marking vs not.
Pred decision = planes_from_banded's rule (via v3 banded_draw.decide_band, thr 0.5): a cell is a marking when code == C_LANE.
GT = the SAM3 v3 map file at 0.5 m (lane channel > 0.5, observed).  Usage: python marking_width_solid.py <out.json> <ci> [<ci> ...]"""
import json, sys
import numpy as np
sys.path[:0] = ["C:/Users/Admin/e3video_work/v3/code", "C:/Users/Admin/e3video_work/work/tree/stack"]
import r9v_data as D9, r8v_data as D
import banded_draw as BD
from tanitad.models import map_banded as MB

B = D9.R9Bank(load_agents=False)
BANDS = [("near", 0.10, 0.0, 20.0), ("mid", 0.25, 20.0, 40.0), ("far", 0.50, 40.0, 100.0)]


def runs_per_row(m):
    """m [X, Y] bool -> (cells per row, runs per row)."""
    d = np.diff(np.concatenate([np.zeros((m.shape[0], 1), bool), m], 1).astype(np.int8), axis=1)
    return m.sum(1), (d == 1).sum(1)


out = {}
for ci in map(int, sys.argv[2:]):
    Hz = np.load(f"C:/Users/Admin/e3video_work/v3/work/heads_v3/ep{ci}/heads_ep{ci:03d}.npz")
    # load each array ONCE (an npz key access decompresses the whole array every time)
    H = {k: Hz[k] for k in ("ws", "perc_map_chan_1m") + tuple(f"mapbanded_{t}_{b}" for t in ("logits", "unobs") for b in range(3))}
    del Hz
    ws = H["ws"].astype(int)
    cf, _T = B.map_gt(ci)
    z = np.load(B.map_gt_path(ci), allow_pickle=True)
    chn = json.loads(str(z["meta_json"]))["channels"]
    del z
    il = next(i for i, c in enumerate(chn) if c.lower().startswith("lane"))
    iu = 8
    gt = cf.astype(np.float32) / 255.0
    res = {"gt_lane_channel": chn[il], "n_frames": 0}
    acc = {b[0]: {"pred_cells_m2": 0.0, "gt_cells_m2": 0.0, "pred_w": [], "gt_w": [], "pred_cov": [], "gt_cov": []} for b in BANDS}
    p1 = {"on_gt_marking": [], "off_gt_marking": []}
    for j, w in enumerate(ws):
        r = w + D.K
        if r >= len(gt):
            continue
        res["n_frames"] += 1
        g_lane = (gt[r, il] > 0.5) & (gt[r, iu] < 0.5)          # [200, 120] @0.5 m, x 0-100, y -30..30
        g_obs = gt[r, iu] < 0.5
        for k, (name, cell, x0, x1) in enumerate(BANDS):
            lg = H[f"mapbanded_logits_{k}"][j]
            un = H[f"mapbanded_unobs_{k}"][j]
            code = BD.decide_band(lg)
            pm = (code == MB.C_LANE) & ~un
            # GT rows of this band at 0.5 m; pred at its own cell. Restrict both to cells observed in BOTH (pred obs mapped to 0.5 m)
            gr0, gr1 = int(x0 / 0.5), int(x1 / 0.5)
            gl, go = g_lane[gr0:gr1], g_obs[gr0:gr1]
            f = int(round(0.5 / cell))
            pobs05 = (~un).reshape(un.shape[0] // f, f, un.shape[1] // f, f).all(axis=(1, 3)) if f > 1 else ~un
            both = go & pobs05
            pm_m = pm & np.repeat(np.repeat(both, f, 0), f, 1) if f > 1 else pm & both
            gl_m = gl & both
            a = acc[name]
            a["pred_cells_m2"] += float(pm_m.sum() * cell * cell)
            a["gt_cells_m2"] += float(gl_m.sum() * 0.25)
            pc, pr = runs_per_row(pm_m)
            gc, gr = runs_per_row(gl_m)
            a["pred_w"] += list((pc[pr > 0] * cell) / pr[pr > 0])
            a["gt_w"] += list((gc[gr > 0] * 0.5) / gr[gr > 0])
            yc = lambda ncol, c: (np.arange(ncol) + 0.5) * c - 30.0
            pin = np.abs(yc(pm_m.shape[1], cell)) <= 6.0
            gin = np.abs(yc(gl_m.shape[1], 0.5)) <= 6.0
            prow_ok = both.any(1).repeat(f) if f > 1 else both.any(1)
            a["pred_cov"].append(float((pm_m[:, pin].any(1))[prow_ok].mean()) if prow_ok.any() else np.nan)
            a["gt_cov"].append(float((gl_m[:, gin].any(1))[both.any(1)].mean()) if both.any(1).any() else np.nan)
        # the planner's 1 m lane channel (index 3) vs GT marking presence per 1 m cell
        c1 = H["perc_map_chan_1m"][j]                                 # [5, 100, 60]
        lane1, un1 = c1[3], c1[4] > 0.5
        g1 = g_lane.reshape(100, 2, 60, 2).any(axis=(1, 3))
        o1 = g_obs.reshape(100, 2, 60, 2).all(axis=(1, 3)) & ~un1
        p1["on_gt_marking"] += list(lane1[g1 & o1])
        p1["off_gt_marking"] += list(lane1[~g1 & o1])
    for name, a in acc.items():
        res[name] = {"area_ratio_pred_over_gt": round(a["pred_cells_m2"] / max(a["gt_cells_m2"], 1e-9), 2),
                     "run_width_m_median_pred": round(float(np.median(a["pred_w"])), 3) if a["pred_w"] else None,
                     "run_width_m_median_gt": round(float(np.median(a["gt_w"])), 3) if a["gt_w"] else None,
                     "row_coverage_|y|<=6m_pred": round(float(np.nanmean(a["pred_cov"])), 3),
                     "row_coverage_|y|<=6m_gt": round(float(np.nanmean(a["gt_cov"])), 3)}
    on, off = np.asarray(p1["on_gt_marking"]), np.asarray(p1["off_gt_marking"])
    res["planner_1m_lane_channel"] = {"mean_on_gt_marking_cells": round(float(on.mean()), 3), "mean_off": round(float(off.mean()), 3),
                                      "p90_on": round(float(np.percentile(on, 90)), 3), "n_on": int(len(on)), "n_off": int(len(off)),
                                      "share_of_on_cells_reading_>=0.5": round(float((on >= 0.5).mean()), 3)}
    out[f"ep{ci}"] = res
    print(ci, json.dumps(res), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
