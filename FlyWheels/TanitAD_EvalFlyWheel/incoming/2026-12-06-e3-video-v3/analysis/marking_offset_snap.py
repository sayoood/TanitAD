"""PI 12-06 follow-up to marking_width_solid.py: can the head's OWN lane offset channels (lane_ox / lane_oy, metres, cell centre ->
nearest GT lane position, L1-trained within 2 m of a line) draw THIN markings with no retraining?  E3 K2DC02 EMA 73,280, T0 open loop.
Per band, on predicted lane cells (planes_from_banded rule, thr 0.5, observed):
  raw  = the cell centre;  snap = the cell centre + (ox, oy)
  1. median run width across each row (m) of the raster each one draws on the band's own grid
  2. distance (m) from each point to the nearest GT marking cell (SAM3 v3 map, 0.5 m, observed): median and share <= 0.5 m
Usage: python marking_offset_snap.py <out.json> <ci> [<ci> ...]"""
import json, sys
import numpy as np
from scipy.ndimage import distance_transform_edt
sys.path[:0] = ["C:/Users/Admin/e3video_work/v3/code", "C:/Users/Admin/e3video_work/work/tree/stack"]
import r9v_data as D9, r8v_data as D
import banded_draw as BD
from tanitad.models import map_banded as MB

B = D9.R9Bank(load_agents=False)
BANDS = [("near", 0.10, 0.0, 20.0), ("mid", 0.25, 20.0, 40.0), ("far", 0.50, 40.0, 100.0)]
IOX, IOY = MB.CHANNELS.index("lane_ox"), MB.CHANNELS.index("lane_oy")


def run_widths(m, cell):
    d = np.diff(np.concatenate([np.zeros((m.shape[0], 1), bool), m], 1).astype(np.int8), axis=1)
    c, r = m.sum(1), (d == 1).sum(1)
    return list((c[r > 0] * cell) / r[r > 0])


out = {}
for ci in map(int, sys.argv[2:]):
    Hz = np.load(f"C:/Users/Admin/e3video_work/v3/work/heads_v3/ep{ci}/heads_ep{ci:03d}.npz")
    H = {k: Hz[k] for k in ("ws",) + tuple(f"mapbanded_{t}_{b}" for t in ("logits", "unobs") for b in range(3))}
    del Hz
    ws = H["ws"].astype(int)
    cf, _T = B.map_gt(ci)
    z = np.load(B.map_gt_path(ci), allow_pickle=True)
    chn = json.loads(str(z["meta_json"]))["channels"]
    del z
    il = next(i for i, c in enumerate(chn) if c.lower().startswith("lane"))
    gt = cf.astype(np.float32) / 255.0
    acc = {b[0]: {"w_raw": [], "w_snap": [], "d_raw": [], "d_snap": [], "off_norm": []} for b in BANDS}
    nf = 0
    for j, w in enumerate(ws):
        r = w + D.K
        if r >= len(gt):
            continue
        nf += 1
        g_obs = gt[r, 8] < 0.5
        g_lane = (gt[r, il] > 0.5) & g_obs                       # [200, 120] @0.5 m, x 0-100, y -30..30
        if not g_lane.any():
            continue
        dist = distance_transform_edt(~g_lane) * 0.5             # metres to the nearest GT marking cell
        for k, (name, cell, x0, x1) in enumerate(BANDS):
            lg = H[f"mapbanded_logits_{k}"][j]
            un = H[f"mapbanded_unobs_{k}"][j].astype(bool)
            pm = (BD.decide_band(lg) == MB.C_LANE) & ~un
            ii, jj = np.nonzero(pm)
            if not len(ii):
                continue
            cx = x0 + (ii + 0.5) * cell
            cy = -30.0 + (jj + 0.5) * cell
            ox, oy = lg[IOX][ii, jj].astype(np.float64), lg[IOY][ii, jj].astype(np.float64)
            sx, sy = cx + ox, cy + oy
            a = acc[name]
            a["off_norm"] += list(np.hypot(ox, oy))
            snap = np.zeros_like(pm)
            si = np.clip(np.floor((sx - x0) / cell).astype(int), 0, pm.shape[0] - 1)
            sj = np.clip(np.floor((sy + 30.0) / cell).astype(int), 0, pm.shape[1] - 1)
            snap[si, sj] = True
            a["w_raw"] += run_widths(pm, cell)
            a["w_snap"] += run_widths(snap, cell)
            for px, py, key in ((cx, cy, "d_raw"), (sx, sy, "d_snap")):
                gi = np.clip(np.floor(px / 0.5).astype(int), 0, 199)
                gj = np.clip(np.floor((py + 30.0) / 0.5).astype(int), 0, 119)
                ok = g_obs[gi, gj]
                a[key] += list(dist[gi[ok], gj[ok]])
    res = {"n_frames": nf}
    for name, a in acc.items():
        f = lambda v, q=50: round(float(np.percentile(v, q)), 3) if len(v) else None
        res[name] = {"run_width_m_median_raw": f(a["w_raw"]), "run_width_m_median_snap": f(a["w_snap"]),
                     "dist_to_gt_m_median_raw": f(a["d_raw"]), "dist_to_gt_m_median_snap": f(a["d_snap"]),
                     "dist_to_gt_m_p90_raw": f(a["d_raw"], 90), "dist_to_gt_m_p90_snap": f(a["d_snap"], 90),
                     "share_within_0.5m_raw": round(float((np.asarray(a["d_raw"]) <= 0.5).mean()), 3) if a["d_raw"] else None,
                     "share_within_0.5m_snap": round(float((np.asarray(a["d_snap"]) <= 0.5).mean()), 3) if a["d_snap"] else None,
                     "offset_norm_m_median": f(a["off_norm"]), "n_pred_points": len(a["d_raw"])}
    out[f"ep{ci}"] = res
    print(ci, json.dumps(res), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
