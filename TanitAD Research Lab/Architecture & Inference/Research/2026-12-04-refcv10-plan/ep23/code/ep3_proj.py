#!/usr/bin/env python3
"""ep3_proj -- E-P3 (CPU, A1 env): pixel position (col,row,valid) in the 416x1024 stitch of every query's ground point (x, y, z=0 road plane), through the SAME
virtual camera A1's bridge lifts with (rig6.rig_camera, road_z from the bridge's road-plane file) and the repo's own project_rig_points."""
import argparse, gzip, json, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True); ap.add_argument("--inputs", required=True); ap.add_argument("--logs-root", required=True)
ap.add_argument("--road-plane", required=True); ap.add_argument("--out", required=True); ap.add_argument("--pkg-code", required=True)
a = ap.parse_args()
sys.path.insert(0, a.pkg_code)
import torch
import refcv8_bridge as B
import run_bridge8 as RB8
from tanitad.models.bev_lift import project_rig_points
z = np.load(a.labels); toks = [str(t) for t in z["tokens"]]
doc = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
road_z = float(json.load(open(a.road_plane))["summary"]["median"])
rigs = RB8.stage1_rigs(toks, doc, a.logs_root)
from tanitad.models.trunk_shapes import FRAME_416x1024
col = np.zeros(z["qt"].shape, np.float32); row = np.zeros_like(col); val = np.zeros(z["qt"].shape, bool)
for u, t in enumerate(toks):
    cam = B.RIG6.rig_camera(rigs[t], road_z, FRAME_416x1024)
    xy = torch.as_tensor(z["qxy"][u], dtype=torch.float64)
    p = torch.cat([xy, torch.zeros(len(xy), 1, dtype=torch.float64)], -1)
    pr = project_rig_points(p, cam)
    col[u] = pr["col"].numpy(); row[u] = pr["row"].numpy()
    val[u] = (pr["valid"].numpy() & (col[u] >= 0) & (col[u] <= 1023) & (row[u] >= 0) & (row[u] <= 415) & (row[u] < 416 - 43))
np.savez_compressed(a.out, tokens=np.array(toks), col=col, row=row, valid=val)
print("ZZPROJ", json.dumps({"n_tokens": len(toks), "valid_frac": float(val[z["ok"]].mean())}))
