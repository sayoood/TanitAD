#!/usr/bin/env python3
"""trk3.py -- VA-TRK3 of PREREG_VAGT_FORECAST.md sec 4 (training-free explicit tracking; HC40 only; attribution arm for sec 11).  numpy + scipy only, CPU.

Inputs: THREE single-frame dumps of HA-s0 (forecast_dump.py modes slot0 / slot1 / slot2, assembled: one npz each, same tokens), carrying `ego_true` [N,3,3] = (dx, dy, dyaw) of each slot's
ego pose in the t0 ego frame (B-F1, hist_frames.relative_pose: x forward, y left) and `fallback` [N].
Per READY token (fallback == 0), at HA-s0's tau*_0:
  1. detections = queries with sigmoid(presence_logit) > tau0, in each of the three slot dumps; class = argmax(cls_logits).
  2. each history frame's detection centres (box x, y) are moved into the t0 ego frame by the measured ego motion:  q0 = R(dyaw) q + (dx, dy)   (align=False is the DELIBERATE-REGRESSION arm).
  3. Hungarian matching on BEV centre distance, one match set per consecutive frame pair (t0 <-> t0-0.5 s, then t0-0.5 s <-> t0-1.0 s for the t0 detections that matched), with a 2 m gate and the
     class required equal ("2 m gate per class"); an infeasible pair costs BIG and is dropped after the assignment, so the assignment first maximises the number of feasible pairs, then their total distance.
  4. velocity of a t0 detection = the slope of the least-squares line through its matched centres against t = 0, -0.5, -1.0 s (2 or 3 points): exactly (p0 - p1) / 0.5 for 2 points.
     A t0 detection with no match in the previous frame keeps HA-s0's own velocity.
  5. forecast = constant velocity over the head's 8 steps at 0.5 s: fut[q, k] = ((k + 1) * 0.5 * vx, (k + 1) * 0.5 * vy, 0).
A fallback token (missing history, card sec 4) keeps HA-s0's own row untouched (own vel, own fut): the parent VA arm at tau*_0.
Reading of the card where it is silent (flag to the MM): the association is CHAINED over consecutive frames (each gate spans 0.5 s of motion), not t0 against each history frame directly (a 1 s gap would
halve the speed the 2 m gate admits).  The gate then admits agents moving up to 4 m/s between frames, which is what the card's number implies.
Output: the parent per-token format (token, presence_logit, cls_logits, box, yaw_vec, vel, fut, s_plan, props8, k_ship, log) + fallback, ego_true, trk3_npts [N,Q] int8 (0: not a detection or unmatched, 2, 3).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

GATE_M = 2.0
BIG = 1.0e6
SLOT_T = np.array([0.0, -0.5, -1.0])
FUT_DT, FUT_STEPS = 0.5, 8
FIELDS = ("presence_logit", "cls_logits", "box", "yaw_vec", "vel", "fut")
SHARED = ("s_plan", "k_ship", "props8")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def to_t0(xy, ego_row):
    """centres [n,2] in the ego frame of a history frame -> the t0 ego frame; ego_row = (dx, dy, dyaw) = that frame's pose in the t0 frame."""
    dx, dy, dyaw = (float(v) for v in ego_row)
    c, s = math.cos(dyaw), math.sin(dyaw)
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.stack([c * xy[:, 0] - s * xy[:, 1] + dx, s * xy[:, 0] + c * xy[:, 1] + dy], -1)


def associate(a_xy, a_cls, b_xy, b_cls, gate=GATE_M):
    """Hungarian on centre distance; a pair of different classes or farther than `gate` is infeasible.  -> list of (i, j) feasible matches."""
    a_xy, b_xy = np.asarray(a_xy, np.float64).reshape(-1, 2), np.asarray(b_xy, np.float64).reshape(-1, 2)
    if len(a_xy) == 0 or len(b_xy) == 0:
        return []
    d = np.hypot(a_xy[:, None, 0] - b_xy[None, :, 0], a_xy[:, None, 1] - b_xy[None, :, 1])
    ok = (d <= gate) & (np.asarray(a_cls)[:, None] == np.asarray(b_cls)[None, :])
    cost = np.where(ok, d, BIG)
    ri, ci = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ri, ci) if ok[i, j]]


def ls_velocity(points, times):
    """slope of the least-squares line through `points` [k,2] at `times` [k] (k >= 2)."""
    p, t = np.asarray(points, np.float64), np.asarray(times, np.float64)
    tc = t - t.mean()
    return (tc[:, None] * (p - p.mean(0))).sum(0) / (tc * tc).sum()


def track3(dets, ego, align=True, gate=GATE_M):
    """dets: three dicts {"xy": [n,2], "cls": [n]} in slot order t0, t0-0.5 s, t0-1.0 s (each in its own ego frame); ego [3,3].
    -> (vel [n0,2] float64 with NaN where unmatched, npts [n0] int: 1 unmatched, 2, 3)."""
    n0 = len(dets[0]["xy"])
    xy = [np.asarray(d["xy"], np.float64).reshape(-1, 2) for d in dets]
    if align:
        xy = [xy[0]] + [to_t0(xy[s], ego[s]) for s in (1, 2)]
    vel = np.full((n0, 2), np.nan)
    npts = np.ones(n0, np.int64)
    m01 = dict(associate(xy[0], dets[0]["cls"], xy[1], dets[1]["cls"], gate))
    m12 = dict(associate(xy[1], dets[1]["cls"], xy[2], dets[2]["cls"], gate)) if len(m01) else {}
    for i, j in m01.items():
        pts, ts = [xy[0][i], xy[1][j]], [SLOT_T[0], SLOT_T[1]]
        k = m12.get(j)
        if k is not None:
            pts.append(xy[2][k])
            ts.append(SLOT_T[2])
        vel[i] = ls_velocity(pts, ts)
        npts[i] = len(pts)
    return vel, npts


def cv_fut(vel):
    """vel [...,2] -> fut [...,8,3] constant-velocity offsets at 0.5 s steps (dyaw 0)."""
    t = (np.arange(FUT_STEPS) + 1) * FUT_DT
    out = np.zeros(vel.shape[:-1] + (FUT_STEPS, 3), np.float32)
    out[..., 0] = vel[..., None, 0] * t
    out[..., 1] = vel[..., None, 1] * t
    return out


def build_trk3(z0, z1, z2, tau0, align=True, gate=GATE_M):
    """three assembled slot dumps (dict of arrays) -> the VA-TRK3 dump dict.  Tokens, logs and the fallback flags must agree across the three."""
    for k in ("token", "log"):
        if not (np.array_equal(z0[k], z1[k]) and np.array_equal(z0[k], z2[k])):
            raise ValueError(f"slot dumps disagree on {k}")
    if not (np.array_equal(z0["fallback"], z1["fallback"]) and np.array_equal(z0["fallback"], z2["fallback"])):
        raise ValueError("slot dumps disagree on the fallback flags")
    n, q = z0["presence_logit"].shape
    out = {k: np.array(z0[k]) for k in ("token", "log", *FIELDS, *SHARED, "fallback", "ego_true")}
    out["vel"] = out["vel"].copy()
    out["fut"] = out["fut"].copy()
    npts_all = np.zeros((n, q), np.int8)
    for i in range(n):
        if z0["fallback"][i]:
            continue                                                   # HA-s0's own row, untouched
        ego = z0["ego_true"][i]
        if not np.isfinite(ego).all() or not np.allclose(ego[0], 0.0):
            raise ValueError(f"token {z0['token'][i]}: ego_true is not finite / slot 0 is not the identity")
        det, idx = [], []
        for z in (z0, z1, z2):
            keep = np.nonzero(sigmoid(z["presence_logit"][i]) > tau0)[0]
            det.append({"xy": z["box"][i][keep][:, :2], "cls": z["cls_logits"][i][keep].argmax(-1)})
            idx.append(keep)
        vel, npts = track3(det, ego, align, gate)
        for r, qi in enumerate(idx[0]):
            if npts[r] >= 2:
                out["vel"][i, qi] = vel[r].astype(np.float32)
            npts_all[i, qi] = npts[r] if npts[r] >= 2 else 0
        out["fut"][i] = cv_fut(out["vel"][i])                           # CV from the (new) velocity for every query of a READY row
    out["trk3_npts"] = npts_all
    return out


def save_npz_det(path, **arrays):
    """np.savez with FIXED zip timestamps (the parent's vdt_dump.save_npz_det): equal arrays give identical bytes."""
    import io
    import zipfile
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            z.writestr(zi, buf.getvalue())
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--slot0", required=True)
    ap.add_argument("--slot1", required=True)
    ap.add_argument("--slot2", required=True)
    ap.add_argument("--tau0", type=float, required=True, help="HA-s0's tau*_0 (CALIB.json), never tuned here")
    ap.add_argument("--gate", type=float, default=GATE_M)
    ap.add_argument("--no-align", action="store_true", help="DELIBERATE-REGRESSION arm: skip the ego-motion alignment (must NOT be used for the read)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    z = [{k: v for k, v in np.load(p, allow_pickle=True).items()} for p in (a.slot0, a.slot1, a.slot2)]
    out = build_trk3(z[0], z[1], z[2], a.tau0, align=not a.no_align, gate=a.gate)
    out["meta"] = np.array(json.dumps({"tool": "trk3/1", "tau0": a.tau0, "gate": a.gate, "align": not a.no_align, "inputs": [str(p) for p in (a.slot0, a.slot1, a.slot2)],
                                       "n": int(len(out["token"])), "n_fallback": int(out["fallback"].sum()), "association": "chained consecutive frames"}, sort_keys=True))
    save_npz_det(a.out, **out)
    print(json.dumps({"out": a.out, "n": int(len(out["token"])), "n_fallback": int(out["fallback"].sum()), "n_tracked_detections": int((out["trk3_npts"] >= 2).sum())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
