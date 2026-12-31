"""label_lib.py -- agent label store builder core (numpy + sqlite3 only; runs on py3.9 and py3.11).

Convention (quoted from NAVSIM v1.1, navsim/planning/scenario_builder/navsim_scenario_utils.py):
  gt_boxes_oriented_box() lines 89-123: a box (x, y, heading) is EGO-LOCAL; global = R(ego_rear_axle.heading) * local + rear_axle.xy,
  heading_global = wrap(heading_local + ego heading). annotations_to_detection_tracks() lines 42-86: velocity is rotated by the
  same ego heading -> velocity is the absolute (global) velocity expressed in the ego axes.
  navsim/common/dataclasses.py:388-396 (_build_ego_status): ego pose = (ego2global_translation x,y, yaw of ego2global_rotation) =
  the nuPlan ego_pose row (rear axle).  => ego frame at t0: origin = rear axle, +x forward, +y left, yaw = nuPlan ego_pose yaw.
"""
from __future__ import annotations
import sqlite3
import numpy as np

CLS = {"vehicle": 0, "pedestrian": 1, "bicycle": 2, "traffic_cone": 3, "barrier": 4, "czone_sign": 5, "generic_object": 6}
CLS_NAMES = ["vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]
NF = 8                      # stored future steps +0.5 .. +4.0 s
NX = 10                     # frames followed internally (+5.0 s: the NAVSIM metric-cache horizon)
STEP_US = 500000
TOL_US = 25000
XR, YR = 80.0, 40.0


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def quat_rot(w, x, y, z):
    n = w * w + x * x + y * y + z * z
    w, x, y, z = w / np.sqrt(n), x / np.sqrt(n), y / np.sqrt(n), z / np.sqrt(n)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_yaw(qw, qx, qy, qz):
    # pyquaternion Quaternion.yaw_pitch_roll[0] -- exactly what NAVSIM uses for the ego heading (navsim/common/dataclasses.py:389-390).
    # NOT atan2(2(wz+xy),..): that one differs by up to 1.7e-3 rad on a pitched ego (MEASURED vs the OpenScene pickle, 2026-11-29).
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.arctan2(2.0 * (qw * qz - qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class LogDB:
    """Per-log DB reader. Positions are reproduced the way the OpenScene pickle (and therefore the NAVSIM scorer) sees them:
    local = R3(ego quaternion)^-1 (p - ego3d)  (full 3-D pose; MEASURED 2026-11-29: a 2-D yaw-only transform is off by up to 0.14 m),
    then NAVSIM rebuilds global with the 2-D heading only (gt_boxes_oriented_box). frame(i) returns both."""

    def __init__(self, path):
        self.path = path
        c = sqlite3.connect("file:" + path + "?mode=ro", uri=True)
        rows = c.execute("select l.token, l.timestamp, e.x, e.y, e.z, e.qw, e.qx, e.qy, e.qz from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp").fetchall()
        self.tok = [r[0] for r in rows]                       # bytes
        self.ts = np.array([r[1] for r in rows], np.int64)
        self.ex = np.array([r[2] for r in rows], np.float64)
        self.ey = np.array([r[3] for r in rows], np.float64)
        self.ez = np.array([r[4] for r in rows], np.float64)
        q = np.array([r[5:9] for r in rows], np.float64)
        self.eyaw = quat_yaw(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
        self.R = np.stack([quat_rot(*qq) for qq in q]) if len(q) else np.zeros((0, 3, 3))
        self.idx = {t: i for i, t in enumerate(self.tok)}
        cat = {r[0]: CLS[r[1]] for r in c.execute("select token, name from category")}
        trk = {r[0]: cat[r[1]] for r in c.execute("select token, category_token from track")}
        self.frames = {}
        fr = [[] for _ in self.tok]
        for lp, tr, x, y, z, w, l, h, vx, vy, vz, yaw in c.execute("select lidar_pc_token, track_token, x, y, z, width, length, height, vx, vy, vz, yaw from lidar_box"):
            fr[self.idx[lp]].append((tr, trk[tr], x, y, z, yaw, l, w, h, vx, vy, vz))
        self.fr = fr
        c.close()

    def frame(self, i):
        """dict track_bytes -> dict(cls, loc=(x,y,yaw,vx,vy) in frame-i ego axes (3-D derived), glob=(x,y,yaw,vx,vy) NAVSIM-global, lwh)."""
        d = self.frames.get(i)
        if d is not None:
            return d
        d = {}
        R = self.R[i]; e = np.array([self.ex[i], self.ey[i], self.ez[i]]); ey = self.eyaw[i]
        co, si = np.cos(ey), np.sin(ey)
        for (tr, c, x, y, z, yaw, l, w, h, vx, vy, vz) in self.fr[i]:
            p = R.T @ (np.array([x, y, z]) - e)
            v = R.T @ np.array([vx, vy, vz])
            lyaw = wrap(yaw - ey)
            loc = (p[0], p[1], lyaw, v[0], v[1])
            glob = (co * p[0] - si * p[1] + e[0], si * p[0] + co * p[1] + e[1], wrap(lyaw + ey), co * v[0] - si * v[1], si * v[0] + co * v[1])
            d[tr] = (c, loc, glob, (l, w, h))
        self.frames[i] = d
        return d

    def future_idx(self, i0, n=NF):
        """index of the lidar_pc nearest (within 25 ms) to ts[i0] + k*0.5 s, k=1..8; -1 if none."""
        out = []
        for k in range(1, n + 1):
            t = self.ts[i0] + k * STEP_US
            j = int(np.searchsorted(self.ts, t))
            best, bd = -1, TOL_US + 1
            for jj in (j - 1, j):
                if 0 <= jj < len(self.ts) and abs(int(self.ts[jj]) - t) < bd:
                    best, bd = jj, abs(int(self.ts[jj]) - t)
            out.append(best if bd <= TOL_US else -1)
        return out


def to_ego(x, y, ex, ey, eyaw):
    c, s = np.cos(eyaw), np.sin(eyaw)
    dx, dy = x - ex, y - ey
    return c * dx + s * dy, -s * dx + c * dy


def sc_view(obs_k, obs_xyyaw):
    """NAVSIM metric-cache semantics (navsim/planning/metric_caching/metric_cache_processor.py:91-207 + metric_caching_utils.py:12-62).
    obs_k: indices k=0..NX of 2 Hz frames at which the track is observed (k=0 is t0); obs_xyyaw: (len,3) t0-frame states.
    - exactly ONE observation: the object is appended at EVERY step frozen at that pose (interpolator.start_time == end_time).
    - else linear interpolation (heading unwrapped) between observations, absent outside [first, last].
    Returns (NF,3) values and (NF,) presence for k=1..NF."""
    out = np.zeros((NF, 3)); pres = np.zeros(NF, bool)
    if len(obs_k) == 1:
        out[:] = obs_xyyaw[0]; pres[:] = True
        return out, pres
    h = np.unwrap(obs_xyyaw[:, 2]); ok = np.asarray(obs_k, float)
    for k in range(1, NF + 1):
        if ok[0] <= k <= ok[-1]:
            out[k - 1] = (np.interp(k, ok, obs_xyyaw[:, 0]), np.interp(k, ok, obs_xyyaw[:, 1]), wrap(np.interp(k, ok, h))); pres[k - 1] = True
    return out, pres


def build_token(db, token_bytes, lag=0, clip=True):
    """Return dict of arrays for one token. lag = shift of the t0 frame by this many 20 Hz frames (regression arm).
    fut/fmask: GT-observed future (x,y,yaw) in the t0 ego frame. sc_fut/sc_mask: what the NAVSIM scorer holds (see sc_view)."""
    i0 = db.idx[token_bytes] + lag
    if i0 >= len(db.tok):
        i0 = len(db.tok) - 1
    ex, ey, ey_ = db.ex[i0], db.ey[i0], db.eyaw[i0]
    f0 = db.frame(i0)
    fidx = db.future_idx(i0, NX)
    ego_fut = np.zeros((NF, 3), np.float32); ego_m = np.zeros(NF, bool)
    for k in range(NF):
        j = fidx[k]
        if j >= 0:
            x, y = to_ego(db.ex[j], db.ey[j], ex, ey, ey_)
            ego_fut[k] = (x, y, wrap(db.eyaw[j] - ey_)); ego_m[k] = True
    tr, cls, box, trk_future, fm, scf, scm, nobs = [], [], [], [], [], [], [], []
    futs = [db.frame(j) if j >= 0 else None for j in fidx]
    for t, (c, loc, glob, lwh) in f0.items():
        if clip and (abs(loc[0]) > XR or abs(loc[1]) > YR):
            continue
        tr.append(int.from_bytes(t, "little")); cls.append(c)
        box.append((loc[0], loc[1], loc[2], lwh[0], lwh[1], lwh[2], loc[3], loc[4]))
        fut = np.zeros((NF, 3), np.float64); m = np.zeros(NF, bool)
        ok = [0]; ov = [(loc[0], loc[1], loc[2])]
        for k, f in enumerate(futs):
            if f is not None and t in f:
                g = f[t][2]
                a, b = to_ego(g[0], g[1], ex, ey, ey_)
                v = (a, b, wrap(g[2] - ey_))
                ok.append(k + 1); ov.append(v)
                if k < NF:
                    fut[k] = v; m[k] = True
        sf, sp = sc_view(ok, np.array(ov, np.float64))
        trk_future.append(fut); fm.append(m); scf.append(sf); scm.append(sp); nobs.append(len(ok))
    n = len(tr)
    return dict(
        track=np.array(tr, np.uint64), cls=np.array(cls, np.int8),
        box=np.array(box, np.float32).reshape(n, 8),
        fut=np.array(trk_future, np.float32).reshape(n, NF, 3), fmask=np.array(fm, bool).reshape(n, NF),
        sc_fut=np.array(scf, np.float32).reshape(n, NF, 3), sc_mask=np.array(scm, bool).reshape(n, NF),
        n_obs=np.array(nobs, np.int8),
        ego_fut=ego_fut, ego_fmask=ego_m)


def build_log(db, tokens_hex, lag=0):
    """tokens_hex: list of hex strings (lower). Returns flat npz dict."""
    parts = []
    for th in tokens_hex:
        parts.append(build_token(db, bytes.fromhex(th), lag))
    off = np.zeros(len(parts) + 1, np.int64)
    off[1:] = np.cumsum([len(p["track"]) for p in parts])
    cat = lambda k: np.concatenate([p[k] for p in parts], 0) if parts else np.zeros(0)
    return dict(
        tokens=np.array(tokens_hex), obj_off=off,
        track=cat("track"), cls=cat("cls"), box=cat("box"), fut=cat("fut"), fmask=cat("fmask"),
        sc_fut=cat("sc_fut"), sc_mask=cat("sc_mask"), n_obs=cat("n_obs"),
        ego_fut=np.stack([p["ego_fut"] for p in parts]), ego_fmask=np.stack([p["ego_fmask"] for p in parts]))
