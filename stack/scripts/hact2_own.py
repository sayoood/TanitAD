#!/usr/bin/env python3
"""HAct 2P training scenes of the augmented PhysicalAI-AV set (H-HACT2-15, contract parts B and L).

    python hact2_own.py build --split train|eval139 --out DIR --workers 5 [--limit N]

writes DIR/own_<split>.npz, DIR/rig.npy, DIR/frames.json and DIR/own_<split>_checks.json. ``--workers`` is the number of
processes in all (the reading process and ``workers - 1`` builders).

One scene is (clip, raw picture frame k) with t0 = k * dt near 1, 3 .. 13 s of the picture clip. Log time of frame k is
grid_start_s + k * dt_s (v10 labels). Ego frame: x ahead, y left, origin rear axle. Everything is an offline label except
the pictures, the camera, v0, a0, yr and cmd.

``light`` is -1 everywhere: PhysicalAI-AV has no light position, so "the light within 100 m of driven path" cannot be had
(the v10 labels carry only per-clip VLM colour bits; they are not used here).
``rig``: the cylinder's axes are the camera's own (tanitad/data/calib.py ``cylindrical_rays``: no levelling), so rig is
camera-to-vehicle rotation (row-major) and camera place, with ROAD_Z added to the place's height.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import math
import multiprocessing as mp
import os
import threading
import time

import numpy as np

ROAD_Z = -0.31                                   # hact.py: the road in the rig's height convention
F_REF, IMG_W, IMG_H = 488.92398517830253, 1024, 416
T0S = (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0)
FRAME_T = (-0.5, 0.0, 1.0, 2.0, 4.0, 6.0)
T_BOX = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
FAR_T = (10.0, 15.0, 20.0, 30.0)
LOG_T = tuple(0.5 * i for i in range(1, 17))
A_MAX = 96
NEAR = (-10.0, 105.0, 30.0)                                # metres behind, ahead, to each side: a road user that is never in here is left out
GAP_MAX_S = 1.0
JUMP_M = 5.0
LAT_NAMES = ("LANE_KEEP", "TURN_L", "TURN_R", "LANE_CHANGE_L", "LANE_CHANGE_R")
LON_NAMES = ("HOLD", "CREEP", "STOP", "FOLLOW", "DECELERATE", "ACCELERATE", "KEEP")
NEXT_NAMES = ("FOLLOW_ROUTE", "TURN_LEFT", "TURN_RIGHT", "STOP_AT")
PERSON_CLS = ("person", "rider", "stroller")     # kind 1; every other class of the join (vehicles, protruding_object) is kind 0
HF_REPO = "Sayood/tanitad-band-labels-v10"

PICTURES = "/home/nvidia/data/physicalai-b1-w120-416x1024cyl"
EGO = "/home/nvidia/data/obstacle/egomotion_alpamayo"
AGENTS = "/home/nvidia/data/join3d/b1_train_plus_eval_agents_3d.jsonl.xz"
EXTR = "/home/nvidia/data/refcv8_train4572_eval139_extrinsics.json"
HF_CACHE = "/home/nvidia/hact/hfmeta"


def clip_sid(clip_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(clip_id.encode("utf-8"), digest_size=8).digest(), "big") >> 1


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ------------------------------------------------------------------------------------------------ the car's own motion
def make_log(ts, x, y, yaw, v, ax) -> dict:
    ts = np.asarray(ts, np.float64)
    keep = np.concatenate([[True], np.diff(ts) > 0])
    return {"ts": ts[keep], "x": np.asarray(x, np.float64)[keep], "y": np.asarray(y, np.float64)[keep],
            "yaw": np.unwrap(np.asarray(yaw, np.float64)[keep]), "v": np.asarray(v, np.float64)[keep],
            "ax": np.asarray(ax, np.float64)[keep]}


def load_log(path: str) -> dict:
    import pandas as pd
    d = pd.read_parquet(path, columns=["timestamp", "qx", "qy", "qz", "qw", "x", "y", "vx", "vy", "vz", "ax"], use_threads=False)
    qx, qy, qz, qw = (d[c].to_numpy(np.float64) for c in ("qx", "qy", "qz", "qw"))
    ts = d["timestamp"].to_numpy(np.float64) / 1e6
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    v = np.linalg.norm(d[["vx", "vy", "vz"]].to_numpy(np.float64), axis=1)
    return make_log(ts - ts[0], d["x"].to_numpy(), d["y"].to_numpy(), yaw, v, d["ax"].to_numpy())


def pose_at(log: dict, t):
    t = np.asarray(t, np.float64)
    return tuple(np.interp(t, log["ts"], log[k]) for k in ("x", "y", "yaw", "v"))


def covered(log: dict, a: float, b: float) -> bool:
    """The recording covers [a, b] with no gap over GAP_MAX_S among the gaps that overlap it."""
    ts = log["ts"]
    if a < ts[0] - 1e-9 or b > ts[-1] + 1e-9:
        return False
    lo = max(int(np.searchsorted(ts, a, "right")) - 1, 0)
    hi = min(int(np.searchsorted(ts, b, "left")), len(ts) - 1)
    return hi <= lo or float(np.diff(ts[lo:hi + 1]).max()) <= GAP_MAX_S


def causal_state(log: dict, now: float):
    """(v0, a0, yaw rate) from samples up to ``now`` only."""
    i = max(int(np.searchsorted(log["ts"], now + 1e-9, "right")) - 1, 0)
    ts, yaw = log["ts"][:i + 1], log["yaw"][:i + 1]
    t1 = ts[-1]
    dt = min(0.5, t1 - ts[0])
    yr = float(wrap(yaw[-1] - np.interp(t1 - dt, ts, yaw)) / dt) if dt > 1e-3 else 0.0
    return float(log["v"][i]), float(log["ax"][i]), yr


def to_ego(px, py, x0, y0, psi0):
    dx, dy = np.asarray(px) - x0, np.asarray(py) - y0
    c, s = math.cos(psi0), math.sin(psi0)
    return c * dx + s * dy, -s * dx + c * dy


def driven(log: dict, now: float, times):
    """Places [n, 2], headings [n], speeds [n], ok [n] at now + times, in the ego frame at now."""
    x0, y0, psi0, _ = (float(a) for a in pose_at(log, now))
    t = now + np.asarray(times, np.float64)
    x, y, yaw, v = pose_at(log, t)
    ex, ey = to_ego(x, y, x0, y0, psi0)
    ok = np.array([covered(log, min(now, float(u)), max(now, float(u))) for u in t])
    return np.stack([ex, ey], -1), wrap(yaw - psi0), v, ok


# ------------------------------------------------------------------------------------------------ the camera
def quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def rig_row(e: dict) -> np.ndarray:
    """[12]: camera-to-vehicle rotation row by row and the camera's place, height shifted by ROAD_Z (origin on the road here)."""
    R = quat_to_R(e["qx"], e["qy"], e["qz"], e["qw"])
    return np.concatenate([R.ravel(), [e["x"], e["y"], e["z"] + ROAD_Z]]).astype(np.float32)


def project_np(p, z, rig):
    """``hact2.project`` in numpy, in pixels: points p [N, 2] at z [N] above the road -> (column, row) [N, 2], in front [N]."""
    p = np.asarray(p, np.float64)
    q = np.concatenate([p, (np.broadcast_to(z, len(p)) + ROAD_Z)[:, None]], 1) - np.asarray(rig[9:], np.float64)
    c = q @ np.asarray(rig[:9], np.float64).reshape(3, 3)
    rho = np.maximum(np.hypot(c[:, 0], c[:, 2]), 1e-3)
    u = (IMG_W - 1) / 2 + F_REF * np.arctan2(c[:, 0], c[:, 2])
    v = (IMG_H - 1) / 2 + F_REF * c[:, 1] / rho
    return np.stack([u, v], 1), c[:, 2] > 0


# ------------------------------------------------------------------------------------------------ road users
def world_agents(frames: dict, log: dict, g0: float, dt: float) -> dict:
    """{raw frame: agents in that frame's car frame} -> {raw frame: {track: (x, y, yaw, l, w, kind)}} in the log's frame.
    A box on the car itself (centre in x -1.5 .. 4.5, |y| < 1.2) is dropped."""
    out = {}
    for f, ags in frames.items():
        x0, y0, psi0, _ = (float(a) for a in pose_at(log, g0 + f * dt))
        c, s = math.cos(psi0), math.sin(psi0)
        d = {}
        for a in ags:
            cx, cy = a["cx"], a["cy"]
            if -1.5 < cx < 4.5 and abs(cy) < 1.2:
                continue
            d[str(a["track_id"])] = (x0 + c * cx - s * cy, y0 + s * cx + c * cy, psi0 + a["yaw"], a["l"], a["w"], 1 if a["cls"] in PERSON_CLS else 0)
        out[f] = d
    return out


def scene_boxes(world: dict, log: dict, k: int, now: float, dt: float):
    """-> box [A_MAX, 11, 5], ok [A_MAX, 11], kind [A_MAX], box_t [11], track ids, cuts. The nearest first. A track that jumps
    over JUMP_M between neighbouring frames is not known from the jump on."""
    pos = [k + t / dt for t in T_BOX]
    pos = [round(a) if abs(a - round(a)) < 0.02 else a for a in pos]
    pairs = [(int(math.floor(a)), int(math.ceil(a)), a - math.floor(a)) for a in pos]
    box_t = np.array([lo in world and hi in world for lo, hi, _ in pairs])
    last_f = max(hi for _, hi, _ in pairs)
    cut, seen = {}, {}
    for f in range(k, last_f + 1):
        for t, a in world.get(f, {}).items():
            if t in seen:
                g, b = seen[t]
                if math.hypot(a[0] - b[0], a[1] - b[1]) > JUMP_M * max(1, f - g) and t not in cut:
                    cut[t] = f
            seen[t] = (f, a)
    x0, y0, psi0, _ = (float(a) for a in pose_at(log, now))
    tracks = {}
    for j, (lo, hi, w) in enumerate(pairs):
        if not box_t[j]:
            continue
        for t, a in world[lo].items():
            b = world[hi].get(t)
            if b is None or (t in cut and hi >= cut[t]):
                continue
            x, y = a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])
            yaw = a[2] + w * float(wrap(b[2] - a[2]))
            ex, ey = to_ego(x, y, x0, y0, psi0)
            r = tracks.setdefault(t, {"kind": a[5], "s": {}})
            r["s"][j] = (float(ex), float(ey), float(wrap(yaw - psi0)), a[3], a[4])

    def near(t):
        s = tracks[t]["s"]
        e = s[min(s)]
        return (math.hypot(e[0], e[1]), t)

    order = sorted((t for t in tracks if any(NEAR[0] < e[0] < NEAR[1] and abs(e[1]) < NEAR[2] for e in tracks[t]["s"].values())), key=near)      # the others never come onto the ground map
    n_all = len(order)
    order = order[:A_MAX]
    box = np.zeros((A_MAX, len(T_BOX), 5), np.float32)
    ok = np.zeros((A_MAX, len(T_BOX)), bool)
    kind = np.zeros(A_MAX, np.int8)
    for i, t in enumerate(order):
        kind[i] = tracks[t]["kind"]
        for j, v in tracks[t]["s"].items():
            box[i, j], ok[i, j] = v, True
    return box, ok, kind, box_t, order, {"switched": len(cut), "over_A": max(0, n_all - A_MAX)}


# ------------------------------------------------------------------------------------------------ labels
def cmd_of(nav_token: float) -> int:
    """v10 nav_token (0 follow, 1 turn left, 2 turn right) -> NAVSIM's order 0 left, 1 straight, 2 right, 3 unknown."""
    if not np.isfinite(nav_token):
        return 3
    return {0: 1, 1: 0, 2: 2}.get(int(nav_token), 3)


def cls_or_unknown(c: int, n: int) -> int:
    return int(c) if 0 <= int(c) < n else -1


def next_of(g: int, gv: bool, by: float, within: float):
    if not gv or not 0 <= g <= 3:
        return -1, np.nan, np.nan
    return (0, np.nan, np.nan) if g == 0 else (g, by, within)


def pick_frames(rows_k: np.ndarray, dt: float, n_pics: int):
    """For every t0 the labelled raw frame nearest t0 / dt whose pictures at -0.5 and 0 s exist."""
    out = []
    for t0 in T0S:
        if not len(rows_k):
            break
        i = int(np.argmin(np.abs(rows_k - t0 / dt)))
        k = int(rows_k[i])
        if abs(k - t0 / dt) <= 1.0 and k - int(round(0.5 / dt)) >= 0 and k < n_pics and k not in out:
            out.append(k)
    return out


# ------------------------------------------------------------------------------------------------ one clip
_P = {}


def _init(paths: dict):
    _P.update(paths)
    import torch
    torch.set_num_threads(1)


def picture_file(clip: str) -> str:
    return os.path.join(_P["pictures"], clip + ".v2ep.pt")


def build_clip(job: dict, lines: list) -> dict:
    import torch
    clip, g0, dt = job["clip"], job["g0"], job["dt"]
    pic = torch.load(picture_file(clip), map_location="cpu", mmap=True, weights_only=False)
    n_pics = len(pic["jpeg_len"])
    poses = np.asarray(pic["poses"], np.float64)
    fr = pic["frame"]
    if (fr["height"], fr["width"], fr["projection"]) != (IMG_H, IMG_W, "cylindrical") or abs(fr["f_ref"] - F_REF) > 1e-6:
        raise ValueError(f"{clip}: unexpected picture frame {fr}")
    del pic
    log = load_log(os.path.join(_P["ego"], clip + ".parquet"))
    raw = {}
    for line in lines:
        d = json.loads(line)
        raw[int(d["frame"])] = d["agents"]
    world = world_agents(raw, log, g0, dt)
    rig = rig_row(job["extr"])
    rows, stat = [], {"pose_err": [], "box2_err": [], "far_err": {15: [], 30: []}, "clock_err_s": [], "switched": 0, "over_A": 0,
                      "no_scene": 0, "v_err": [],
                      "raw_veh": [], "trunc_radius": []}
    ks = pick_frames(job["k"], dt, n_pics)
    stat["no_scene"] = len(T0S) - len(ks)
    for k in ks:
        i = int(np.nonzero(job["k"] == k)[0][0])
        now = g0 + k * dt
        stat["clock_err_s"].append(abs(float(job["now_s"][i]) - now))
        v0, a0, yr = causal_state(log, now)
        log_xy, _, log_v, log_ok = driven(log, now, LOG_T)
        far_xy, _, far_v, far_ok = driven(log, now, FAR_T)
        pxy, pyaw, _, pok = driven(log, now, FRAME_T)
        pose = np.where(pok[:, None], np.concatenate([pxy, pyaw[:, None]], 1), 0.0)
        frames = []
        for t in FRAME_T:
            f = k + int(round(t / dt))
            frames.append(f if 0 <= f < n_pics else -1)
        box, ok, kind, box_t, ids, cnt = scene_boxes(world, log, k, now, dt)
        stat["switched"] += cnt["switched"]
        stat["over_A"] += cnt["over_A"]
        if cnt["over_A"]:
            stat["trunc_radius"].append(float(np.hypot(*box[-1][ok[-1]][0, :2])))
        if k in raw:                                                             # every vehicle of the raw frame, before the A_MAX cut
            stat["raw_veh"].append([math.hypot(q["cx"], q["cy"]) for q in raw[k] if q["cls"] not in PERSON_CLS and not (-1.5 < q["cx"] < 4.5 and abs(q["cy"]) < 1.2)])
        gi = job["tok"]
        nid, nt, nm = -1, np.nan, np.nan
        if gi is not None and k // 2 < len(gi[0]):
            j = k // 2
            nid, nt, nm = next_of(int(gi[0][j]), bool(gi[1][j]), float(gi[2][j]), float(gi[3][j]))
        rows.append(dict(
            token=f"{clip}:{k}", log=clip, v0=v0, a0=a0, yr=yr, cmd=cmd_of(job["nav"][i]),
            log_xy=np.where(log_ok[:, None], log_xy, 0.0), log_ok=log_ok, log_v=np.where(log_ok, log_v, 0.0),            # zeros, as hact_data.driven
            far_xy=np.where(far_ok[:, None], far_xy, np.nan), far_v=np.where(far_ok, far_v, np.nan), far_ok=far_ok,
            next_id=nid, next_t=nt, next_m=nm, lat=cls_or_unknown(job["lat"][i], len(LAT_NAMES)), lat_lc=False,
            lon=cls_or_unknown(job["lon"][i], len(LON_NAMES)), light=-1, light_m=np.nan,
            frames=frames, pose=pose, box=box, box_ok=ok, kind=kind, box_t=box_t))
        # check 3: driven path against the picture file's own poses (by frame index)
        p0 = poses[k]
        for t in (0.5, 1.0, 2.0, 4.0, 6.0):
            a = k + t / dt
            if a <= len(poses) - 1 and log_ok[int(2 * t) - 1]:
                idx = np.arange(len(poses))
                ex, ey = to_ego(np.interp(a, idx, poses[:, 0]), np.interp(a, idx, poses[:, 1]), p0[0], p0[1], p0[2])
                stat["pose_err"].append(math.hypot(ex - log_xy[int(2 * t) - 1, 0], ey - log_xy[int(2 * t) - 1, 1]))
        stat["v_err"].append(abs(float(p0[3]) - v0))
        # check 2: boxes at +2 s against the raw agents of the frame 2 s later, moved by the picture file's own motion
        k2 = k + int(round(2.0 / dt))
        if k2 < len(poses) and k2 in raw:
            p2 = poses[k2]
            truth = {str(a["track_id"]): a for a in raw[k2]}
            c, s = math.cos(p2[2]), math.sin(p2[2])
            for n, t in enumerate(ids):
                if ok[n, T_BOX.index(2.0)] and t in truth:
                    cx, cy = truth[t]["cx"], truth[t]["cy"]
                    ex, ey = to_ego(p2[0] + c * cx - s * cy, p2[1] + s * cx + c * cy, p0[0], p0[1], p0[2])
                    stat["box2_err"].append(math.hypot(ex - box[n, 4, 0], ey - box[n, 4, 1]))
        # check 4: far places against strategic_geom's smoothed route points
        g = job["geom"]
        if g is not None and k // 2 < len(g[0]):
            for t, col in ((15, 0), (30, 1)):
                f = FAR_T.index(float(t))
                if g[1][k // 2, col] and far_ok[f]:
                    e = g[0][k // 2, col]
                    stat["far_err"][t].append(math.hypot(far_xy[f, 0] - e[0], far_xy[f, 1] - e[1]))
    return {"clip": clip, "rows": rows, "stat": stat, "rig": rig, "has_join": bool(lines)}


# ------------------------------------------------------------------------------------------------ the split
def labels_dir(a) -> str:
    if a.labels:
        return a.labels
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download
    return snapshot_download(HF_REPO, repo_type="dataset", cache_dir=a.hf_cache,
                             allow_patterns=["v10/*.npz", "v10/*manifest.json", "strategic_*.npz", "strategic_*manifest.json"])


def load_jobs(d: str, split: str, extr: dict, limit: int) -> list:
    z = np.load(os.path.join(d, "v10", f"v10_labels_{split}.npz"))
    other = np.load(os.path.join(d, "v10", f"v10_labels_{'eval139' if split == 'train' else 'train'}.npz"))["clip__sid"]
    shared = set(z["clip__sid"].tolist()) & set(other.tolist())
    if shared:
        raise SystemExit(f"ZZREFUSE: {len(shared)} clips are in both train and eval139")
    part = "train" if split == "train" else "eval"
    tok = np.load(os.path.join(d, f"strategic_tok_{part}.npz"))
    geo = np.load(os.path.join(d, f"strategic_geom_{part}.npz"))
    tg = {k: tok[k] for k in ("g_str_id", "g_valid", "by_time_s", "within_m", "clip__off", "clip__n")}
    ck, cv = geo["ck_xyh"], geo["ck_valid"]
    cols = [int(np.nonzero(geo["horizons_s"] == h)[0][0]) for h in (15.0, 30.0)]
    goff, gn = geo["clip__off"], geo["clip__n"]
    at_tok = {clip_sid(str(c)): i for i, c in enumerate(tok["clip_ids"])}
    at_geo = {clip_sid(str(c)): i for i, c in enumerate(geo["clip_ids"])}
    by_sid = {clip_sid(c): c for c in extr}
    col = {k: z["row__" + k] for k in ("k", "now_s", "nav_token", "lat_cls_a", "lon_cls")}
    jobs = []
    for sid, r0, n, g0, dt in zip(*(z["clip__" + k].tolist() for k in ("sid", "row0", "n_rows", "grid_start_s", "dt_s"))):
        clip = by_sid.get(sid)
        if clip is None:
            raise SystemExit(f"ZZREFUSE: no extrinsics for sid {sid}")
        s = slice(r0, r0 + n)
        i, j = at_tok.get(sid), at_geo.get(sid)
        t = g = None
        if i is not None:
            o = slice(int(tg["clip__off"][i]), int(tg["clip__off"][i] + tg["clip__n"][i]))
            t = tuple(tg[k][o] for k in ("g_str_id", "g_valid", "by_time_s", "within_m"))
        if j is not None:
            o = slice(int(goff[j]), int(goff[j] + gn[j]))
            g = (ck[o][:, cols, :2], cv[o][:, cols])
        jobs.append(dict(clip=clip, g0=g0, dt=dt, k=col["k"][s].astype(np.int64), now_s=col["now_s"][s], nav=col["nav_token"][s],
                         lat=col["lat_cls_a"][s], lon=col["lon_cls"][s], tok=t, geom=g, extr=extr[clip]))
    jobs.sort(key=lambda q: q["clip"])
    if limit:                                                                    # a spread over the split, not its first clips
        jobs = [jobs[i] for i in np.unique(np.linspace(0, len(jobs) - 1, limit).astype(int))]
    return jobs


def agent_groups(path: str, wanted: set):
    """Yield (clip, lines) for the wanted clips. A clip's lines stand together in the file."""
    done, cur, lines, left = set(), None, [], set(wanted)
    with lzma.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            clip = line[12:48]
            if clip != cur:
                if cur in wanted:
                    yield cur, lines
                    left.discard(cur)
                    if not left:
                        return
                if clip in done:
                    raise SystemExit(f"ZZREFUSE: the lines of {clip} do not stand together")
                done.add(cur)
                cur, lines = clip, []
            if clip in wanted:
                lines.append(line)
    if cur in wanted:
        yield cur, lines


def run(jobs: list, paths: dict, workers: int) -> dict:
    by_clip = {j["clip"]: j for j in jobs}
    n_pool = max(1, workers - 1)
    slots = threading.Semaphore(2 * n_pool)
    results, failed, t0 = {}, [], time.time()

    def got(r):
        results[r["clip"]] = r
        slots.release()
        if len(results) % 200 == 0:
            print(f"ZZOWN {len(results)}/{len(by_clip)} clips {time.time() - t0:.0f}s", flush=True)

    def bad(e):
        failed.append(repr(e))
        slots.release()

    with mp.get_context("spawn").Pool(n_pool, _init, (paths,)) as pool:
        sent = set()

        def send(clip, lines):
            slots.acquire()
            if failed:
                raise SystemExit("ZZREFUSE: " + failed[0])
            sent.add(clip)
            pool.apply_async(build_clip, (by_clip[clip], lines), callback=got, error_callback=bad)

        for clip, lines in agent_groups(paths["agents"], set(by_clip)):
            send(clip, lines)
        for clip in sorted(set(by_clip) - sent):                                 # clips without a road-user file
            send(clip, [])
        pool.close()
        pool.join()
    if failed:
        raise SystemExit("ZZREFUSE: " + failed[0])
    return results


DTYPES = {"v0": "f4", "a0": "f4", "yr": "f4", "cmd": "i8", "log_xy": "f4", "log_ok": bool, "log_v": "f4", "frames": "i8", "pose": "f4",
          "box": "f4", "box_ok": bool, "kind": "i1", "box_t": bool, "far_xy": "f4", "far_v": "f4", "far_ok": bool, "next_id": "i1",
          "next_t": "f4", "next_m": "f4", "lat": "i1", "lat_lc": bool, "lon": "i1", "light": "i1", "light_m": "f4"}


def assemble(results: dict, pictures: str):
    """Rows in clip order; ``frames`` turned from raw k into rows of the picture list."""
    items, rigs, rows = [], [], []
    for clip in sorted(results):
        r = results[clip]
        ks = sorted({f for row in r["rows"] for f in row["frames"] if f >= 0})
        at = {f: len(items) + i for i, f in enumerate(ks)}
        items += [[[f"own:{clip}", f], ["clip", os.path.join(pictures, clip + ".v2ep.pt"), f]] for f in ks]
        rigs += [r["rig"]] * len(ks)
        for row in r["rows"]:
            row = dict(row)
            row["frames"] = [at[f] if f >= 0 else -1 for f in row["frames"]]
            rows.append(row)
    out = {k: np.stack([np.asarray(row[k], dt) for row in rows]) for k, dt in DTYPES.items()}
    out["token"] = np.array([row["token"] for row in rows])
    out["log"] = np.array([row["log"] for row in rows])
    out["lat_names"], out["lon_names"], out["next_names"] = np.array(LAT_NAMES), np.array(LON_NAMES), np.array(NEXT_NAMES)
    return out, np.stack(rigs).astype(np.float32), items


def dist(v) -> dict:
    v = np.asarray(v, np.float64)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(v.max()), 4)}


def shares(a: np.ndarray, names, first=0) -> dict:
    n = len(a)
    out = {nm: [int((a == i + first).sum()), round(float((a == i + first).sum()) / n, 4)] for i, nm in enumerate(names)}
    out["unknown"] = [int((a == -1).sum()), round(float((a == -1).sum()) / n, 4)]
    return out


def report(out: dict, results: dict) -> dict:
    st = [r["stat"] for r in results.values()]
    cat = lambda k: [x for s in st for x in s[k]]                                # noqa: E731
    veh = out["box_ok"][:, :, 0] & (out["kind"] == 0)
    ppl = out["box_ok"][:, :, 0] & (out["kind"] == 1)
    known = out["box_t"][:, 0]
    raw = cat("raw_veh")
    far = np.array([max(x) for x in raw if x])
    flat = np.array([v for x in raw for v in x])
    edges = [0, 20, 40, 60, 80, 100, 120, 150, 200, 1000]
    nk = max(1, int(known.sum()))
    return {
        "n_clips": len(results), "n_scenes": int(len(out["token"])), "n_logs": int(len(set(out["log"].tolist()))),
        "clips_without_road_users": int(sum(not r["has_join"] for r in results.values())),
        "t0_without_scene": int(sum(s["no_scene"] for s in st)),
        "scenes_road_users_known_t0": round(float(known.mean()), 4), "scenes_road_users_known_all_11": round(float(out["box_t"].all(1).mean()), 4),
        "box_t_share_per_time": [round(float(x), 4) for x in out["box_t"].mean(0)],
        "users_per_known_scene_t0": {"vehicle": round(float(veh[known].sum()) / nk, 2), "person": round(float(ppl[known].sum()) / nk, 2)},
        "tracks_over_A96": int(sum(s["over_A"] for s in st)), "scenes_cut_at_A96": len(cat("trunc_radius")),
        "distance_of_96th_user_in_cut_scenes_m": dist(cat("trunc_radius")), "track_switches_cut": int(sum(s["switched"] for s in st)),
        "farthest_vehicle_per_scene_m": {**{f"p{p}": round(float(np.percentile(far, p)), 1) for p in (5, 25, 50, 75, 95) if len(far)},
                                         "max": round(float(far.max()), 1) if len(far) else None},
        "raw_vehicles_all_round_per_scene_by_range_m": {f"{lo}-{hi}": round(float(((flat >= lo) & (flat < hi)).sum()) / max(1, len(raw)), 3)
                                                      for lo, hi in zip(edges[:-1], edges[1:])},
        "cmd": shares(out["cmd"], ("left", "straight", "right", "unknown")),
        "lat": shares(out["lat"], LAT_NAMES), "lon": shares(out["lon"], LON_NAMES), "next_id": shares(out["next_id"], NEXT_NAMES),
        "light": shares(out["light"], ("none", "red", "green", "yellow")),
        "far_ok_share_10_15_20_30": [round(float(x), 4) for x in out["far_ok"].mean(0)],
        "log_ok_share_8s": round(float(out["log_ok"][:, -1].mean()), 4),
        "frames_present_share": [round(float(x), 4) for x in (out["frames"] >= 0).mean(0)],
        "v0_ms": dist(out["v0"]), "a0_ms2": dist(np.abs(out["a0"])), "yr_rads": dist(np.abs(out["yr"])),
        "check_clock_s": dist(cat("clock_err_s")), "check_path_vs_poses_m": dist(cat("pose_err")), "check_v0_vs_poses_ms": dist(cat("v_err")),
        "check_box_2s_m": dist(cat("box2_err")),
        "check_far_vs_geom_15s_m": dist([x for s in st for x in s["far_err"][15]]),
        "check_far_vs_geom_30s_m": dist([x for s in st for x in s["far_err"][30]]),
    }


def cmd_build(a):
    t0 = time.time()
    d = labels_dir(a)
    extr = {k: v for k, v in json.load(open(a.extr, encoding="utf-8")).items() if isinstance(v, dict) and "qx" in v}
    jobs = load_jobs(d, a.split, extr, a.limit)
    if a.without:                                                                # clips of a recording that a held-out clip comes from
        out_ = set(json.load(open(a.without, encoding="utf-8")))
        jobs = [j for j in jobs if j["clip"] not in out_]
    paths = {"pictures": a.pictures, "ego": a.ego, "agents": a.agents}
    results = run(jobs, paths, a.workers)
    out, rig, items = assemble(results, a.pictures)
    os.makedirs(a.out, exist_ok=True)
    npz = os.path.join(a.out, f"own_{a.split}.npz")
    np.savez_compressed(npz, **out)
    np.save(os.path.join(a.out, "rig.npy"), rig)
    with open(os.path.join(a.out, "frames.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"items": items}, f)
    rep = report(out, results)
    rep.update(split=a.split, train_eval_clips_shared=0, n_pictures=len(items), labels=d, wall_s=round(time.time() - t0, 1),
               bytes={n: os.path.getsize(os.path.join(a.out, n)) for n in (f"own_{a.split}.npz", "rig.npy", "frames.json")},
               sha256={f"own_{a.split}.npz": hashlib.sha256(open(npz, "rb").read()).hexdigest()})
    with open(os.path.join(a.out, f"own_{a.split}_checks.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep), flush=True)
    print("ZZOWN_DONE", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("--split", required=True, choices=("train", "eval139"))
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--labels", default="", help="snapshot folder of the v10 label set; else it is fetched into --hf-cache")
    p.add_argument("--hf-cache", default=HF_CACHE)
    p.add_argument("--pictures", default=PICTURES)
    p.add_argument("--ego", default=EGO)
    p.add_argument("--agents", default=AGENTS)
    p.add_argument("--extr", default=EXTR)
    p.add_argument("--without", default="", help="a list of clips to leave out")
    a = ap.parse_args(argv)
    cmd_build(a)


if __name__ == "__main__":
    main()
