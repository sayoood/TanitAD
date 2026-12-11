#!/usr/bin/env python3
"""b6_lib.py -- B6: C1's inputs from NAVSIM/OpenScene METADATA (no nuPlan DB). Shared by b6_forward.py, b6_gate_in.py, b6_gate_fwd.py.

What C1 reads (established from source, F:/TanitAD_p5cread_tip/.../refe/planner.py; C1 is nav_mode=command, per_sample_calib, ego_yaw=nuplan_angular_rate_z):
  * planner.infer(ego, img) (planner.py:~462): ego_vec = _ego_vec(ego) = [vx, vy, ax, ay, angular_velocity, tire_steering_angle, |v|] of the EgoState (planner.py:_ego_vec);
      command = _command_for() = NAVSIM driving_command one-hot (planner.driving_command); calib = _calib_for(log) (the log's camera rig, read from the DB camera table);
      image = _image_for(ego) -> frames.resolve(log, ego.time_point.time_us) -> cv2.imread/resize/BGR->RGB. The route / map / goal are NOT read in command mode.
  * the DB-built EgoState (nuplan_scenario_queries.py:559-600) sets angular_vel 0.0 and tire_steering_angle 0.0; ego_yaw.EgoYawShim puts scale*table[token] into ego[4], the table = ego_pose.angular_rate_z.
THIS ROUTE replaces exactly the DB-derived inputs, by the same quantities from the OpenScene metadata pickle of the log (a list of per-frame dicts, token = lidar_pc token):
  vx, vy, ax, ay = ego_dynamic_state[0:4]; yaw rate = can_bus[15]; timestamp = timestamp; pose = can_bus[0:2] + quaternion can_bus[3:7]; driving_command = driving_command;
  frames = the vdt frame index (F:/vdactrk_meta/frame_index_564.json) / the metadata's own cams data_path; calib = F:/vdactrk_meta/calib_table_564.json (the DB `camera` table, exported once).
Everything downstream (EgoState -> REFePlanner._ego_vec / _image_for / infer, the yaw shim) is the planner's OWN code, unmodified.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
import sys

import numpy as np

PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
HC40_LIST = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
HC40_SHA = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.sha256"
STORE = "E:/Projects/TanitAD-artifacts/aux_drivable/label_store"
META_HC40 = "F:/vdactrk_trk_hc40/navsim_logs/trainval"
META_NT = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test"
FRAME_INDEX = "F:/vdactrk_meta/frame_index_564.json"
FRAME_INDEX_SHA = "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674"
CALIB = "F:/vdactrk_meta/calib_table_564.json"
FRAMES_HC40 = "F:/vdactrk_frames"
FRAMES_NT = "E:/Projects/TanitAD/data/refe_navtest/frames"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
YAW_NT = "E:/Projects/TanitAD-artifacts/yawrate_wp/tables/ego_yaw_navtest.json.gz"
EXPORT_NT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/inputs/navtest_inputs.json.gz"
CKPT = "F:/safehead_cache/ckpt/C1/model_final.pt"
CKPT_SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
SEAM_PROPS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
MAPS = "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0"
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
OUT = "F:/vdactrk_hc40_c1"


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pk_paths():
    for sub in ("refe", "eval"):
        p = f"{PK}/{sub}"
        if p not in sys.path:
            sys.path.insert(0, p)


def denv():
    """the seam's environment (sh_env.denv, F:/safehead_cache/code/sh_env.py:11-23), set in-process; for a detached run the .cmd exports the same."""
    DZ = "C:/Users/Admin/dz/DriveZero/DriveRL"
    e = {"DZ_ROOT": DZ, "NUPLAN_DATA_ROOT": "E:/Projects/TanitAD/data/nuplan", "NUPLAN_MAPS_ROOT": MAPS, "DRIVERL_EVAL_ROOT": DZ, "DRIVERL_EVAL_NUPLAN_ROOT": f"{DZ}/nuplan-devkit",
         "DRIVERL_EVAL_CONFIG_PATH": f"{DZ}/release/configs/driverl_teacher.yaml", "DRIVERL_EVAL_CHECKPOINT_PATH": f"{DZ}/release/checkpoints/checkpoint_2400.pt",
         "REFE_BACKBONE_ROOT": "E:/Projects/TanitAD/data/backbones", "REFE_SIM_HZ": "10", "OMP_NUM_THREADS": "4", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
         "PYTHONDONTWRITEBYTECODE": "1", "TANITAD_NAVSIM_ROOT": "F:/Archive/devbox-C/navsim", "TANITAD_REFE_PKG": PK}
    os.environ.update(e)
    os.environ["PYTHONPATH"] = f"{DZ}/nuplan-devkit;{DZ}/src"
    for p in (f"{DZ}/nuplan-devkit", f"{DZ}/src"):
        if p not in sys.path:
            sys.path.insert(0, p)


# ----------------------------------------------------------------------------------------------------------------- lists / tokens
def read_hc40():
    want = [x.strip() for x in open(HC40_LIST, encoding="utf-8") if x.strip()]
    if hashlib.sha256(open(HC40_LIST, "rb").read()).hexdigest() != open(HC40_SHA, encoding="utf-8").read().split()[0]:
        raise SystemExit("REFUSED: HC40.txt sha256 differs from HC40.sha256")
    if len(want) != 40 or len(set(want)) != 40:
        raise SystemExit("REFUSED: HC40 list is not 40 distinct logs")
    return want


def shard_tokens(log, store=STORE):
    """the label-store keys of one log (shard header entries), sorted -- build_frame_index.shard_tokens verbatim"""
    with open(f"{store}/shards/{log}.aux1", "rb") as f:
        assert f.read(8) == b"AUXSDF1" + bytes([10])
        n = struct.unpack("<I", f.read(4))[0]
        head = json.loads(f.read(n))
    return sorted(e["t"] for e in head["entries"])


# ----------------------------------------------------------------------------------------------------------------- metadata -> records
def load_meta(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def load_slim(log, meta_dir):
    """the metadata pickle is ~100+ MB / ~30 s per log on this box; keep ONE small extract per log (only the fields this route reads, python scalars unchanged)."""
    tag = "hc40" if meta_dir == META_HC40 else "nt"
    sp = f"{OUT}/slim/{tag}/{log}.pkl"
    if os.path.exists(sp):
        with open(sp, "rb") as f:
            return pickle.load(f)
    L = load_meta(f"{meta_dir}/{log}.pkl")
    keep = []
    for f in L:
        cams = {}
        for c in CAMS:
            cm = f["cams"][c]
            cams[c] = {"data_path": cm["data_path"], "cam_intrinsic": np.asarray(cm["cam_intrinsic"], float).tolist(), "distortion": np.asarray(cm["distortion"], float).ravel().tolist(),
                       "sensor2lidar_translation": np.asarray(cm["sensor2lidar_translation"], float).ravel().tolist()}
        keep.append({"token": f["token"], "timestamp": int(f["timestamp"]), "log_name": f["log_name"], "can_bus": np.asarray(f["can_bus"], float).copy(),
                     "ego_dynamic_state": [float(x) for x in f["ego_dynamic_state"]], "driving_command": np.asarray(f["driving_command"]).copy(), "cams": cams})
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    with open(sp + ".part", "wb") as fo:
        pickle.dump(keep, fo, protocol=4)
    os.replace(sp + ".part", sp)
    return keep


def quat_yaw(qw, qx, qy, qz):
    from pyquaternion import Quaternion
    return Quaternion(qw, qx, qy, qz).yaw_pitch_roll[0]


def record(f, shift=0):
    """one metadata frame dict -> the inputs record. Python floats (float64) exactly as stored."""
    cb = f["can_bus"]
    eds = f["ego_dynamic_state"]
    return {"log": f["log_name"], "token": f["token"], "ts": int(f["timestamp"]),
            "vx": float(eds[0]), "vy": float(eds[1]), "ax": float(eds[2]), "ay": float(eds[3]),
            "yaw_rate": float(cb[15]), "cmd": [float(x) for x in np.asarray(f["driving_command"]).reshape(-1)],
            "pose": (float(cb[0]), float(cb[1]), float(quat_yaw(*[float(x) for x in cb[3:7]]))),
            "meta_cams": {c: f["cams"][c]["data_path"] if "cams" in f and isinstance(f["cams"], dict) else None for c in CAMS}}


def load_index():
    if sha256_file(FRAME_INDEX) != FRAME_INDEX_SHA:
        raise SystemExit("REFUSED: frame index sha256 differs from the pinned one")
    return json.load(open(FRAME_INDEX, encoding="utf-8"))["logs"]


def load_calib():
    d = json.load(open(CALIB, encoding="utf-8"))
    from importlib import import_module
    pk_paths()
    CT = import_module("calib_table")
    if d.get("fields") != list(CT.FIELDS):
        raise SystemExit("REFUSED: calib table field order differs")
    return d["logs"]


def log_records(log, meta_dir, tokens=None, shift=0):
    """{token: record} for one log; `tokens` restricts (a token absent from the metadata raises). shift=k takes the record of the frame k steps later in the metadata
    (the DELIBERATE-REGRESSION arm: a one-step-shifted ego timestamp) while keeping the token."""
    L = load_slim(log, meta_dir)
    by = {f["token"]: i for i, f in enumerate(L)}
    out = {}
    for t in (tokens if tokens is not None else by):
        if t not in by:
            raise KeyError(f"{log}: token {t} is not in the metadata pickle")
        i = by[t]
        r = record(L[i + shift] if 0 <= i + shift < len(L) else L[i])
        r["token"], r["log"] = t, log
        out[t] = r
    return out


# ----------------------------------------------------------------------------------------------------------------- planner pieces
class MetaFrames:
    """Duck-typed REFePlanner.frames (FrameResolver, planner.py:~63): resolve(log, ts_us) -> [4 paths] (or 'zip::member'), None with miss_reason. Keyed by (log, timestamp):
    the timestamp of the EgoState we hand the planner IS the metadata timestamp, so the lookup is exact (a duplicate timestamp in a log raises)."""

    def __init__(self):
        self.db_dir = None
        self.misses = 0
        self.miss_reason = ""
        self._m = {}

    def add(self, log, ts, paths):
        k = (log, int(ts))
        if k in self._m and self._m[k] != paths:
            raise RuntimeError(f"duplicate timestamp {k} with different frames")
        self._m[k] = list(paths)

    def resolve(self, log_name, timestamp_us):
        p = self._m.get((log_name, int(timestamp_us)))
        if p is None:
            self.misses += 1
            self.miss_reason = f"no frames registered for {log_name} @ {timestamp_us}"
        return p


def hc40_paths(index_logs, log, token):
    rel = index_logs[log][token]
    return [f"{FRAMES_HC40}/{r}" for r in rel]


def make_ego(rec):
    """nuPlan EgoState exactly as get_ego_state_for_lidarpc_token_from_db builds it (nuplan_scenario_queries.py:589-600): tire 0.0, angular_vel default 0.0."""
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    x, y, h = rec["pose"]
    return EgoState.build_from_rear_axle(StateSE2(x, y, h), tire_steering_angle=0.0, vehicle_parameters=get_pacifica_parameters(), time_point=TimePoint(rec["ts"]),
                                         rear_axle_velocity_2d=StateVector2D(rec["vx"], y=rec["vy"]), rear_axle_acceleration_2d=StateVector2D(x=rec["ax"], y=rec["ay"]))


class _Cfg:
    ego_dim = 7


class _Mdl:
    cfg = _Cfg()


class InputProbe:
    """the planner's OWN _ego_vec / _command_for, called unbound on a CPU stand-in (no 1.3 GB model): same code, same arithmetic, same order."""
    device = "cpu"

    def __init__(self):
        self.model = _Mdl()
        self.driving_command = None

    def ego_vec(self, ego):
        pk_paths()
        import planner as PL
        return PL.REFePlanner._ego_vec(self, ego).reshape(-1).numpy()

    def command(self, cmd):
        pk_paths()
        import planner as PL
        self.driving_command = cmd
        return PL.REFePlanner._command_for(self).reshape(-1).numpy()


def save_yaw_table(path, table, extra):
    pk_paths()
    import ego_yaw_table as EYT
    return EYT.save(path, table, extra)


def vectors_of(cal_logs, log):
    """[4 cams][16] of one log from the exported DB camera table (calib_table.vectors' rule), None if any camera is missing"""
    e = cal_logs.get(log)
    if e is None or any(c not in e for c in CAMS):
        return None
    return [e[c] for c in CAMS]


def db_path(log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(DB_ROOT, sub, f"{log}.db")
        if os.path.exists(p):
            return p
    return None
