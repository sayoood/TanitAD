#!/usr/bin/env python3
"""SimScale route: shared pieces (no torch, no GPU).  Everything here reads plain data only.

  SafeUnpickler / load_scene   restricted unpickler (numpy arrays + builtins only), same allow-list as the pod's ss_pull.py
  rig16 / scene_rig            per-camera 16-vector in calib_table.FIELDS order from an OpenScene camera dict
  rot_to_quat / quat_to_rot    (w,x,y,z) convention of model._quat_to_mat
  rig_diff                     max |d| over intrinsics+distortion+translation, and the rotation angle (deg), between two 16-vectors
"""
from __future__ import annotations

import io
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np

CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
FIELDS = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "tx", "ty", "tz", "qw", "qx", "qy", "qz")
CUR = 3                                    # index of the current frame in a 12-frame SimScale scene (4 history incl. current + 8 future)
N_FRAMES = 12
SCENE_RE = re.compile(r"^(?P<base>.+)-(?P<hex>[0-9a-f]{16})-000\.pkl$")


class SafeUnpickler(pickle.Unpickler):
    OK = {("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"), ("numpy", "ndarray"),
          ("numpy._core.numeric", "_frombuffer"), ("_codecs", "encode"), ("numpy", "dtype"),
          ("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "complex"), ("builtins", "slice"), ("builtins", "bytearray")}

    def find_class(self, module, name):
        m = module.replace("numpy.core.", "numpy._core.")             # canonical (numpy >= 2) spelling for the allow-list
        if (m, name) not in self.OK:
            raise pickle.UnpicklingError(f"refused class {module}.{name}")
        if m.startswith("numpy._core"):
            try:
                __import__("numpy._core")
            except ImportError:                                      # numpy 1.x env (e.g. the navsim venvs): same objects live in numpy.core
                m = m.replace("numpy._core", "numpy.core")
        return super().find_class(m, name)


def load_scene(path) -> list:
    with open(path, "rb") as f:
        data = f.read()
    d = SafeUnpickler(io.BytesIO(data)).load()
    if not (isinstance(d, list) and len(d) == N_FRAMES):
        raise ValueError(f"{path}: expected a list of {N_FRAMES} frames, got {type(d).__name__} {len(d) if hasattr(d, '__len__') else ''}")
    return d


def split_name(fname: str):
    """'<base log>-<16hex>-000.pkl' -> (base log, 16hex)."""
    m = SCENE_RE.match(Path(fname).name)
    if not m:
        raise ValueError(f"not a SimScale scene file name: {fname}")
    return m.group("base"), m.group("hex")


# ---------------------------------------------------------------------------------------------- rotations
def rot_to_quat(R) -> np.ndarray:
    """3x3 rotation -> (w,x,y,z), w >= 0 (Shepperd)."""
    R = np.asarray(R, np.float64)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, np.float64)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_rot(q) -> np.ndarray:
    """(w,x,y,z) -> 3x3, identical arithmetic to model._quat_to_mat (float64)."""
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rig16(cam: dict, lidar2ego=None) -> list:
    """One OpenScene camera dict -> 16 floats in FIELDS order.  OpenScene stores sensor2LIDAR; with lidar2ego == identity (SimScale pkls: checked by `lidar2ego_is_identity`) that is sensor2ego,
    which is what nuPlan's DB `camera` table (and so calib_table_564.json) holds."""
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    dist = np.asarray(cam["distortion"], np.float64).ravel()[:5]
    R = np.asarray(cam["sensor2lidar_rotation"], np.float64)
    t = np.asarray(cam["sensor2lidar_translation"], np.float64).ravel()[:3]
    if lidar2ego is not None:
        L = np.asarray(lidar2ego, np.float64)
        R, t = L[:3, :3] @ R, L[:3, :3] @ t + L[:3, 3]
    q = rot_to_quat(R)
    return [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), *map(float, dist), *map(float, t), *map(float, q)]


def lidar2ego_is_identity(frame: dict, tol=1e-9) -> bool:
    L = np.asarray(frame["lidar2ego"], np.float64)
    return bool(np.abs(L - np.eye(4)).max() < tol)


def scene_rig(frame: dict, cams=CAMS) -> np.ndarray:
    """[n_cam, 16] float64 for one frame (use frame CUR)."""
    return np.asarray([rig16(frame["cams"][c], frame["lidar2ego"]) for c in cams], np.float64)


def rig_diff(a, b) -> dict:
    """a, b: [n_cam,16].  -> max |d| of (fx..k3), of translation (m), and the max rotation angle between the two quaternions (deg; q and -q are the same rotation)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    intr = float(np.abs(a[:, :9] - b[:, :9]).max())
    tr = float(np.abs(a[:, 9:12] - b[:, 9:12]).max())
    ang = 0.0
    for i in range(len(a)):
        d = abs(float(np.dot(a[i, 12:] / np.linalg.norm(a[i, 12:]), b[i, 12:] / np.linalg.norm(b[i, 12:]))))
        ang = max(ang, math.degrees(2 * math.acos(min(1.0, d))))
    return {"intr_max_abs": intr, "trans_max_abs_m": tr, "rot_max_deg": ang}


def ego_status(frame: dict) -> dict:
    """ego state at one frame, same fields NAVSIM's EgoStatus uses: global pose (x, y, heading), body velocity (vx, vy), acceleration (ax, ay), driving command."""
    q = np.asarray(frame["ego2global_rotation"], np.float64)          # w,x,y,z
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    t = np.asarray(frame["ego2global_translation"], np.float64)
    v = np.asarray(frame["ego_dynamic_state"], np.float64)            # [vx, vy, ax, ay] (OpenScene)
    return {"x": float(t[0]), "y": float(t[1]), "yaw": float(yaw), "vx": float(v[0]), "vy": float(v[1]), "ax": float(v[2]), "ay": float(v[3]),
            "cmd": [int(c) for c in frame["driving_command"]]}


def load_calib_table(path) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    if d.get("fields") != list(FIELDS):
        raise ValueError(f"{path}: field order {d.get('fields')} != {list(FIELDS)}")
    return d["logs"]


def yaw_rate_backward(frames, cur: int = CUR) -> float:
    """Causal yaw rate (rad/s) at the current frame: wrapped heading difference of frames (cur-1 -> cur) over their timestamp gap.  Replaces ego_pose.angular_rate_z / can_bus[15] for SYNTHETIC scenes:
    MEASURED (88 scenes) can_bus[15] of a SimScale pkl does NOT follow the synthetic ego's own poses (corr -0.23 with the backward difference), whereas on a REAL log it does (corr 0.990 backward, 0.998 central);
    the speed channel (ego_dynamic_state) does follow the poses (corr 0.9998), so only the yaw channel needs this substitute."""
    e0, e1 = ego_status(frames[cur - 1]), ego_status(frames[cur])
    dt = (int(frames[cur]["timestamp"]) - int(frames[cur - 1]["timestamp"])) / 1e6
    return float(((e1["yaw"] - e0["yaw"] + math.pi) % (2 * math.pi) - math.pi) / dt)
