"""D-R10RL-KTRL-DVB-1 (MEASURED on Thor 2026-12-16): the trainer read the NavSim camera rotation through a QUATERNION while the deployed bridge reads
the rig record's MATRIX; the round trip moved every A1 rotation by up to 6.1e-16 and the lift grid by 2.3e-10, and KT-RL's bar is bit-identity.

An extrinsics entry that carries ``R_cam_to_rig`` is now read through that matrix (``tanitad.data.exact_rotation``).  Pinned here:
* the exact route gives the BRIDGE's camera and lift grid bit for bit (``rig6.rig_camera``: ``RigCamera(R = tensor(M, float64), t)``);
* an entry without the matrix reads exactly as before (the quaternion), through the trainer's own reader;
* a matrix of another camera, a non-rotation and a malformed matrix are REFUSED (the trainer exits, never falls back)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tanitad.data import exact_rotation as XR
from tanitad.data.physicalai import FrontWideExtrinsics
from tanitad.data.rig_projection import RigCamera
from tanitad.data.calib import PHYSICALAI_WIDE120_256x640 as FRAME
from tanitad.models.bev_lift import build_lift_geometry, camera_from_extrinsics

_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")   # refc_v3_train lives here; the Thor suite runner puts only stack/ + taniteval/ on PYTHONPATH
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


def _rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    # a camera looking forward (x fwd, y left, z up rig; +z boresight, +x right, +y down camera)
    base = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])
    return rz @ ry @ rx @ base


def _quat(m):
    """A quaternion of ``m`` (Shepperd), as a table builder would write it."""
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)


def _entries(n=24, seed=0):
    """Table-shaped entries whose quaternion is derived from a matrix (as nt_train_plus_eval139_extrinsics.json was)."""
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = _rot(g.uniform(-0.05, 0.05), g.uniform(-0.12, 0.05), g.uniform(-0.02, 0.02))
        qx, qy, qz, qw = _quat(m)
        e = {"qx": qx, "qy": qy, "qz": qz, "qw": qw, "x": float(g.uniform(1.4, 1.8)), "y": float(g.uniform(-0.05, 0.05)), "z": float(g.uniform(1.8, 2.3))}
        out.append((e, m))
    return out


def _bridge_camera(m, e):
    """rig6.rig_camera's construction: the matrix and the translation, float64, nothing else."""
    return RigCamera(R_cam_to_rig=torch.tensor(m.tolist(), dtype=torch.float64), t_cam_in_rig=torch.tensor([e["x"], e["y"], e["z"]], dtype=torch.float64), frame=FRAME)


def _trainer():
    import refc_v3_train as T
    return T


def test_the_round_trip_is_not_exact_on_this_population():
    """The premise (the control that the exact route is needed at all): the quaternion route misses the matrix on some entries."""
    diffs = [float(np.abs(FrontWideExtrinsics(**e).rotation_cam_to_vehicle() - m).max()) for e, m in _entries()]
    assert max(diffs) > 0.0 and max(diffs) < 1e-12


def test_the_exact_entry_gives_the_bridge_camera_and_grid_bit_for_bit():
    T = _trainer()
    n_grid_differs_on_the_old_route = 0
    for e, m in _entries():
        x = T._extr_from_obj({**e, XR.KEY: m.tolist()}, "t.json", "c")
        assert isinstance(x, XR.ExactRotationExtrinsics)
        cam_x, cam_b = camera_from_extrinsics(x, FRAME), _bridge_camera(m, e)
        assert torch.equal(cam_x.R_cam_to_rig, cam_b.R_cam_to_rig) and torch.equal(cam_x.t_cam_in_rig, cam_b.t_cam_in_rig)
        gx = build_lift_geometry(x, frame=FRAME, stride=16)
        gb = build_lift_geometry(cam_b, frame=FRAME, stride=16)
        assert torch.equal(gx.grid, gb.grid) and torch.equal(gx.valid, gb.valid)
        gq = build_lift_geometry(T._extr_from_obj(e, "t.json", "c"), frame=FRAME, stride=16)
        n_grid_differs_on_the_old_route += int(not torch.equal(gq.grid, gb.grid))
    print("entries whose quaternion-route grid differs from the bridge's:", n_grid_differs_on_the_old_route)


def test_an_entry_without_the_matrix_reads_exactly_as_before():
    T = _trainer()
    for e, _m in _entries(6, seed=3):
        x = T._extr_from_obj(e, "t.json", "c")
        assert type(x) is FrontWideExtrinsics
        assert np.array_equal(x.rotation_cam_to_vehicle(), FrontWideExtrinsics(**e).rotation_cam_to_vehicle())


@pytest.mark.parametrize("bad", ["other_camera", "scaled", "shape", "nan"])
def test_a_wrong_matrix_is_refused_and_the_trainer_exits(bad):
    T = _trainer()
    e, m = _entries(1, seed=5)[0]
    mm = {"other_camera": _rot(0.01, -0.05, 0.0), "scaled": m * 1.001, "shape": m[:2], "nan": np.where(np.eye(3) > 0, np.nan, m)}[bad]
    with pytest.raises(ValueError):
        XR.from_entry(mm.tolist(), FrontWideExtrinsics(**e), where="t")
    with pytest.raises(SystemExit):
        T._extr_from_obj({**e, XR.KEY: mm.tolist()}, "t.json", "c")


def test_the_table_reader_carries_the_matrix_per_clip(tmp_path):
    T = _trainer()
    ents = _entries(4, seed=9)
    tab = {f"clip{i}": ({**e, XR.KEY: m.tolist()} if i % 2 == 0 else e) for i, (e, m) in enumerate(ents)}
    p = tmp_path / "t.json"
    p.write_text(json.dumps(tab), encoding="utf-8")
    single, table = T._read_rig_extrinsics(str(p))
    assert single is None and sorted(table) == sorted(tab)
    for i, (e, m) in enumerate(ents):
        x = table[f"clip{i}"]
        if i % 2 == 0:
            assert isinstance(x, XR.ExactRotationExtrinsics) and np.array_equal(x.rotation_cam_to_vehicle(), m)
        else:
            assert type(x) is FrontWideExtrinsics
