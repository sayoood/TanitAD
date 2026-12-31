"""An extrinsics-table entry that carries its camera rotation as the EXACT matrix (D-R10RL-KTRL-DVB-1, 2026-12-16).

Why it exists (MEASURED on Thor 2026-12-16): the NavSim per-clip table (`nt_train_plus_eval139_extrinsics.json`) stores the stitch's virtual camera
rotation as a QUATERNION, built from the rig record's matrix ``virtual_R_cam_to_lidar``; the deployed bridge (`refcv6 rig6.rig_camera`) uses that
matrix directly.  The round trip moves every rotation by up to 6.1e-16 (21 of 21 A1 rigs differ, the translation is bit-exact on 21 of 21), and the
lift grid, cast to float32, then differs by 2.3e-10 between the trainer's route and the bridge's: KT-RL's pre-registered bar is bit-identity.

An entry that carries ``R_cam_to_rig`` (row-major 3 x 3) is read through :class:`ExactRotationExtrinsics`, whose rotation IS that matrix; an entry
without it reads exactly as before (the quaternion).  The matrix is REFUSED unless it is orthonormal and agrees with the entry's own quaternion (a
matrix attached to the wrong clip is a different camera, not a rounding)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tanitad.data.physicalai import FrontWideExtrinsics

#: the matrix must agree with the entry's own quaternion to this (MEASURED round trip: 6.1e-16; a wrong rig differs by >= 1e-3)
QUAT_MATRIX_TOL = 1e-9
#: |R R^T - I| and |det R - 1| bound
ORTHO_TOL = 1e-9
KEY = "R_cam_to_rig"


@dataclass(frozen=True)
class ExactRotationExtrinsics(FrontWideExtrinsics):
    """:class:`FrontWideExtrinsics` whose rotation is the stored matrix (row-major, float64), not the quaternion."""
    R: tuple = ()

    def __post_init__(self):
        if len(self.R) != 9:
            raise ValueError(f"[exact-rotation] R has {len(self.R)} values, not 9")

    def rotation_cam_to_vehicle(self) -> np.ndarray:
        return np.asarray(self.R, dtype=np.float64).reshape(3, 3).copy()


def from_entry(matrix, base: FrontWideExtrinsics, *, where: str = "") -> ExactRotationExtrinsics:
    """``matrix`` (3 x 3 nested lists) + ``base`` (the entry read the old way) -> the exact entry, or ``ValueError``."""
    try:
        m = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as ex:
        raise ValueError(f"[exact-rotation] {where}: {KEY} is not numeric ({ex})") from None
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError(f"[exact-rotation] {where}: {KEY} must be a finite 3 x 3 matrix, got shape {m.shape}")
    ortho = float(max(np.abs(m @ m.T - np.eye(3)).max(), abs(float(np.linalg.det(m)) - 1.0)))
    if ortho > ORTHO_TOL:
        raise ValueError(f"[exact-rotation] {where}: {KEY} is not a rotation (orthonormality / det off by {ortho:.3e} > {ORTHO_TOL})")
    dq = float(np.abs(m - base.rotation_cam_to_vehicle()).max())
    if dq > QUAT_MATRIX_TOL:
        raise ValueError(f"[exact-rotation] {where}: {KEY} differs from the entry's own quaternion by {dq:.3e} > {QUAT_MATRIX_TOL}: a matrix of another camera")
    return ExactRotationExtrinsics(qx=base.qx, qy=base.qy, qz=base.qz, qw=base.qw, x=base.x, y=base.y, z=base.z,
                                   R=tuple(float(v) for v in m.reshape(-1)))
