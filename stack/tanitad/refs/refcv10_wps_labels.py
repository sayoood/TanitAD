"""refcv10 P1 / R10-WPS -- the LABEL STORE for waypoint scene supervision (numpy only; no torch, no nuplan at import).

What a label IS here (and why it is not a per-candidate table)
---------------------------------------------------------------
The supervised objects are the BEV features the planner's `bev_wp` sampler reads at EVERY candidate's OWN waypoints. The candidates are produced by the model
(117 anchors + extras, NOISED during training), so their waypoints cannot be known when the store is built. The store therefore holds, per NAVSIM token, the
SCENE the labels are functions of, and the trainer evaluates the label at the sampled address, online, in the t0 ego frame:

* ``drv``    the drivable-area mask at the planner BEV frame (`refcv10_bevsem_labels.PLANNER_FRAME`: x 0..60 m, y +-16 m, 0.25 m -> 240 x 128, the SAME cell
             convention as `bev_raster.BEVGrid`), bit-packed. DRIVABLE = the union of nuPlan ROADBLOCK, ROADBLOCK_CONNECTOR, INTERSECTION and CARPARK_AREA polygons,
             i.e. the layers NAVSIM's PDM scorer builds its drivable-area map from (`pdm_occupancy_map.PDMDrivableMap.from_simulation`, read on the dev-box devkit).
             Not R10-BEV's `road` class (LANE + INTERSECTION), which is the TransFuser class and is narrower than what DAC scores.
* ``boxes``  for each of the 8 future frames k = 1..8 (t0 + 0.5 k s: NAVSIM's 2 Hz OpenScene frames, 4 s), every annotated object's oriented box
             (x, y, yaw, length, width) in the **t0** ego frame, transformed from the frame's own ego frame by the two GLOBAL ego poses. All 7 annotated classes are kept
             (vehicle, pedestrian, bicycle, czone_sign, barrier, traffic_cone, generic_object: the PDM observation's set; P5's audit is why static obstacles count) and
             the class code is stored, so a later arm can filter. A box that cannot come within `D_CLIP_M` of any cell of the frame is dropped at build time (it cannot
             change a label: the distance is clipped).

Label definitions, per waypoint (x, y) of slot s (time t_s = V3_HORIZONS[s] / 10 s), in the t0 ego frame (x forward, y LEFT):
  valid        the waypoint lies inside the frame (the sampler's own grid: outside it `grid_sample(padding_mode="zeros")` reads nothing, so there is no feature to
               supervise) AND t_s <= `LABEL_HORIZON_S` (4 s: NAVSIM's 8 frames and PDM's horizon; the 5 s and 6 s slots are never labelled) AND the window has a record.
  drivable     the `drv` cell containing the point (nearest-cell, hard label).
  distance     `min(d, D_CLIP_M)`, d = the euclidean distance from the point to the nearest agent box AT FRAME k(s) = t_s / 0.5 (0 inside a box; `D_CLIP_M` if none).
  occupied     `d <= EGO_HALF_WIDTH_M` (1.149 m, NAVSIM's ego half-width): "an ego disc of the ego's half-width centred on the waypoint touches an agent box at that
               waypoint's OWN time". A deliberate PROXY: PDM scores the oriented ego box, which needs a heading a per-waypoint label does not carry.

Reproducibility: the file is a DETERMINISTIC zip (fixed timestamps, ZIP_STORED, sorted tokens, no zlib) so the same inputs give the same bytes; its md5 is what the
launch binds. Failure to read is a refusal, never a skip.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import zipfile

import numpy as np

from tanitad.refs import refcv10_bevsem_labels as BL

SCHEMA = "tanitad.r10_wps/1"
FRAME = BL.PLANNER_FRAME                       # x 0..60 m, y +-16 m, 0.25 m -> (240, 128)
DT_FRAME_S = 0.5                               # NAVSIM / OpenScene frame interval
N_FRAMES = 8                                   # future frames k = 1..8 (4 s)
LABEL_HORIZON_S = 4.0
D_CLIP_M = 10.0
EGO_HALF_WIDTH_M = 1.149                       # NAVSIM ego width 2.297 m / 2
DEFAULT_NOW_ROW = 9                            # the trainer's raw row of t0 (v2ep `nt.raw_now_row`), as R10-BEV
AGENT_CLASSES = ("vehicle", "pedestrian", "bicycle", "czone_sign", "barrier", "traffic_cone", "generic_object")
DRIVABLE_LAYERS = ("ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA")
ARRAYS = ("token", "clip_id", "drv", "box_off", "boxes", "box_cls", "meta")


# ---------------------------------------------------------------------------------------------------------------------------------- geometry
def rel_xyh(pose_f, pose_0):
    """The pose `pose_f` (global x, y, heading) expressed in the frame of `pose_0`: -> (x, y, heading)."""
    dx, dy = float(pose_f[0]) - float(pose_0[0]), float(pose_f[1]) - float(pose_0[1])
    c, s = math.cos(float(pose_0[2])), math.sin(float(pose_0[2]))
    return (c * dx + s * dy, -s * dx + c * dy, float(pose_f[2]) - float(pose_0[2]))


def boxes_to_t0(boxes_f, pose_f, pose_0) -> np.ndarray:
    """OpenScene boxes of frame f (columns x, y, z, length, width, height, yaw; in f's own ego frame) -> float32 [n, 5] (x, y, yaw, length, width) in the t0 ego frame."""
    b = np.asarray(boxes_f, dtype=np.float64).reshape(-1, 7)
    if len(b) == 0:
        return np.zeros((0, 5), np.float32)
    rx, ry, rh = rel_xyh(pose_f, pose_0)
    c, s = math.cos(rh), math.sin(rh)
    x = c * b[:, 0] - s * b[:, 1] + rx
    y = s * b[:, 0] + c * b[:, 1] + ry
    yaw = (b[:, 6] + rh + math.pi) % (2.0 * math.pi) - math.pi
    return np.stack([x, y, yaw, b[:, 3], b[:, 4]], axis=1).astype(np.float32)


def relevant(boxes5: np.ndarray, frame: BL.FrameSpec = FRAME, d_clip: float = D_CLIP_M) -> np.ndarray:
    """bool [n]: the box CAN come within `d_clip` of some point of the frame (centre inside the frame grown by d_clip + half the box diagonal): conservative, never drops a box that matters."""
    if len(boxes5) == 0:
        return np.zeros((0,), bool)
    r = d_clip + 0.5 * np.hypot(boxes5[:, 3], boxes5[:, 4])
    x, y = boxes5[:, 0], boxes5[:, 1]
    return (x > -r) & (x < frame.x_fwd_m + r) & (y > -frame.y_half_m - r) & (y < frame.y_half_m + r)


def rasterize_drivable(polygons) -> np.ndarray:
    """polygons: list of ego-frame (N, 2) exteriors (metres, t0 ego frame) -> bool [240, 128], through R10-BEV's own rasteriser (the devkit's orientation and truncation)."""
    return BL.rasterize({1: ("polygon", list(polygons))}, FRAME) == 1


def pack_drv(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, bool)
    if a.shape != FRAME.shape:
        raise ValueError(f"drivable mask {a.shape} is not the frame {FRAME.shape}")
    return np.packbits(a.reshape(-1))


def unpack_drv(bits: np.ndarray) -> np.ndarray:
    n = FRAME.shape[0] * FRAME.shape[1]
    return np.unpackbits(np.asarray(bits, np.uint8))[:n].reshape(FRAME.shape).astype(np.uint8)


def point_box_distance(px, py, box) -> float:
    """euclidean distance from the point to the oriented rectangle box = (x, y, yaw, length, width); 0 inside."""
    cx, cy, yaw, ln, wd = [float(v) for v in box]
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - cx, py - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(u) - 0.5 * ln, 0.0), max(abs(v) - 0.5 * wd, 0.0))


def reference_point_labels(drv_u8: np.ndarray, boxes_per_slot, xy) -> dict:
    """The ORACLE: a pure-python/numpy brute force of the label definitions in the module docstring. `drv_u8` [240, 128]; `boxes_per_slot[s]` = float [n_s, 5] (the boxes at
    waypoint slot s's frame); `xy` [S_lab, 2] one candidate's labelled waypoints. -> {"valid", "drivable", "distance", "occupied"} each [S_lab]. The trainer's torch path is
    tested equal to this on random scenes."""
    S = len(xy)
    out = {k: np.zeros(S, dtype=t) for k, t in (("valid", bool), ("drivable", np.uint8), ("distance", np.float64), ("occupied", bool))}
    nx, ny = FRAME.shape
    for s in range(S):
        x, y = float(xy[s][0]), float(xy[s][1])
        if not (0.0 <= x < FRAME.x_fwd_m and -FRAME.y_half_m <= y < FRAME.y_half_m):
            out["distance"][s] = D_CLIP_M
            continue
        out["valid"][s] = True
        i, j = int(math.floor(x / FRAME.cell_m)), int(math.floor((y + FRAME.y_half_m) / FRAME.cell_m))
        out["drivable"][s] = int(drv_u8[min(i, nx - 1), min(j, ny - 1)])
        d = min([point_box_distance(x, y, b) for b in boxes_per_slot[s]] + [D_CLIP_M])
        out["distance"][s] = d
        out["occupied"][s] = d <= EGO_HALF_WIDTH_M
    return out


# ---------------------------------------------------------------------------------------------------------------------------------- the store
def file_md5(path) -> str:
    h = hashlib.md5()
    with open(str(path), "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_store(path, tokens, clip_ids, drv_list, boxes_list, meta: dict) -> dict:
    """tokens / clip_ids: [n]; drv_list[i]: bool/uint8 [240, 128]; boxes_list[i]: a list of N_FRAMES float [n_k, 5] arrays or (array, class-code array) pairs.
    Rows are sorted by token and the zip carries fixed timestamps, so the same inputs give the same bytes. -> {"path", "md5", "n_tokens", "k_max", ...}."""
    tokens, clip_ids = [str(t) for t in tokens], [str(c) for c in clip_ids]
    n = len(tokens)
    if not (n == len(clip_ids) == len(drv_list) == len(boxes_list)):
        raise SystemExit("[r10-wps] write_store: token / clip_id / drv / boxes lengths disagree")
    if len(set(tokens)) != n or len(set(clip_ids)) != n:
        raise SystemExit("[r10-wps] write_store: a token or a clip id appears twice")
    order = np.argsort(np.asarray(tokens)) if n else np.zeros(0, int)
    drv = np.zeros((n, (FRAME.shape[0] * FRAME.shape[1] + 7) // 8), np.uint8)
    off, rows, cls, k_max = [0], [], [], 0
    for oi, i in enumerate(order):
        drv[oi] = pack_drv(drv_list[i])
        fr = boxes_list[i]
        if len(fr) != N_FRAMES:
            raise SystemExit(f"[r10-wps] write_store: token {tokens[i]} has {len(fr)} frames of boxes, not {N_FRAMES}")
        for k in range(N_FRAMES):
            item = fr[k]
            b, c = item if isinstance(item, tuple) else (item, np.zeros(len(item), np.uint8))
            b = np.asarray(b, np.float32).reshape(-1, 5)
            if len(b) != len(c):
                raise SystemExit("[r10-wps] write_store: boxes and class codes disagree")
            rows.append(b)
            cls.append(np.asarray(c, np.uint8))
            k_max = max(k_max, len(b))
            off.append(off[-1] + len(b))
    boxes = np.concatenate(rows, 0) if rows else np.zeros((0, 5), np.float32)
    box_cls = np.concatenate(cls, 0) if cls else np.zeros((0,), np.uint8)
    drv_cells = int(np.unpackbits(drv).sum()) if n else 0
    meta = dict(meta, schema=SCHEMA, n_tokens=n, k_max=int(k_max), n_boxes=int(len(boxes)), drv_cells=drv_cells, frame=dict(x_fwd_m=FRAME.x_fwd_m, y_half_m=FRAME.y_half_m, cell_m=FRAME.cell_m),
                shape=list(FRAME.shape), n_frames=N_FRAMES, dt_frame_s=DT_FRAME_S, label_horizon_s=LABEL_HORIZON_S, d_clip_m=D_CLIP_M, ego_half_width_m=EGO_HALF_WIDTH_M,
                classes=list(AGENT_CLASSES), drivable_layers=list(DRIVABLE_LAYERS), now_row=int(meta.get("now_row", DEFAULT_NOW_ROW)))
    arrs = {"token": np.asarray(tokens)[order] if n else np.zeros(0, "U1"), "clip_id": np.asarray(clip_ids)[order] if n else np.zeros(0, "U1"), "drv": drv,
            "box_off": np.asarray(off, np.int64), "boxes": boxes, "box_cls": box_cls, "meta": np.asarray(json.dumps(meta, sort_keys=True))}
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with zipfile.ZipFile(str(path), "w", zipfile.ZIP_STORED) as zf:
        for name in ARRAYS:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arrs[name], allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, 0o644 << 16
            zf.writestr(zi, buf.getvalue())
    return {"path": str(path), "md5": file_md5(path), "n_tokens": n, "k_max": int(k_max), "n_boxes": int(len(boxes)), "drv_cells": drv_cells, "bytes": os.path.getsize(str(path))}


class WpsStore:
    """The md5-bound reader. Read-only, picklable, fork-safe. REFUSES a different file (md5), a wrong schema / frame, an empty store, a store with no drivable cell at all
    and a store with no box at all (a head trained on constant labels would learn the prior and read as a result)."""

    def __init__(self, path, expect_md5):
        self.path = str(path)
        if not expect_md5:
            raise SystemExit("[r10-wps] --r10-wps-labels-md5 is not set: the launch must bind the exact label file")
        self.md5 = file_md5(self.path)
        if self.md5 != str(expect_md5).strip().lower():
            raise SystemExit(f"[r10-wps] md5 mismatch: {self.path} is {self.md5}, the launch binds {expect_md5}: a different file is a different experiment")
        z = np.load(self.path, allow_pickle=False)
        miss = [k for k in ARRAYS if k not in z.files]
        if miss:
            raise SystemExit(f"[r10-wps] {self.path} is not a {SCHEMA} store: missing {miss}")
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("schema") != SCHEMA:
            raise SystemExit(f"[r10-wps] {self.path}: schema {self.meta.get('schema')!r} != {SCHEMA!r}")
        fr = self.meta.get("frame") or {}
        if (float(fr.get("x_fwd_m", -1)), float(fr.get("y_half_m", -1)), float(fr.get("cell_m", -1))) != (FRAME.x_fwd_m, FRAME.y_half_m, FRAME.cell_m) \
                or int(self.meta.get("n_frames", -1)) != N_FRAMES or float(self.meta.get("dt_frame_s", -1)) != DT_FRAME_S:
            raise SystemExit(f"[r10-wps] {self.path}: frame {fr} / n_frames {self.meta.get('n_frames')} / dt {self.meta.get('dt_frame_s')} is not the planner frame this build reads")
        self.tokens, self.clip_ids = [str(t) for t in z["token"]], [str(c) for c in z["clip_id"]]
        self._drv, self._off, self._boxes, self._cls = np.asarray(z["drv"], np.uint8), np.asarray(z["box_off"], np.int64), np.asarray(z["boxes"], np.float32), np.asarray(z["box_cls"], np.uint8)
        n = len(self.clip_ids)
        if n == 0:
            raise SystemExit(f"[r10-wps] {self.path} holds no token")
        if len(set(self.clip_ids)) != n:
            raise SystemExit(f"[r10-wps] {self.path}: a clip id appears twice")
        if self._drv.shape[0] != n or len(self._off) != n * N_FRAMES + 1:
            raise SystemExit(f"[r10-wps] {self.path}: the arrays disagree on the token count {n}")
        if int(self.meta.get("drv_cells", 0)) <= 0 or int(np.unpackbits(self._drv).sum()) <= 0:
            raise SystemExit(f"[r10-wps] {self.path} has no drivable cell in any token: the drivable head would learn 'never' (and the lever would read as a result)")
        if len(self._boxes) == 0:
            raise SystemExit(f"[r10-wps] {self.path} has no agent box in any token: the occupancy / distance heads would learn the constant")
        self.k_max = int(np.max(np.diff(self._off))) if len(self._off) > 1 else 0
        if self.k_max != int(self.meta.get("k_max", -1)):
            raise SystemExit(f"[r10-wps] {self.path}: k_max {self.k_max} (arrays) != {self.meta.get('k_max')} (header)")
        self.now_row = int(self.meta.get("now_row", DEFAULT_NOW_ROW))
        self._ix = {c: i for i, c in enumerate(self.clip_ids)}

    def __len__(self) -> int:
        return len(self.clip_ids)

    def has(self, clip_id) -> bool:
        return str(clip_id) in self._ix

    def drivable(self, clip_id):
        i = self._ix.get(str(clip_id))
        return None if i is None else unpack_drv(self._drv[i])

    def boxes(self, clip_id, k: int) -> np.ndarray:
        """float32 [n, 5] at future frame k (1..N_FRAMES)."""
        i = self._ix[str(clip_id)]
        j = i * N_FRAMES + (int(k) - 1)
        return self._boxes[self._off[j]:self._off[j + 1]].copy()

    def classes(self, clip_id, k: int) -> np.ndarray:
        i = self._ix[str(clip_id)]
        j = i * N_FRAMES + (int(k) - 1)
        return self._cls[self._off[j]:self._off[j + 1]].copy()
