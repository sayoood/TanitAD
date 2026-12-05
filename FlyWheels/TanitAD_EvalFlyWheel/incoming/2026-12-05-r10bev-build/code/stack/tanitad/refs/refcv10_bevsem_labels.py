"""refcv10 R10-BEV -- NAVSIM BEV-semantic LABELS (the offline builder, the store, the reader).

What this is
------------
TransFuser's BEV-semantic target (NAVSIM devkit `navsim/agents/transfuser/transfuser_features.py`,
`TransfuserTargetBuilder._compute_bev_semantic_map`, read VERBATIM from the v2.0 devkit on the dev box,
`C:/Users/Admin/navsim-crun/devkit`; the Thor v1.1 copy is UNVERIFIED but the builder is the same file lineage):
seven classes, ordered, later classes OVERWRITE earlier ones,

    0 background
    1 road          polygon   LANE, INTERSECTION                       (nuPlan map)
    2 walkway       polygon   WALKWAYS                                 (nuPlan map)
    3 centerline    linestring LANE, LANE_CONNECTOR baseline paths, cv2 thickness 2
    4 static_object box        CZONE_SIGN, BARRIER, TRAFFIC_CONE, GENERIC_OBJECT   (annotations at t0)
    5 vehicle       box        VEHICLE
    6 pedestrian    box        PEDESTRIAN                              (BICYCLE and EGO are in no class: devkit behaviour)

Frame
-----
The devkit rasterises a 128 x 256 map at 0.25 m: x forward 0..32 m, y +-32 m, ego at t0 (`NAVSIM_FRAME`). The final array F is
`np.rot90(M)[::-1]` of the cv2 canvas M, which is `M.T`: **F[i, j]: i = x / cell, j = (y + y_half) / cell** -- the SAME cell
convention as `tanitad.data.bev_raster.BEVGrid` (row = x forward, column = y, column 0 = y of -y_half). So the same code at
`PLANNER_FRAME` (x 0..60 m, y +-16 m, 0.25 m -> 240 x 128, the planner's own extent at 2x the planner's 0.5 m) gives labels that
align cell for cell with the model's pooled planner BEV (`PlannerBEVPool`, 120 x 64 at 0.5 m) after a x2 upsample.

Fidelity control: `rasterize_scene(..., spec=NAVSIM_FRAME, query_radius_m=32.0)` must equal the devkit's own builder BIT FOR BIT
(`tests/test_r10_bevsem.py::test_known_value_*` is the synthetic arm; `bevsem_devkit_parity.py` in the package runs it on real
navtest tokens). The ONLY intended differences at PLANNER_FRAME are the frame and the map-query radius (a circle that covers the
extent's far corner, not the devkit's 32 m).

Import discipline: numpy + cv2 at call time only; `nuplan` / `shapely` / `navsim` only inside `rasterize_scene` / the builder, so the
store, the reader and the pure rasteriser import on the trainer and in the tests with no NAVSIM install.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zlib
from dataclasses import asdict, dataclass

import numpy as np

SCHEMA = "tanitad.r10_bev_sem/1"
CLASS_NAMES = ("background", "road", "walkway", "centerline", "static_object", "vehicle", "pedestrian")
N_CLASSES = len(CLASS_NAMES)
IGNORE = 255
#: the devkit's class table, as data (label -> (kind, names)); `nuplan` enums are resolved by NAME at build time
CLASS_SPEC = {
    1: ("polygon", ("LANE", "INTERSECTION")),
    2: ("polygon", ("WALKWAYS",)),
    3: ("linestring", ("LANE", "LANE_CONNECTOR")),
    4: ("box", ("czone_sign", "barrier", "traffic_cone", "generic_object")),
    5: ("box", ("vehicle",)),
    6: ("box", ("pedestrian",)),
}
LINESTRING_THICKNESS = 2          # transfuser_features._compute_map_linestring_mask


@dataclass(frozen=True)
class FrameSpec:
    """x forward 0..x_fwd_m, y +-y_half_m, cell_m: F[i, j] = cell (x = (i+.5) cell, y = -y_half + (j+.5) cell)."""
    x_fwd_m: float
    y_half_m: float
    cell_m: float = 0.25

    @property
    def shape(self) -> tuple:                       # (rows = x, cols = y)
        return (int(round(self.x_fwd_m / self.cell_m)), int(round(2.0 * self.y_half_m / self.cell_m)))

    @property
    def covering_radius_m(self) -> float:           # a circle around the ego that covers the whole extent
        return float(math.hypot(self.x_fwd_m, self.y_half_m))


#: TransFuser's own frame (transfuser_config: bev_pixel 256 x 128, size 0.25, lidar +-32 m): 128 x 256
NAVSIM_FRAME = FrameSpec(32.0, 32.0, 0.25)
#: the refcv10 planner's BEV extent (GRID_DEFAULT: 60 m x +-16 m) at 0.25 m: 240 x 128. The model's pooled BEV is 120 x 64 at 0.5 m.
PLANNER_FRAME = FrameSpec(60.0, 16.0, 0.25)


# ---------------------------------------------------------------------------------------------------------------- #
# the pure rasteriser (ego-frame geometry in, uint8 map out)                                                         #
# ---------------------------------------------------------------------------------------------------------------- #
def _to_pixel(coords: np.ndarray, spec: FrameSpec) -> np.ndarray:
    """transfuser `_coords_to_pixel`: (N, 1, 2) local metres -> int32 (x_px, y_px); truncation toward zero, as the devkit does."""
    centre = np.array([[0.0, spec.y_half_m / spec.cell_m]])
    return ((coords / spec.cell_m) + centre).astype(np.int32)


def rasterize(ops: dict, spec: FrameSpec) -> np.ndarray:
    """ops: {label: (kind, [ndarray (N, 2) ego-frame metres, ...])} for labels 1..6 (a missing label draws nothing). Returns uint8
    [rows, cols] in `spec`, later labels overwriting earlier ones. Mirrors `_compute_bev_semantic_map` operation for operation."""
    import cv2
    nx, ny = spec.shape
    out = np.zeros((nx, ny), dtype=np.uint8)
    for label in sorted(CLASS_SPEC):
        kind, geoms = ops.get(label, (CLASS_SPEC[label][0], []))
        canvas = np.zeros((ny, nx), dtype=np.uint8)               # the devkit's `bev_semantic_frame[::-1]`
        for g in geoms:
            pts = _to_pixel(np.asarray(g, dtype=np.float64).reshape((-1, 1, 2)), spec)
            if kind == "linestring":
                cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=LINESTRING_THICKNESS)
            else:                                                  # polygon and box: cv2.fillPoly of the exterior
                cv2.fillPoly(canvas, [pts], color=255)
        mask = np.rot90(canvas)[::-1] > 0                          # the devkit's own orientation step
        out[mask] = label
    return out


# ---------------------------------------------------------------------------------------------------------------- #
# the NAVSIM / nuPlan layer (lazy imports)                                                                           #
# ---------------------------------------------------------------------------------------------------------------- #
def _local(geometry, ego_xyh):
    """transfuser `_geometry_local_coords`, verbatim (shapely affine: translate to the ego origin, then rotate by -heading)."""
    from shapely import affinity
    x, y, h = ego_xyh
    a, b, d, e = math.cos(h), math.sin(h), -math.sin(h), math.cos(h)
    return affinity.affine_transform(affinity.affine_transform(geometry, [1, 0, 0, 1, -x, -y]), [a, b, d, e, 0, 0])


def rasterize_scene(map_api, ego_xyh, names, boxes, spec: FrameSpec = PLANNER_FRAME, query_radius_m: float | None = None) -> np.ndarray:
    """One token's label. `map_api` = nuPlan map API of the token's map; `ego_xyh` = the t0 ego pose in the GLOBAL frame
    (`frame.ego_status.ego_pose[:3]`); `names` / `boxes` = `frame.annotations.names / .boxes` of the t0 frame (boxes: x, y, z, l, w, h, yaw in
    the EGO frame). `query_radius_m` defaults to the radius that covers `spec`; pass 32.0 with NAVSIM_FRAME to reproduce the devkit exactly."""
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import Point2D, StateSE2
    from nuplan.common.maps.abstract_map import SemanticMapLayer
    radius = float(spec.covering_radius_m + 1.0 if query_radius_m is None else query_radius_m)
    point = Point2D(float(ego_xyh[0]), float(ego_xyh[1]))
    ops: dict = {}
    for label, (kind, layer_names) in CLASS_SPEC.items():
        if kind == "box":
            geoms = []
            for nm, bx in zip(names, boxes):
                if str(nm) in layer_names:
                    x, y, heading = bx[0], bx[1], bx[-1]
                    obox = OrientedBox(StateSE2(x, y, heading), bx[3], bx[4], bx[5])
                    geoms.append(np.array(obox.geometry.exterior.coords))
            ops[label] = (kind, geoms)
            continue
        layers = [getattr(SemanticMapLayer, n) for n in layer_names]
        objs = map_api.get_proximal_map_objects(point=point, radius=radius, layers=layers)
        geoms = []
        for layer in layers:
            for mo in objs[layer]:
                if kind == "polygon":
                    geoms.append(np.array(_local(mo.polygon, ego_xyh).exterior.coords))
                else:
                    geoms.append(np.array(_local(mo.baseline_path.linestring, ego_xyh).coords))
        ops[label] = (kind, geoms)
    return rasterize(ops, spec)


# ---------------------------------------------------------------------------------------------------------------- #
# the store: one npz, zlib-compressed uint8 maps keyed by (clip_id, raw_row)                                         #
# ---------------------------------------------------------------------------------------------------------------- #
def file_md5(path) -> str:
    h = hashlib.md5()
    with open(str(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class StoreWriter:
    """Accumulates (clip_id, raw_row, uint8 [rows, cols]) records and writes the npz. `meta` is the provenance header."""

    def __init__(self, spec: FrameSpec, now_row: int, meta: dict | None = None, level: int = 9):
        self.spec, self.now_row, self.level = spec, int(now_row), int(level)
        self.meta = dict(meta or {})
        self._ids, self._rows, self._blobs = [], [], []

    def add(self, clip_id: str, raw_row: int, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        if a.shape != self.spec.shape:
            raise ValueError(f"label {a.shape} is not the store's frame {self.spec.shape}")
        if int(a[a != IGNORE].max(initial=0)) >= N_CLASSES:
            raise ValueError(f"label code >= {N_CLASSES}")
        self._ids.append(str(clip_id))
        self._rows.append(int(raw_row))
        self._blobs.append(zlib.compress(a.tobytes(), self.level))

    def __len__(self) -> int:
        return len(self._ids)

    def write(self, path) -> dict:
        if len(set(zip(self._ids, self._rows))) != len(self._ids):
            raise ValueError("duplicate (clip_id, raw_row) in the store")
        off = np.zeros(len(self._blobs) + 1, dtype=np.int64)
        for i, b in enumerate(self._blobs):
            off[i + 1] = off[i] + len(b)
        header = {"schema": SCHEMA, "classes": list(CLASS_NAMES), "ignore": IGNORE, "frame": asdict(self.spec), "shape": list(self.spec.shape),
                  "now_row": self.now_row, "compression": f"zlib{self.level}", "n": len(self._ids), "class_spec": {str(k): [v[0], list(v[1])] for k, v in CLASS_SPEC.items()},
                  "linestring_thickness": LINESTRING_THICKNESS, **self.meta}
        buf = io.BytesIO()
        np.savez(buf, meta=np.frombuffer(json.dumps(header, sort_keys=True).encode("utf-8"), dtype=np.uint8),
                 clip_ids=np.asarray(self._ids, dtype="U"), rows=np.asarray(self._rows, dtype=np.int32), off=off,
                 blob=np.frombuffer(b"".join(self._blobs), dtype=np.uint8))
        with open(str(path), "wb") as f:
            f.write(buf.getvalue())
        return {"path": str(path), "n": len(self._ids), "bytes": int(len(buf.getvalue())), "md5": file_md5(path), "payload_bytes": int(off[-1])}


class BevSemStore:
    """Read side. `get(clip_id, raw_row) -> uint8 [rows, cols] | None`. Refuses a wrong schema, a wrong md5 and a corrupt record."""

    def __init__(self, path, expect_md5: str | None = None):
        md5 = file_md5(path)
        if expect_md5 is not None and md5 != str(expect_md5).lower():
            raise SystemExit(f"[r10-bev] ⛔ label store {path!r} md5 {md5} != pinned {expect_md5} -- the launch binds the exact labels")
        z = np.load(str(path), allow_pickle=False)
        self.meta = json.loads(bytes(z["meta"].tobytes()).decode("utf-8"))
        if self.meta.get("schema") != SCHEMA:
            raise SystemExit(f"[r10-bev] ⛔ label store {path!r}: schema {self.meta.get('schema')!r} != {SCHEMA!r}")
        self.path, self.md5 = str(path), md5
        self.spec = FrameSpec(**self.meta["frame"])
        self.now_row = int(self.meta["now_row"])
        self._ids, self._rows = z["clip_ids"], z["rows"]
        self._off, self._blob = z["off"], z["blob"]
        self._index = {(str(c), int(r)): i for i, (c, r) in enumerate(zip(self._ids, self._rows))}
        if len(self._index) != len(self._ids):
            raise SystemExit(f"[r10-bev] ⛔ label store {path!r} holds a duplicate (clip, row)")

    def __len__(self) -> int:
        return len(self._index)

    def has(self, clip_id: str, raw_row: int) -> bool:
        return (str(clip_id), int(raw_row)) in self._index

    def get(self, clip_id: str, raw_row: int):
        i = self._index.get((str(clip_id), int(raw_row)))
        if i is None:
            return None
        raw = zlib.decompress(bytes(self._blob[self._off[i]:self._off[i + 1]]))
        a = np.frombuffer(raw, dtype=np.uint8)
        if a.size != self.spec.shape[0] * self.spec.shape[1]:
            raise SystemExit(f"[r10-bev] ⛔ label store {self.path!r}: record {i} has {a.size} cells, the frame is {self.spec.shape}")
        return a.reshape(self.spec.shape).copy()
