"""The planner's label workers import this module by name. It calls the original (r10_code/navsim_pdm_targets.py) UNCHANGED and hands its result back untouched; beside it, it writes down what NAVSIM's own
scorer already knew: when a plan leaves the road / collides / gets too close, whether it drives against traffic, its raw progress, and the reference driver's path. One record per scene, appended to
$HACT_EXTRAS_DIR/<host pid>.pkl. Training labels only; nothing here is read at inference."""
import atexit, hashlib, importlib.util, os, pickle, sys, time
import numpy as np

_s = importlib.util.spec_from_file_location("navsim_pdm_targets_orig", "/home/nvidia/r8ns/nt/r10_code/navsim_pdm_targets.py")
_o = importlib.util.module_from_spec(_s); sys.modules["navsim_pdm_targets_orig"] = _o; _s.loader.exec_module(_o)
_F = {}


def __getattr__(k):
    return getattr(_o, k)


def _rel(xy, p):
    c, s = np.cos(p[2]), np.sin(p[2]); d = np.asarray(xy, np.float64)[..., :2] - p[:2]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def extras(parts, plans8):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex as A, MultiMetricIndex as M, WeightedMetricIndex as WI
    sc = _o._S["scorer"]; _t, ego, _obs, line = parts[0], parts[1], parts[2], parts[3]
    e = np.array([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading]); st = np.asarray(sc._states[0, ::5], np.float64)
    t = lambda x: np.where(np.isfinite(x), np.minimum(np.where(np.isfinite(x), x, 0), 254), 255).astype(np.uint8)[1:]
    off = sc._ego_areas[:, :, A.NON_DRIVABLE_AREA]; onc = sc._ego_areas[:, :, A.ONCOMING_TRAFFIC]
    try:
        from shapely.geometry import Point
        s0 = float(line.project(Point(ego.center.x, ego.center.y)))
        cl = _rel(np.asarray(line.interpolate(np.clip(s0 + np.arange(25) * 5.0, 0, line.length), as_array=True), np.float64), e)
    except Exception as x:                                                  # said in the record, never silently
        cl = repr(x)[:200]
    return {"t_us": int(ego.time_point.time_us), "sha": hashlib.sha256(np.ascontiguousarray(plans8, np.float32).tobytes()).hexdigest()[:16],
            "nc2": np.round(sc._multi_metrics[M.NO_COLLISION][1:] * 2).astype(np.uint8), "ddc2": np.round(sc._weighted_metrics[WI.DRIVING_DIRECTION][1:] * 2).astype(np.uint8),
            "t_nc": t(sc._collision_time_idcs), "t_ttc": t(sc._ttc_time_idcs), "t_dac": np.where(off.any(1), off.argmax(1), 255).astype(np.uint8)[1:], "t_onc": np.where(onc.any(1), onc.argmax(1), 255).astype(np.uint8)[1:],
            "prog": sc._progress_raw[1:].astype(np.float32), "prog_ref": np.float32(sc._progress_raw[0]), "mult_ref": np.float32(sc._multi_metrics[:, 0].prod()),
            "ref": np.concatenate([_rel(st, e), (st[:, 2:3] - e[2] + np.pi) % (2 * np.pi) - np.pi, st[:, 3:4]], 1).astype(np.float32), "line": cl if isinstance(cl, str) else cl.astype(np.float32)}


def score_plans(parts, plans8):
    out = _o.score_plans(parts, plans8); d = os.environ.get("HACT_EXTRAS_DIR")
    if d:
        if "f" not in _F:
            _F["f"] = open(os.path.join(d, f"{os.getpid()}_{int(time.time())}.pkl"), "ab"); atexit.register(_F["f"].close)
        pickle.dump(extras(parts, plans8), _F["f"], protocol=4); _F["f"].flush()
    return out
