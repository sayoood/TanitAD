#!/usr/bin/env python3
"""famext -- the two metric families the refc NAVSIM bridge was missing: DISTANCE KEEPING (LONGITUDINAL) and STRATEGIC.  CPU only, 0 GPU.

Why this file exists: RUNBOOK_X2X3 step 11 and REFCV10_PLAN sec. 4 read "distance keeping UNAVAILABLE, no lead track on the NavSim bridge, n = 0" and
"STRATEGIC UNAVAILABLE".  Both were work items (CLAUDE.md: a missing metric is a work item, not a pass).  This module is them.

NOTHING IS RE-DERIVED.
  * distance keeping scores a plan with ``taniteval.lead_metrics`` (per_step_gap / distance_keeping: the programme's one gap / time-gap / TTC convention);
    this file only (1) turns the NAVSIM metric-cache agent tracks into lead tracks in the ego frame, (2) says WHICH agent is the lead, (3) labels the
    CAP-5 situation.
  * STRATEGIC calls REFe's ``strategic_family.py`` (S_DEC turn-active command adherence, S_GOAL endpoint / route progress) unchanged: ``family_arm`` /
    ``family_paired``.  It is imported from REFE_EVAL_DIR, never copied.
  * intervals use the bridge's own PDMS estimator: ``navsim_ci.paired_log_cluster_bootstrap`` (single-stage token mean, cluster = log_name, B 2000, seed 0,
    sensitivity nuplan_drive, >= 8 clusters).  Never a quadrature combination.

DEFINITIONS (every threshold is a named constant below; README.md gives the reason for each)
  frame          ego rear-axle frame at t0, x forward, y left, metres (the NAVSIM agent-output frame).  Plan / human: 8 poses at 0.5 s, origin excluded.
  agent          a tracked object of type VEHICLE or BICYCLE in the metric cache's PDMObservation (51 samples at 0.1 s, t = 0 .. 5 s).  Pedestrians and static
                 objects (cones, barriers, signs, generic) are not lead candidates; the scorer's own NC term covers them.
  corridor       lead_metrics.per_step_gap: in the PATH's local frame the agent centre is ahead with rear-face gap >= 0 and |lateral| < LEAD_LAT_M (2.0 m).
  lead of a path the nearest agent (smallest gap) inside the corridor of THAT path at t0 with gap <= LEAD_RANGE_M (40 m); if none, the agent that ENTERS the
                 corridor first within 4 s (ties: nearest).  The corridor follows the path, so a plan that swerves loses its lead (lead_metrics' own rule).
  metrics        lead_metrics.distance_keeping on the 8 plan steps: headway_min_m (tightest rear-face gap), time_gap_min_s = headway / ego speed at t0 (NaN below
                 0.5 m/s), min_ttc_s (capped 30 s = censored, n_closing reported); plus tg2_s = gap at 2.0 s / the path's own speed at 2.0 s.
  situation      from the LOGGED HUMAN path (so the slice is the same for every arm: a slice that depended on the arm could not be paired).  CAP-5 labels
                 d cut-in > c stopped > b braking > e leaving > a steady; a lead with min accel in (-2, -1] m/s^2 is f_unlabelled (reported, never folded).

    python famext.py selftest
"""
from __future__ import annotations

import importlib.util
import io
import lzma
import os
import pickle
import struct
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

# ---------------------------------------------------------------------------------------------------------------- constants
DT_S = 0.5                    # plan / human spacing
K = 8                         # poses per plan
OBS_DT_S = 0.1                # metric-cache observation spacing
STEP_IDX = tuple(5 * (k + 1) for k in range(K))   # observation indices of t = 0.5 .. 4.0 s
LEAD_RANGE_M = 40.0           # CAP-5 slice: in the corridor within 40 m ahead at t0 (CAPABILITY_CRITERIA.md CAP-5)
STEADY_ACC = 1.0              # (a) steady following: |lead accel| < 1 m/s^2 throughout
BRAKE_DECEL = 2.0             # (b) lead decelerates >= 2 m/s^2, or stops within 4 s
STOPPED_V = 0.5               # (c) lead speed < 0.5 m/s at t0 (also the "stops within 4 s" test)
LEAVE_ACC = 1.0               # (e) accelerates away: max accel >= 1 m/s^2 (the complement of (a)'s bound; not given numerically in the criteria file)
LEAD_TYPES = (0, 2)           # nuPlan TrackedObjectType VEHICLE = 0, BICYCLE = 2
SITUATIONS = ("a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving", "f_unlabelled")
MIN_SLICE_N = 50              # CAPABILITY_CRITERIA sec. 0 item 6: n < 50 is UNDERPOWERED, decides nothing
DK_METRICS = ("headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s")
TIER = "T1-family, NAVSIM v1.1 non-reactive open loop: the plan is the model's own, the agents are the LOGGED tracks (they do not react to the plan)"

# ---------------------------------------------------------------------------------------------------------------- pinned instruments
_LM = None
_NC = None


def load_taniteval(root: str = "", force: bool = False):
    """-> (lead_metrics, navsim_ci), imported from <root>/taniteval/{taniteval/lead_metrics.py, adapters/navsim_ci.py} (root = TANITEVAL_ROOT or arg).
    The package parent goes on sys.path so ``from taniteval.progress import ...`` and ``from taniteval import ci`` resolve in that tree."""
    global _LM, _NC
    if _LM is not None and not force:
        return _LM, _NC
    root = root or os.environ.get("TANITEVAL_ROOT", "")
    if not root:
        raise RuntimeError("famext: set TANITEVAL_ROOT (the repo's taniteval/ folder, holding taniteval/lead_metrics.py and adapters/navsim_ci.py)")
    root = str(Path(root))
    if root not in sys.path:
        sys.path.insert(0, root)
    for m in [m for m in sys.modules if m == "taniteval" or m.startswith("taniteval.")]:
        if force:
            del sys.modules[m]
    import taniteval.lead_metrics as lm                                      # noqa: E402
    spec = importlib.util.spec_from_file_location("navsim_ci_famext", str(Path(root) / "adapters" / "navsim_ci.py"))
    nc = importlib.util.module_from_spec(spec)
    sys.modules["navsim_ci_famext"] = nc
    spec.loader.exec_module(nc)
    _LM, _NC = lm, nc
    return lm, nc


# ---------------------------------------------------------------------------------------------------------------- metric-cache decoding
class _Bag:
    """attribute bag: every nuplan / navsim / shapely class in the pickle becomes one, so no devkit is needed to read a cache."""
    def __init__(self, *a, **k):
        self._args, self._kw = a, k

    def __setstate__(self, st):
        if isinstance(st, dict):
            self.__dict__.update(st)
        else:
            self._state = st


_CLS: dict = {}


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("nuplan", "navsim", "shapely"):
            k = (module, name)
            if k not in _CLS:
                _CLS[k] = type(name, (_Bag,), {"_cls": f"{module}.{name}"})
            return _CLS[k]
        return super().find_class(module, name)


def _sv(o) -> dict:
    """the field dict of a state-like Bag (StateSE2 pickles as (None, {...}))"""
    st = getattr(o, "_state", None)
    if isinstance(st, tuple) and len(st) == 2 and isinstance(st[1], dict):
        return st[1]
    return dict(o.__dict__)


def wkb_polygon_xy(wkb: bytes) -> np.ndarray:
    """little-endian WKB Polygon, one ring -> [n,2] float64 (shapely.io.from_wkb's own bytes; no shapely needed)"""
    if wkb[0] != 1:
        raise ValueError("big-endian WKB not expected")
    typ, nrings = struct.unpack_from("<II", wkb, 1)
    if typ != 3 or nrings < 1:
        raise ValueError(f"WKB type {typ} / rings {nrings}: expected a Polygon")
    n = struct.unpack_from("<I", wkb, 9)[0]
    return np.frombuffer(wkb, dtype="<f8", count=2 * n, offset=13).reshape(n, 2).astype(np.float64)


def load_scene(path) -> dict:
    """NAVSIM metric_cache.pkl (lzma-compressed pickle) -> {ego: (x, y, yaw) rear axle global, ids, types, lens, widths, centers [A,T,2] global (NaN where absent)}"""
    raw = open(path, "rb").read()
    try:
        raw = lzma.decompress(raw)
    except lzma.LZMAError:
        pass
    mc = _U(io.BytesIO(raw)).load()
    c = _sv(mc.ego_state._car_footprint._center)
    r = float(mc.ego_state._dynamic_car_state._rear_axle_to_center_dist)
    h = float(c["heading"])
    ego = (float(c["x"]) - r * np.cos(h), float(c["y"]) - r * np.sin(h), h)     # rear axle = centre - r * (cos h, sin h)
    obs = mc.observation
    maps = obs._occupancy_maps
    uo = obs._unique_objects
    ids = [t for t, a in uo.items() if int(a._tracked_object_type._args[0]) in LEAD_TYPES]
    pos = {t: i for i, t in enumerate(ids)}
    T = len(maps)
    cen = np.full((len(ids), T, 2), np.nan)
    for ti, om in enumerate(maps):
        toks, geoms = om._args[0], om._args[1]
        for tok, g in zip(toks, geoms):
            if tok in pos:
                cen[pos[tok], ti] = wkb_polygon_xy(g._args[0])[:4].mean(0)
    return {"ego": ego, "ids": ids, "types": np.array([int(uo[t]._tracked_object_type._args[0]) for t in ids]),
            "lens": np.array([float(uo[t]._box._length) for t in ids]), "widths": np.array([float(uo[t]._box._width) for t in ids]),
            "centers_global": cen, "n_samples": T, "obs_dt_s": float(obs._sample_interval)}


def scene_tracks_ego(scene: dict) -> dict:
    """global -> the ego rear-axle frame at t0.  -> {ids, lens, centers [A,T,2]}"""
    x0, y0, h = scene["ego"]
    d = scene["centers_global"] - np.array([x0, y0])
    c, s = np.cos(h), np.sin(h)
    out = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)
    return {"ids": list(scene["ids"]), "lens": np.asarray(scene["lens"], float), "centers": out}


# ---------------------------------------------------------------------------------------------------------------- lead selection and situation
def _grid(tracks: dict):
    """centres at t0 and at the 8 plan times, [A,9,2]"""
    cen = np.asarray(tracks["centers"], float)
    if cen.shape[0] == 0:
        return np.zeros((0, K + 1, 2))
    return np.concatenate([cen[:, :1], cen[:, list(STEP_IDX)]], axis=1)


def corridor_table(path_xy: np.ndarray, tracks: dict):
    """for a path [8,2]: gap, lat, ok each [A,9] over t = 0, 0.5 .. 4.0 (index 0 = t0 with the path point at the origin)."""
    lm, _ = load_taniteval()
    p9 = np.vstack([np.zeros((1, 2)), np.asarray(path_xy, float)])
    g9 = _grid(tracks)
    A = g9.shape[0]
    gap, lat, ok = np.full((A, K + 1), np.nan), np.full((A, K + 1), np.nan), np.zeros((A, K + 1), bool)
    for a in range(A):
        gap[a], lat[a], ok[a] = lm.per_step_gap(p9, g9[a], float(tracks["lens"][a]), lat_m=lm.LEAD_LAT_M)
    return gap, lat, ok


def select_lead(path_xy: np.ndarray, tracks: dict) -> dict:
    """the lead of a path (see the module docstring).  -> {idx, mode in {None, 't0', 'entry'}, entry_step, gap_t0, cut_in_idx, cut_in_step}"""
    gap, lat, ok = corridor_table(path_xy, tracks)
    A = gap.shape[0]
    res = {"idx": None, "mode": None, "entry_step": None, "cut_in_idx": None, "cut_in_step": None, "gap": gap, "lat": lat, "ok": ok}
    if A == 0:
        return res
    inr = ok & (gap <= LEAD_RANGE_M)                                           # in the corridor AND within range, per step
    t0 = np.flatnonzero(inr[:, 0])
    if t0.size:
        res["idx"], res["mode"] = int(t0[np.argmin(gap[t0, 0])]), "t0"
    # cut-in: ahead within range at t0 but NOT in the corridor, in it at a later step (earliest first, nearest on a tie)
    best = None
    lm, _ = load_taniteval()
    hd = lm.path_headings(np.vstack([np.zeros((1, 2)), np.asarray(path_xy, float)]))
    g9 = _grid(tracks)
    for a in range(A):
        if inr[a, 0] or not (np.isfinite(gap[a, 0]) and 0.0 <= gap[a, 0] <= LEAD_RANGE_M):
            continue
        later = np.flatnonzero(inr[a, 1:])
        if later.size:
            j = int(later[0]) + 1
            mv = g9[a, j] - g9[a, 0]                                                       # an ONCOMING agent crossing the corridor is not a cut-in:
            if mv[0] * np.cos(hd[j]) + mv[1] * np.sin(hd[j]) < 0.0:                       # it must move WITH the path direction between t0 and its entry
                continue
            key = (j, float(gap[a, j]))
            if best is None or key < best[0]:
                best = (key, a, j)
    if best is not None:
        res["cut_in_idx"], res["cut_in_step"] = best[1], best[2]
        if res["idx"] is None:
            res["idx"], res["mode"], res["entry_step"] = best[1], "entry", best[2]
    return res


def lead_kinematics(centers9: np.ndarray) -> dict:
    """one agent's centres [9,2] at t = 0 .. 4 s (0.5 s) -> speeds v[0..7] (m/s, mean over [t_k, t_k+0.5]) and accels a[0..6] (m/s^2).  NaN propagates."""
    d = np.diff(np.asarray(centers9, float), axis=0)
    v = np.hypot(d[:, 0], d[:, 1]) / DT_S                                       # EMIT v
    a = np.diff(v) / DT_S                                                       # EMIT a
    return {"v": v, "a": a}


def situation(sel: dict, tracks: dict) -> dict:
    """CAP-5 attributes of a token from the selection made on the LOGGED HUMAN path.  Every key is always present (NaN / False / '' when no lead)."""
    row = {"cap5_lead_present": False, "cap5_lead_speed_t0": np.nan, "cap5_lead_min_accel": np.nan, "cap5_lead_max_accel": np.nan,
           "cap5_cut_in": False, "cap5_leaving": False, "cap5_situation": "", "cap5_lead_gap_t0_m": np.nan, "cap5_cut_in_step": 0}
    if sel["idx"] is None:
        return row
    a = sel["idx"]
    g9 = _grid(tracks)[a]
    kin = lead_kinematics(g9)
    v, ac = kin["v"], kin["a"]
    ok_a = sel["ok"][a]
    finite = np.isfinite(g9).all(axis=1)
    row["cap5_lead_present"] = True                                                                                    # EMIT cap5_lead_present
    row["cap5_lead_speed_t0"] = float(v[0])                                                                            # EMIT cap5_lead_speed_t0
    row["cap5_lead_min_accel"] = float(np.nanmin(ac)) if np.isfinite(ac).any() else np.nan                              # EMIT cap5_lead_min_accel
    row["cap5_lead_max_accel"] = float(np.nanmax(ac)) if np.isfinite(ac).any() else np.nan
    row["cap5_lead_gap_t0_m"] = float(sel["gap"][a, 0]) if sel["mode"] == "t0" else float("nan")
    row["cap5_cut_in"] = bool(sel["cut_in_idx"] is not None)                                                           # EMIT cap5_cut_in
    row["cap5_cut_in_step"] = int(sel["cut_in_step"] or 0)
    # leaving: a lead that WAS in the corridor at t0 is, at a later step with a valid centre, outside it; or it accelerates away
    left = bool(sel["mode"] == "t0" and (finite[1:] & ~ok_a[1:]).any())
    fast = bool(np.isfinite(row["cap5_lead_max_accel"]) and row["cap5_lead_max_accel"] >= LEAVE_ACC)
    row["cap5_leaving"] = bool(left or fast)                                                                           # EMIT cap5_leaving
    v0, vend, amin, amax = row["cap5_lead_speed_t0"], float(v[-1]), row["cap5_lead_min_accel"], row["cap5_lead_max_accel"]
    if row["cap5_cut_in"]:
        lab = "d_cut_in"
    elif np.isfinite(v0) and v0 < STOPPED_V:
        lab = "c_stopped_queue"
    elif (np.isfinite(amin) and amin <= -BRAKE_DECEL) or (np.isfinite(vend) and vend < STOPPED_V):
        lab = "b_braking"
    elif row["cap5_leaving"]:
        lab = "e_leaving"
    elif np.isfinite(amin) and np.isfinite(amax) and max(abs(amin), abs(amax)) < STEADY_ACC:
        lab = "a_steady"
    else:
        lab = "f_unlabelled"
    row["cap5_situation"] = lab                                                                                        # EMIT cap5_situation
    return row


# ---------------------------------------------------------------------------------------------------------------- distance keeping of one path
def path_speed(path_xy: np.ndarray, k: int) -> float:
    """the path's own speed over [t_{k-1}, t_k] (k = 3 -> the interval ending at 2.0 s)"""
    p = np.vstack([np.zeros((1, 2)), np.asarray(path_xy, float)])
    return float(np.hypot(*(p[k + 1] - p[k]))) / DT_S


def dk_token(path_xy: np.ndarray, tracks: dict, v_ego0: float) -> dict:
    """distance keeping of ONE path against the agent tracks of its token.  NaN where the path has no lead (reported with lead_found False)."""
    lm, _ = load_taniteval()
    row = {"lead_found": False, "headway_min_m": np.nan, "time_gap_min_s": np.nan, "min_ttc_s": np.nan, "tg2_s": np.nan, "n_steps_in_corridor": 0, "closing": False}
    sel = select_lead(path_xy, tracks)
    if sel["idx"] is None:
        return row
    a = sel["idx"]
    lead8 = _grid(tracks)[a][1:]
    out = lm.distance_keeping(np.asarray(path_xy, float)[None], lead8[None], [float(tracks["lens"][a])], [float(v_ego0)], DT_S)
    row["lead_found"] = bool(out["n"] > 0)
    if out["n"] == 0:
        return row
    row["headway_min_m"] = float(out["headway_min_m"][0])                                                               # EMIT headway_min_m
    row["time_gap_min_s"] = float(out["time_gap_min_s"][0])                                                            # EMIT time_gap_min_s
    row["min_ttc_s"] = float(out["min_ttc_s"][0])                                                                      # EMIT min_ttc_s
    row["n_steps_in_corridor"] = int(out["n_steps_in_corridor"][0])
    row["closing"] = bool(out["n_closing"] > 0)
    gap, _lat, ok = sel["gap"], sel["lat"], sel["ok"]
    vp = path_speed(path_xy, 3)
    if ok[a, 4] and vp >= lm.MIN_SPEED_MPS:
        row["tg2_s"] = float(gap[a, 4] / vp)                                                                           # EMIT tg2_s
    return row


def scene_rows(plan_xy, human_xy, tracks, v_ego0) -> dict:
    """one token: CAP-5 attributes (from the human path) + dk for the plan and for the human"""
    sel_h = select_lead(human_xy, tracks)
    sit = situation(sel_h, tracks)
    return {"situation": sit, "plan": dk_token(plan_xy, tracks, v_ego0), "human": dk_token(human_xy, tracks, v_ego0)}


def table_from_rows(rows: list) -> dict:
    """list of scene_rows -> columns {name: ndarray}"""
    cols: dict = {}
    for part in ("situation", "plan", "human"):
        keys = rows[0][part].keys()
        for k in keys:
            name = k if part == "situation" else f"{part}_{k}"
            vals = [r[part][k] for r in rows]
            cols[name] = np.array(vals, dtype=object if isinstance(vals[0], str) else None)
    return cols


# ---------------------------------------------------------------------------------------------------------------- estimator (the bridge's own)
def _vec_ci(vals, logs, nc):
    """single-arm mean + interval, navsim_ci's single-stage log-cluster bootstrap (B 2000, seed 0)"""
    iv = nc.log_cluster_bootstrap(vals, logs, aggregation=nc.AGG_SINGLE_STAGE, n_boot=nc.N_BOOT, seed=0)
    return iv


def paired_delta(a, b, logs, nc, min_clusters: int = None) -> dict:
    """arm - base on IDENTICAL tokens (both finite), the SAME resampled logs: navsim_ci.paired_log_cluster_bootstrap.  Refuses below 8 clusters (reports the point)."""
    a, b, logs = np.asarray(a, float), np.asarray(b, float), np.asarray(logs)
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    out = {"n": n, "n_logs": int(len(set(logs[m].tolist()))) if n else 0}
    if n == 0:
        return {**out, "status": "UNAVAILABLE", "reason": "no token has the metric defined on BOTH sides"}
    out["point_delta"] = float((a[m] - b[m]).mean())
    kw = {} if min_clusters is None else {"min_clusters": min_clusters}
    iv = nc.paired_log_cluster_bootstrap(a[m], b[m], logs[m], aggregation=nc.AGG_SINGLE_STAGE, n_boot=nc.N_BOOT, seed=0, **kw)
    if iv.get("status") != "OK":
        return {**out, "status": "CANNOT-RULE", "reason": iv.get("reason"), "interval": None}
    return {**out, "status": "OK", "lo": float(iv["lo"]), "hi": float(iv["hi"]), "separated": bool(iv["separated"]),
            "separated_scope": iv["separated_scope"], "estimator": iv["estimator"], "n_clusters": iv["n_clusters"]}


def mean_ci(vals, logs, nc) -> dict:
    v, logs = np.asarray(vals, float), np.asarray(logs)
    m = np.isfinite(v)
    out = {"n": int(m.sum()), "n_logs": int(len(set(logs[m].tolist()))) if m.any() else 0}
    if not m.any():
        return {**out, "status": "UNAVAILABLE", "reason": "no token with the metric defined"}
    out["mean"] = float(v[m].mean())
    if out["n_logs"] < nc.MIN_CLUSTERS:
        return {**out, "status": "CANNOT-RULE", "reason": f"{out['n_logs']} logs < {nc.MIN_CLUSTERS}"}
    iv = _vec_ci(v[m], logs[m], nc)
    if iv.get("status") != "OK":
        return {**out, "status": "CANNOT-RULE", "reason": iv.get("reason")}
    return {**out, "status": "OK", "lo": float(iv["lo"]), "hi": float(iv["hi"])}


def dk_family(cols_arm: dict, logs, cols_base: dict = None, tokens_n: int = None) -> dict:
    """the DISTANCE-KEEPING table: per slice (all lead tokens + each CAP-5 situation), per metric: the arm, the HUMAN on the same tokens, arm - human,
    and (if a base arm is given) arm - base.  Every cell carries its n and, if it cannot be ruled, its reason.  n_no_lead is reported, never dropped."""
    _, nc = load_taniteval()
    logs = np.asarray(logs)
    N = len(logs)
    pres = np.asarray(cols_arm["cap5_lead_present"], bool)
    sit = np.asarray(cols_arm["cap5_situation"], dtype=object)
    out = {"tier": TIER, "n_tokens": int(N), "n_logs": int(len(set(logs.tolist()))),
           "lead_counts": {"human_path_has_lead": int(np.asarray(cols_arm["human_lead_found"], bool).sum()),
                           "plan_has_lead": int(np.asarray(cols_arm["plan_lead_found"], bool).sum()),
                           "cap5_lead_present": int(pres.sum()), "n_no_lead_on_slice_rule": int((~pres).sum()),
                           "slice_has_lead_but_plan_lost_it": int((pres & ~np.asarray(cols_arm["plan_lead_found"], bool)).sum())},
           "situation_counts": {s: int((sit == s).sum()) for s in SITUATIONS}, "slices": {}}
    slices = {"all_lead_tokens": pres}
    slices.update({s: (sit == s) for s in SITUATIONS})
    for sname, m in slices.items():
        cell = {"n": int(m.sum()), "underpowered": bool(m.sum() < MIN_SLICE_N), "metrics": {}}
        for met in DK_METRICS:
            pa, ph = np.asarray(cols_arm[f"plan_{met}"], float), np.asarray(cols_arm[f"human_{met}"], float)
            blk = {"plan": mean_ci(np.where(m, pa, np.nan), logs, nc), "human": mean_ci(np.where(m, ph, np.nan), logs, nc),
                   "plan_minus_human": paired_delta(np.where(m, pa, np.nan), np.where(m, ph, np.nan), logs, nc)}
            if cols_base is not None:
                pb = np.asarray(cols_base[f"plan_{met}"], float)
                blk["plan_minus_base"] = paired_delta(np.where(m, pa, np.nan), np.where(m, pb, np.nan), logs, nc)
            cell["metrics"][met] = blk
        if sname == "a_steady":                                                # CAP-5 TARGET (a): time gap at 2 s >= 1.0 s on >= 90 % of tokens
            t = np.asarray(cols_arm["plan_tg2_s"], float)[m]
            t = t[np.isfinite(t)]
            cell["cap5_a_tg2_ge_1s_fraction"] = {"n": int(t.size), "fraction": float((t >= 1.0).mean()) if t.size else None,
                                                 "bar": ">= 0.90 (CAPABILITY_CRITERIA CAP-5 (a))", "descriptive": True}
        out["slices"][sname] = cell
    return out


# ---------------------------------------------------------------------------------------------------------------- strategic (REFe's instrument, called, not copied)
def load_strategic(refe_eval_dir: str = "", repo: str = ""):
    """import REFe's strategic_family by path (it imports command_adherence from REFE_EVAL_DIR and the labeller from TANITAD_REPO)"""
    refe_eval_dir = refe_eval_dir or os.environ.get("REFE_EVAL_DIR", "")
    if repo:
        os.environ["TANITAD_REPO"] = repo
    if not refe_eval_dir:
        raise RuntimeError("famext: set REFE_EVAL_DIR (REFe's eval/ folder: command_adherence.py, proxy_eval.py, instruments/strategic_family.py)")
    p = Path(refe_eval_dir) / "instruments" / "strategic_family.py"
    os.environ["REFE_EVAL_DIR"] = str(refe_eval_dir)
    spec = importlib.util.spec_from_file_location("strategic_family_refe", str(p))
    sf = importlib.util.module_from_spec(spec)
    sys.modules["strategic_family_refe"] = sf
    spec.loader.exec_module(sf)
    return sf


def strategic_token_columns(sf, cmd, plan, gt) -> dict:
    """per-token S-DEC / S-GOAL columns for the bridge estimator: adherent (0/1, turn-active tokens, NaN elsewhere), endpoint error, heading error, lateral offset,
    and the per-token route-progress ratio (descriptive: the headline is REFe's ratio of sums)."""
    cls, _ = sf.CA.plan_classes(plan)
    tok = sf.goal_token_metrics(plan, gt, cmd)
    turn = (np.asarray(cmd) == sf.CA.LEFT) | (np.asarray(cmd) == sf.CA.RIGHT)
    adherent = np.where(turn, (cls == np.asarray(cmd)).astype(float), np.nan)                                          # EMIT s_dec_adherent
    ratio = np.where(tok["gt_arc_m"] >= 1.0, tok["plan_arc_m"] / np.maximum(tok["gt_arc_m"], 1e-9), np.nan)
    return {"s_dec_adherent": adherent, "s_goal_endpoint_error_m": tok["endpoint_error_m"],                            # EMIT s_goal_endpoint_error_m
            "s_goal_heading_err_rad": tok["endpoint_heading_err_rad"], "s_goal_lateral_offset_m": tok["lateral_offset_m"],
            "s_goal_route_progress_token_ratio": ratio, "plan_class": cls}


def strategic_family(sf, cmd, logs, plan, gt, plan_base=None, gt_base=None) -> dict:
    """STRATEGIC family for one arm (and arm - base).  The bridge estimator on the per-token columns, beside REFe's native block (its own B 10,000 / seed 20260927)."""
    _, nc = load_taniteval()
    cmd, logs = np.asarray(cmd), np.asarray(logs)
    col = strategic_token_columns(sf, cmd, plan, gt)
    out = {"tier": TIER, "n_tokens": int(len(cmd)), "n_logs": int(len(set(logs.tolist()))), "command_counts": {sf.CA.CMD_NAMES[i]: int((cmd == i).sum()) for i in range(4)},
           "turn_active_n": int(sf.subset_mask(cmd, "TURN_ACTIVE").sum()), "bridge_estimator": {}, "arm": {}}
    for nm in ("s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_heading_err_rad", "s_goal_lateral_offset_m", "s_goal_route_progress_token_ratio"):
        out["arm"][nm] = mean_ci(col[nm], logs, nc)
    if plan_base is not None:
        colb = strategic_token_columns(sf, cmd, plan_base, gt_base if gt_base is not None else gt)
        for nm in out["arm"]:
            out["bridge_estimator"][nm + "_arm_minus_base"] = paired_delta(col[nm], colb[nm], logs, nc)
    fa = sf.family_arm(cmd, logs, np.asarray(plan, float), np.asarray(gt, float), label="arm")
    out["refe_native"] = {"S_DEC": fa["S_DEC"], "S_GOAL": fa["S_GOAL"], "labeller_provenance": fa["labeller_provenance"], "estimator": sf.ESTIMATOR, "authority": sf.AUTHORITY}
    if plan_base is not None:
        fb = sf.family_arm(cmd, logs, np.asarray(plan_base, float), np.asarray(gt_base if gt_base is not None else gt, float), label="base")
        out["refe_native"]["paired_arm_minus_base"] = sf.family_paired(cmd, logs, fa, fb, None, None)
    out["_columns"] = col
    return out


if __name__ == "__main__":
    print(__doc__)
