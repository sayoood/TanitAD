#!/usr/bin/env python3
"""R10-RL stage-2 reader: the two missing metric cells, STRATEGIC and LONGITUDINAL distance keeping, ported from the banked instruments.  CPU only.

CLAUDE.md binds every eval to four families; the reader (`stack/scripts/r10rl_read.py`) used to say UNAVAILABLE for both of these.  Nothing is re-derived:
every threshold, every formula and every line of arithmetic below is the instrument's own, and the source file:line (at repo commit 8e03c0b2) is named at
each function.  Two kits are ported; the code is under `stack/` because the launch tree and the lander's import probe hold only `stack/` + `taniteval/`.

  DISTANCE KEEPING   `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-04-famext/code/famext.py` (famext)
      constants            famext.py:46-58            load_scene (metric-cache decode)   famext.py:116-161     scene_tracks_ego   famext.py:164-171
      _grid                famext.py:174-179          corridor_table                     famext.py:182-191     select_lead        famext.py:194-226
      lead_kinematics      famext.py:229-234          situation (CAP-5 label)            famext.py:237-275     path_speed         famext.py:278-282
      dk_token             famext.py:284-306
      The scoring itself is `taniteval.lead_metrics` (per_step_gap, distance_keeping, path_headings): called, never copied.
  STRATEGIC          `.../2026-12-11-s3fam/code/s3fam.py` (s3fam) over REFe's `Research/2026-09-20-refe-plan/eval/` (S_DEC, S_GOAL)
      plan_classes         eval/command_adherence.py:144-159 (the canonical labeller: `FF.maneuver_kinematics` -> `RT.factor_from_kinematics`, LATERAL factor)
      check_plan_format    eval/command_adherence.py:133-141   arc_length / side_sign   eval/instruments/strategic_family.py:57-68
      goal endpoint columns eval/instruments/strategic_family.py:70-80 ; per-token columns famext.py:419-429 ; the command parse eval/command_adherence.py:166-181
      s3fam.py:134-137 is the same call (`strategic_columns`).

WHAT THIS PORT CHANGES, AND WHY (the only departures; each is a plumbing necessity, not a definition):
  1. `_grid` accepts a track dict that already carries the 9 plan-time centres (`grid9`) as well as the full 51-sample observation: the probe dumps the 9 samples
     the instrument reads (t0 and t = 0.5 .. 4.0 s), not the 51.  `grid9` is exactly what `_grid` would have cut from the 51 (pinned by a test).
  2. `strategic_columns` takes plans of [N, 8, >= 2].  The instrument's S_GOAL heading error needs the PLAN heading (the A7-repaired last heading of the NAVSIM seam);
     the stage-2 dump holds the pick's plan as xy only, so the heading cell is computed only when BOTH plan and logged future carry a heading column and is
     UNAVAILABLE with that reason otherwise.  The other four S_DEC / S_GOAL columns are the instrument's, bit for bit.
  3. The estimator is the READER's (paired log-cluster bootstrap of `navsim_ci`, B 2000, seed 0), passed in as `paired_fn`; s3fam's own estimator
     (`taniteval.ci.paired_episode_cluster_bootstrap`) and REFe's native one (B 10,000) are not used here.  Point estimates do not depend on the estimator.

WHERE THE INPUTS COME FROM (the dump carries them; the reader never needs the NAVSIM metric cache, which exists only where the probe ran):
  driving command     `doc[token]["ego_statuses"][-1]["driving_command"]` one-hot (the navtest inputs the probe already loads: `BridgeSource.doc`)  -> `drive_cmd`
  logged human future `doc[token]["human_future_poses"]` [8, 3]                                                                                  -> `gt_future`
  ego speed at t0     `hypot(doc[token]["ego_statuses"][-1]["ego_velocity"][:2])`                                                              -> `ego_speed0`
  lead-agent tracks   the token's NAVSIM `metric_cache.pkl` (the probe's `--metric-cache` index): VEHICLE / BICYCLE tracks in the ego frame at t0, the 9 samples
                      the instrument reads, up to `A_MAX` agents (nearest first; the count and a truncation flag are dumped)                       -> `lead_grid`, `lead_len`
  The choice "dump the tracks, compute in the reader" (not "dump the finished numbers"): the lead of a path depends on the PATH (the corridor follows the plan), so
  the plan's headway cannot be computed before the plan is known, and the reader scores the pick of EACH arm on one and the same set of tracks.  The dump stays
  small (A_MAX x 9 x 2 float32 = 3.4 KB per token) and the formulas live in ONE place, the one the tests pin to the instrument.

KNOWN GAP (inherited from famext README gap 1, NOT closed here): the exact ego-frame reconstruction of the export's `human_future_poses` from the metric cache could
not be reproduced by famext; the ego-frame agent tracks here are the instrument's own frame.  Do not quote an n from a real read before a pod-side frame check.
Tier: T1-family, NAVSIM v1.1 non-reactive open loop (the plan is the model's own, the agents are the LOGGED tracks and do not react to it).  REPORT-ONLY.
"""
from __future__ import annotations

import io
import lzma
import os
import pickle
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------------------------------------------- constants (famext.py:46-58)
DT_S = 0.5                    # plan / human spacing
K = 8                         # poses per plan
OBS_DT_S = 0.1                # metric-cache observation spacing
STEP_IDX = tuple(5 * (k + 1) for k in range(K))   # observation indices of t = 0.5 .. 4.0 s
LEAD_RANGE_M = 40.0
STEADY_ACC = 1.0
BRAKE_DECEL = 2.0
STOPPED_V = 0.5
LEAVE_ACC = 1.0
LEAD_TYPES = (0, 2)           # nuPlan TrackedObjectType VEHICLE = 0, BICYCLE = 2
SITUATIONS = ("a_steady", "b_braking", "c_stopped_queue", "d_cut_in", "e_leaving", "f_unlabelled")
MIN_SLICE_N = 50              # n < 50 is UNDERPOWERED, decides nothing (CAPABILITY_CRITERIA sec. 0 item 6)
DK_METRICS = ("headway_min_m", "time_gap_min_s", "min_ttc_s", "tg2_s")
TIER = "T1-family, NAVSIM v1.1 non-reactive open loop: the plan is the model's own, the agents are the LOGGED tracks (they do not react to the plan)"
# the S_DEC / S_GOAL constants (command_adherence.py:69-76, strategic_family.py:46)
LEFT, STRAIGHT, RIGHT, UNKNOWN = range(4)
CMD_NAMES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
LAT_TO_CMD = np.array([STRAIGHT, LEFT, RIGHT], dtype=np.int64)     # refc_tactical.LAT_CLASSES = (lane_keep, turn_left, turn_right) -> the command space
N_POSES = 8
END = 7                       # pose index of the 4 s endpoint
MIN_GT_ARC_M = 1.0            # famext.py:426 (per-token route-progress ratio defined from 1 m of logged motion)
STRAT_METRICS = ("s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_heading_err_rad", "s_goal_lateral_offset_m", "s_goal_route_progress_token_ratio")
# the dump layout (this module's own plumbing)
A_MAX = 48                    # lead-track agents kept per token
GRID_T = K + 1                # t0 + the 8 plan times
FAMILY_COLS = ("drive_cmd", "gt_future", "gt_future_present", "ego_speed0", "lead_grid", "lead_len", "lead_n", "lead_truncated")
ESTIMATOR = ("the reader's paired log-cluster bootstrap (`taniteval/adapters/navsim_ci.py`, B 2000, seed 0, alpha 0.05): 'would another draw of LOGS say this?' only; "
             "training variance (RL-s1) and inference variance (the two seeds) are not measured by it; REPORT-ONLY, no clause of the card reads these cells")

# THE PLAN'S TIME GRID (MM 2026-12-23, `D-R10RL-PLANGRID-1`).  The probe writes `feat_plan` (and `gt_plan`) as the model emits it: 8 knots at KNOT_T, the last one at 6 s.  Every
# instrument below, and `r10rl_read.families`, is defined on 8 poses at 0.5 .. 4.0 s.  The two stage-2 reads of 2026-12-21 and 2026-12-23 fed the knots straight in, so the plan's
# 6 s point was compared with the human's 4 s point.  `half_second_plans` is the conversion, and `r10rl_read.families` is its caller.
KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)      # = tanitad.rl.ddv2_refcv10.KNOT_T (pinned by a test)
HALF_T = tuple(DT_S * (i + 1) for i in range(K))       # 0.5 .. 4.0 s, the NAVSIM pose times
PLAN_TIMES_COL = "plan_times_s"                        # optional [n, 8] column: the times of the plan columns; ABSENT = KNOT_T, what the probe has always written
PLAN_COLS = ("feat_plan", "gt_plan")

_TE = {"lm": None, "dir": None}


class PlanFormatError(ValueError):
    """the plan is not [N, 8, >= 2] finite (command_adherence.py:PlanFormatError)"""


def spline_operator(knot_t=KNOT_T, out_t=HALF_T) -> np.ndarray:
    """W [len(out_t), len(knot_t)] with poses_xy = W @ knots_xy: the bridge's own knots -> poses conversion (`tanitad_navsim_bridge.knots_to_navsim`: scipy's not-a-knot
    cubic spline in time through the origin and every knot), written as a linear map so that it needs no scipy (Thor's venv has none).  MEASURED 2026-12-23: equal to the
    scorer's poses to 2e-6 m on 2 x 12,146 navtest plans."""
    t = np.concatenate([[0.0], np.asarray(knot_t, float)])
    n = len(t)
    h = np.diff(t)
    A, R = np.zeros((n, n)), np.zeros((n, n))                                   # A m = R y, m = the second derivatives at the knots
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        R[i, i - 1], R[i, i], R[i, i + 1] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    A[0, 0], A[0, 1], A[0, 2] = h[1], -(h[0] + h[1]), h[0]                      # not-a-knot: the third derivative is continuous at the second ...
    A[-1, -3], A[-1, -2], A[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]            # ... and at the last but one knot
    M = np.linalg.solve(A, R)
    W = np.zeros((len(out_t), n))
    for k, x in enumerate(out_t):
        i = min(max(int(np.searchsorted(t, x, side="right")) - 1, 0), n - 2)
        u, v = t[i + 1] - x, x - t[i]
        W[k] += M[i] * (u ** 3 / (6 * h[i]) - u * h[i] / 6) + M[i + 1] * (v ** 3 / (6 * h[i]) - v * h[i] / 6)
        W[k, i] += u / h[i]
        W[k, i + 1] += v / h[i]
    return W[:, 1:]                                                             # the origin is (0, 0): its column contributes nothing


def half_second_plans(rows: dict) -> dict:
    """rows with every plan column on the 0.5 .. 4.0 s grid (a new dict; the input is not touched).  The grid is `plan_times_s` where the rows carry it, else KNOT_T.
    Idempotent: the result carries `plan_times_s` = HALF_T.  A grid that is neither is refused, never guessed.  A plan without 8 points is left for the cells to refuse."""
    cols = [c for c in PLAN_COLS if rows.get(c) is not None and np.asarray(rows[c]).size == len(rows[c]) * 2 * K and len(rows[c])]
    if not cols:
        return rows
    n = len(rows[cols[0]])
    t = rows.get(PLAN_TIMES_COL)
    t = np.tile(KNOT_T, (n, 1)) if t is None else np.asarray(t, float).reshape(n, -1)
    if t.shape[1] == K and np.allclose(t, np.asarray(HALF_T)[None], atol=1e-6):
        return rows
    if t.shape[1] != K or not np.allclose(t, np.asarray(KNOT_T)[None], atol=1e-6):
        raise PlanFormatError(f"`{PLAN_TIMES_COL}` is neither the model's knot times {KNOT_T} nor {HALF_T}")
    W = spline_operator()
    out = dict(rows)
    for c in cols:
        p = np.asarray(rows[c], np.float64).reshape(n, K, 2)
        out[c] = np.einsum("kj,njc->nkc", W, p).reshape(np.asarray(rows[c]).shape)
    out[PLAN_TIMES_COL] = np.tile(HALF_T, (n, 1))
    return out


def _taniteval_path(taniteval_dir=None) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (taniteval_dir, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(here))), "taniteval")):
        if d and os.path.isdir(os.path.join(d, "taniteval")) and d not in sys.path:
            sys.path.insert(0, d)


def lead_metrics(taniteval_dir=None):
    """`taniteval.lead_metrics` (numpy only), resolved the way the reader resolves `navsim_ci`."""
    if _TE["lm"] is None or (taniteval_dir and _TE["dir"] != taniteval_dir):
        _taniteval_path(taniteval_dir)
        import taniteval.lead_metrics as lm
        _TE["lm"], _TE["dir"] = lm, taniteval_dir
    return _TE["lm"]


# ---------------------------------------------------------------------------------------------------------------- metric-cache decoding (famext.py:98-171)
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
    """the field dict of a state-like Bag (StateSE2 pickles as (None, {...}))  [famext.py:116]"""
    st = getattr(o, "_state", None)
    if isinstance(st, tuple) and len(st) == 2 and isinstance(st[1], dict):
        return st[1]
    return dict(o.__dict__)


def wkb_polygon_xy(wkb: bytes) -> np.ndarray:
    """little-endian WKB Polygon, one ring -> [n,2] float64  [famext.py:124]"""
    if wkb[0] != 1:
        raise ValueError("big-endian WKB not expected")
    typ, nrings = struct.unpack_from("<II", wkb, 1)
    if typ != 3 or nrings < 1:
        raise ValueError(f"WKB type {typ} / rings {nrings}: expected a Polygon")
    n = struct.unpack_from("<I", wkb, 9)[0]
    return np.frombuffer(wkb, dtype="<f8", count=2 * n, offset=13).reshape(n, 2).astype(np.float64)


def load_scene(path) -> dict:
    """NAVSIM metric_cache.pkl (lzma-compressed pickle) -> {ego: (x, y, yaw) rear axle global, ids, types, lens, widths, centers_global [A,T,2] (NaN where absent)}  [famext.py:135]"""
    with open(path, "rb") as fh:
        raw = fh.read()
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
    """global -> the ego rear-axle frame at t0.  -> {ids, lens, centers [A,T,2]}  [famext.py:164]"""
    x0, y0, h = scene["ego"]
    d = scene["centers_global"] - np.array([x0, y0])
    c, s = np.cos(h), np.sin(h)
    out = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)
    return {"ids": list(scene["ids"]), "lens": np.asarray(scene["lens"], float), "centers": out}


# ---------------------------------------------------------------------------------------------------------------- lead selection and situation (famext.py:174-306)
def _grid(tracks: dict):
    """centres at t0 and at the 8 plan times, [A,9,2]   [famext.py:174; departure 1: a track dict may already carry its `grid9`]"""
    if "grid9" in tracks:
        g = np.asarray(tracks["grid9"], float)
        return g if g.shape[0] else np.zeros((0, K + 1, 2))
    cen = np.asarray(tracks["centers"], float)
    if cen.shape[0] == 0:
        return np.zeros((0, K + 1, 2))
    return np.concatenate([cen[:, :1], cen[:, list(STEP_IDX)]], axis=1)


def corridor_table(path_xy: np.ndarray, tracks: dict, taniteval_dir=None):
    """for a path [8,2]: gap, lat, ok each [A,9] over t = 0, 0.5 .. 4.0 (index 0 = t0 with the path point at the origin).  [famext.py:182]"""
    lm = lead_metrics(taniteval_dir)
    p9 = np.vstack([np.zeros((1, 2)), np.asarray(path_xy, float)])
    g9 = _grid(tracks)
    A = g9.shape[0]
    gap, lat, ok = np.full((A, K + 1), np.nan), np.full((A, K + 1), np.nan), np.zeros((A, K + 1), bool)
    for a in range(A):
        gap[a], lat[a], ok[a] = lm.per_step_gap(p9, g9[a], float(tracks["lens"][a]), lat_m=lm.LEAD_LAT_M)
    return gap, lat, ok


def select_lead(path_xy: np.ndarray, tracks: dict, taniteval_dir=None) -> dict:
    """the lead of a path: nearest agent inside the corridor of THAT path at t0 within LEAD_RANGE_M, else the agent that ENTERS the corridor first within 4 s.  [famext.py:194]"""
    gap, lat, ok = corridor_table(path_xy, tracks, taniteval_dir)
    A = gap.shape[0]
    res = {"idx": None, "mode": None, "entry_step": None, "cut_in_idx": None, "cut_in_step": None, "gap": gap, "lat": lat, "ok": ok}
    if A == 0:
        return res
    inr = ok & (gap <= LEAD_RANGE_M)                                           # in the corridor AND within range, per step
    t0 = np.flatnonzero(inr[:, 0])
    if t0.size:
        res["idx"], res["mode"] = int(t0[np.argmin(gap[t0, 0])]), "t0"
    best = None
    lm = lead_metrics(taniteval_dir)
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
    """one agent's centres [9,2] at t = 0 .. 4 s (0.5 s) -> speeds v[0..7] (m/s) and accels a[0..6] (m/s^2).  NaN propagates.  [famext.py:229]"""
    d = np.diff(np.asarray(centers9, float), axis=0)
    v = np.hypot(d[:, 0], d[:, 1]) / DT_S                                       # EMIT v
    a = np.diff(v) / DT_S                                                       # EMIT a
    return {"v": v, "a": a}


def situation(sel: dict, tracks: dict) -> dict:
    """CAP-5 attributes of a token from the selection made on the LOGGED HUMAN path.  Every key is always present.  [famext.py:237]"""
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


def path_speed(path_xy: np.ndarray, k: int) -> float:
    """the path's own speed over [t_{k-1}, t_k] (k = 3 -> the interval ending at 2.0 s)  [famext.py:278]"""
    p = np.vstack([np.zeros((1, 2)), np.asarray(path_xy, float)])
    return float(np.hypot(*(p[k + 1] - p[k]))) / DT_S


def dk_token(path_xy: np.ndarray, tracks: dict, v_ego0: float, taniteval_dir=None) -> dict:
    """distance keeping of ONE path against the agent tracks of its token.  NaN where the path has no lead (reported with lead_found False).  [famext.py:284]"""
    lm = lead_metrics(taniteval_dir)
    row = {"lead_found": False, "headway_min_m": np.nan, "time_gap_min_s": np.nan, "min_ttc_s": np.nan, "tg2_s": np.nan, "n_steps_in_corridor": 0, "closing": False}
    sel = select_lead(path_xy, tracks, taniteval_dir)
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


# ---------------------------------------------------------------------------------------------------------------- STRATEGIC (REFe S_DEC / S_GOAL)
def check_plan_format(poses, what: str = "plan") -> np.ndarray:
    """[N, 8, >=2] finite.  [command_adherence.py:133]"""
    a = np.asarray(poses)
    if a.ndim != 3 or a.shape[1] != N_POSES or a.shape[2] < 2:
        raise PlanFormatError(f"{what}: shape {a.shape}, expected [N, {N_POSES}, >=2] (NAVSIM v1: 8 poses at {DT_S} s, ego frame x forward / y left)")
    if not np.isfinite(a[..., :2]).all():
        raise PlanFormatError(f"{what}: non-finite xy")
    return a


def plan_classes(poses, taniteval_dir=None, chunk: int = 200_000) -> np.ndarray:
    """executed plans [N,8,>=2] -> class in COMMAND space {LEFT, STRAIGHT, RIGHT} [N] int64, by the canonical labeller, float32 exactly as the families path feeds it.
    [command_adherence.py:144-159]"""
    import torch
    _taniteval_path(taniteval_dir)
    from tanitad.refs import refc_tactical as RT
    from taniteval import four_families as FF
    a = check_plan_format(poses)
    out = np.empty(a.shape[0], dtype=np.int64)
    for s in range(0, a.shape[0], chunk):
        w = torch.as_tensor(np.ascontiguousarray(a[s:s + chunk, :, :2])).float()
        dyaw, dv, v0, v1, _prov = FF.maneuver_kinematics(w, DT_S)
        lat, _lon = RT.factor_from_kinematics(dyaw, dv, v0, v1)
        out[s:s + chunk] = LAT_TO_CMD[lat.numpy()]
    return out


def arc_length(poses) -> np.ndarray:
    """[N,8,>=2] -> [N] polyline length origin -> pose0 -> ... -> pose7  [strategic_family.py:57]"""
    xy = np.asarray(poses, dtype=np.float64)[..., :2]
    z = np.zeros_like(xy[:, :1])
    pts = np.concatenate([z, xy], axis=1)
    return np.linalg.norm(np.diff(pts, axis=1), axis=-1).sum(-1)


def side_sign(cmd) -> np.ndarray:
    """+1 for LEFT and STRAIGHT/UNKNOWN, -1 for RIGHT: multiplies (plan y - gt y) so + = toward the commanded side  [strategic_family.py:65]"""
    return np.where(np.asarray(cmd) == RIGHT, -1.0, 1.0)


def strategic_columns(cmd, plan, gt, taniteval_dir=None) -> dict:
    """per-token S_DEC / S_GOAL columns (famext.strategic_token_columns, famext.py:419, on strategic_family.goal_token_metrics, :70): adherent (0/1 on turn-active
    tokens, NaN elsewhere), endpoint error at pose 7, heading error (NaN column when either side lacks a heading), side-signed lateral offset, per-token route-progress
    ratio.  cmd [N] in {0..3}; plan, gt [N,8,>=2] ego frame."""
    p, g = check_plan_format(plan, "plan").astype(np.float64), check_plan_format(gt, "logged future").astype(np.float64)
    cmd = np.asarray(cmd)
    if p.shape[:2] != g.shape[:2] or cmd.shape != (p.shape[0],):
        raise ValueError(f"plan {p.shape} vs logged future {g.shape} vs cmd {cmd.shape}")
    cls = plan_classes(p, taniteval_dir)
    d = p[:, END, :2] - g[:, END, :2]
    if p.shape[2] >= 3 and g.shape[2] >= 3:
        dh = p[:, END, 2] - g[:, END, 2]
        heading = np.abs(np.arctan2(np.sin(dh), np.cos(dh)))
    else:
        heading = np.full(len(cmd), np.nan)
    dy = d[:, 1] * side_sign(cmd)
    plan_arc, gt_arc = arc_length(p), arc_length(g)
    turn = (cmd == LEFT) | (cmd == RIGHT)
    adherent = np.where(turn, (cls == cmd).astype(float), np.nan)                                                      # EMIT s_dec_adherent
    ratio = np.where(gt_arc >= MIN_GT_ARC_M, plan_arc / np.maximum(gt_arc, 1e-9), np.nan)
    return {"s_dec_adherent": adherent, "s_goal_endpoint_error_m": np.linalg.norm(d, axis=-1),                         # EMIT s_goal_endpoint_error_m
            "s_goal_heading_err_rad": heading, "s_goal_lateral_offset_m": dy, "s_goal_route_progress_token_ratio": ratio,
            "plan_class": cls, "plan_arc_m": plan_arc, "gt_arc_m": gt_arc}


def parse_command(one_hot):
    """strict one-hot -> index in 0..3, or -1 (absent / not a one-hot: refused, never defaulted)  [command_adherence.py:166]"""
    if one_hot is None:
        return -1
    v = np.asarray(one_hot, dtype=np.float64).reshape(-1)
    if v.size != 4 or not np.isfinite(v).all() or not set(np.unique(v).tolist()) <= {0.0, 1.0} or v.sum() != 1.0:
        return -1
    return int(np.argmax(v))


# ---------------------------------------------------------------------------------------------------------------- the probe side: what the dump carries
def compact_tracks(tracks: dict, a_max: int = A_MAX) -> dict:
    """tracks (full 51-sample or grid9) -> grid9 [a_max,9,2] float32 (NaN pad), lens [a_max], n_total, truncated.  Agents with no finite sample are dropped; beyond
    `a_max` the nearest (smallest distance to the ego origin over the finite samples) are kept, in their original order."""
    g9 = _grid(tracks)
    lens = np.asarray(tracks["lens"], float)
    keep = [a for a in range(g9.shape[0]) if np.isfinite(g9[a]).all(axis=1).any()]
    trunc = len(keep) > a_max
    if trunc:
        dmin = [np.nanmin(np.where(np.isfinite(g9[a]).all(axis=1), np.hypot(g9[a, :, 0], g9[a, :, 1]), np.nan)) for a in keep]
        keep = sorted(np.array(keep)[np.argsort(dmin, kind="stable")[:a_max]].tolist())
    grid = np.full((a_max, GRID_T, 2), np.nan, np.float32)
    ln = np.full(a_max, np.nan, np.float32)
    for j, a in enumerate(keep):
        grid[j], ln[j] = g9[a], lens[a]
    return {"lead_grid": grid, "lead_len": ln, "lead_n": np.int16(len(keep)), "lead_truncated": np.bool_(trunc)}


def dump_inputs(token: str, doc, cache_path, a_max: int = A_MAX) -> dict:
    """the extra columns of ONE token's dump row (always the same keys and shapes).  doc = navtest_inputs tokens dict or None; cache_path = metric_cache.pkl or None.
    An input that is absent is NaN / -1, never a default: `lead_n` = -1 means the cache was not read for this token."""
    rec = (doc or {}).get(token) if doc else None
    st = (rec.get("ego_statuses") or []) if rec else []
    last = st[-1] if st else {}
    hf = rec.get("human_future_poses") if rec else None
    gt = np.full((N_POSES, 3), np.nan, np.float32)
    present = False
    if hf is not None:
        a = np.asarray(hf, np.float64)
        if a.shape == (N_POSES, 3) and np.isfinite(a).all():
            gt, present = a.astype(np.float32), True
    ev = last.get("ego_velocity") if last else None
    speed = float(np.hypot(float(ev[0]), float(ev[1]))) if ev is not None and len(ev) >= 2 else float("nan")
    out = {"drive_cmd": np.int8(parse_command(last.get("driving_command") if last else None)), "gt_future": gt, "gt_future_present": np.bool_(present),
           "ego_speed0": np.float32(speed)}
    if cache_path:
        out.update(compact_tracks(scene_tracks_ego(load_scene(cache_path)), a_max))
    else:
        out.update({"lead_grid": np.full((a_max, GRID_T, 2), np.nan, np.float32), "lead_len": np.full(a_max, np.nan, np.float32),
                    "lead_n": np.int16(-1), "lead_truncated": np.bool_(False)})
    return out


# ---------------------------------------------------------------------------------------------------------------- the reader side
def _unavail(reason: str, n: int, **kw) -> dict:
    return {"status": "UNAVAILABLE", "n": int(n), "reason": reason, **kw}


WHAT = {"drive_cmd": "the driving command", "gt_future": "the logged human future", "gt_future_present": "the logged-future flag", "ego_speed0": "the ego speed at t0",
        "lead_grid": "the lead-agent tracks", "lead_len": "the lead-agent lengths", "lead_n": "the lead-agent count", "feat_plan": "the pick's plan (feat_plan)"}


def _missing(base: dict, rl: dict, cols):
    """the names (column, in words) of the inputs that NEITHER dump carries"""
    return [f"{WHAT.get(c, c)} (`{c}`)" for c in cols if base.get(c) is None and rl.get(c) is None]


def _shared(base: dict, rl: dict, cols, n: int):
    """token-intrinsic inputs: from the base dump, checked equal to the RL dump's when both carry them.  -> (dict, None) or (None, reason)"""
    lack = [c for c in cols if base.get(c) is None and rl.get(c) is None]
    if lack:
        return None, (f"the dump lacks the inputs {_missing(base, rl, lack)}: the probe writes them with `--full-fan --family-inputs` (the navtest inputs and the NAVSIM "
                      f"metric cache are read where the probe runs, not by the reader)")
    out = {}
    for c in cols:
        a, b = base.get(c), rl.get(c)
        if a is not None and b is not None:
            a, b = np.asarray(a), np.asarray(b)
            same = a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b))
            if not same:
                return None, f"column {c} differs between the base and the RL dump: it is a property of the TOKEN and must be identical"
        out[c] = np.asarray(a if a is not None else b)
        if len(out[c]) != n:
            return None, f"column {c} has {len(out[c])} rows, the cell has {n}"
    return out, None


def _finite_pair(a, b, cl):
    a, b, cl = np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(cl)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m], cl[m], int(m.sum())


def _row(better, worse, cl, paired_fn, unit: str, scored: bool, hi_better: bool) -> dict:
    """one paired row on the tokens finite in BOTH arms.  `better`/`worse` are given so that delta > 0 means the RL arm is better (scored rows) or simply rl - base."""
    a, b, c, n = _finite_pair(better, worse, cl)
    if n == 0:
        return _unavail("no token has the metric defined on both arms", 0, unit=unit)
    r = dict(paired_fn(a, b, c))
    r.update({"unit": unit, "n": n})
    if not scored:
        r.pop("separated_better", None)
        r.pop("separated_worse", None)
        if r.get("status") == "OK":
            r["separated"] = bool(r["lo"] > 0.0 or r["hi"] < 0.0)
        r["direction"] = "rl - base; descriptive, no better / worse reading"
    else:
        r["direction"] = "delta > 0: the RL arm is " + ("higher (better)" if hi_better else "closer to the logged future (smaller error)")
    return r


def strategic_cell(base: dict, rl: dict, clusters, paired_fn, taniteval_dir=None) -> dict:
    """STRATEGIC for one (set, seed) cell: S_DEC turn-active command adherence (scored) and S_GOAL endpoint error (scored), lateral offset and route progress
    (descriptive), against the logged human future, both arms on the same tokens.  REPORT-ONLY.  UNAVAILABLE with reason and n when an input is absent."""
    n = int(len(clusters))
    need = ("drive_cmd", "gt_future", "gt_future_present")
    why = None
    if base.get("feat_plan") is None or rl.get("feat_plan") is None:
        why = ("the dump has no feat_plan (the pick's plan) in both arms; also absent: " + ", ".join(_missing(base, rl, need)) if _missing(base, rl, need)
               else "the dump has no feat_plan (the pick's plan) in both arms")
    shared, w2 = _shared(base, rl, need, n) if why is None else (None, None)
    why = why or w2
    if why:
        return _unavail(why, n, paused=False, instrument="s3fam (S_DEC command adherence, S_GOAL endpoint / route progress)")
    cmd = shared["drive_cmd"].astype(np.int64)
    gt = shared["gt_future"].astype(np.float64)
    pres = shared["gt_future_present"].astype(bool)
    ok_cmd = (cmd >= 0) & (cmd <= 2)                                          # LEFT / STRAIGHT / RIGHT; UNKNOWN and absent are not scored
    plan_b = np.asarray(base["feat_plan"], np.float64).reshape(n, -1, 2)
    plan_r = np.asarray(rl["feat_plan"], np.float64).reshape(n, -1, 2)
    m = pres & ok_cmd & np.isfinite(plan_b).all((1, 2)) & np.isfinite(plan_r).all((1, 2))
    info = {"n": n, "n_scored": int(m.sum()), "n_no_logged_future": int((~pres).sum()), "n_no_command": int((~ok_cmd).sum()),
            "n_logs": len(set(np.asarray(clusters)[m].tolist())), "n_turn_active": int(((cmd == LEFT) | (cmd == RIGHT))[m].sum()),
            "command_counts": {CMD_NAMES[i]: int((cmd[m] == i).sum()) for i in range(3)}, "tier": TIER, "estimator": ESTIMATOR, "paused": False}
    if plan_b.shape[1] != N_POSES:
        return _unavail(f"feat_plan holds {plan_b.shape[1]} knots, the instrument is defined on {N_POSES} (NAVSIM v1: 8 poses at 0.5 s)", n, **{k: v for k, v in info.items() if k != "n"})
    if not m.any():
        return _unavail("no token has a logged future, a LEFT / STRAIGHT / RIGHT command and a finite plan in both arms", n, **{k: v for k, v in info.items() if k != "n"})
    cl = np.asarray(clusters)[m]
    cb = strategic_columns(cmd[m], plan_b[m], gt[m], taniteval_dir)
    cr = strategic_columns(cmd[m], plan_r[m], gt[m], taniteval_dir)

    def mean(v):
        v = np.asarray(v, np.float64)
        return float(np.nanmean(v)) if np.isfinite(v).any() else None

    metrics = {"s_dec_adherent_turn_active": _row(cr["s_dec_adherent"], cb["s_dec_adherent"], cl, paired_fn, "fraction of turn-active tokens", True, True),
               "s_goal_endpoint_error_m": _row(cb["s_goal_endpoint_error_m"], cr["s_goal_endpoint_error_m"], cl, paired_fn, "m", True, False)}
    metrics["s_dec_adherent_turn_active"].update({"base_mean": mean(cb["s_dec_adherent"]), "rl_mean": mean(cr["s_dec_adherent"])})
    metrics["s_goal_endpoint_error_m"].update({"base_mean_error": mean(cb["s_goal_endpoint_error_m"]), "rl_mean_error": mean(cr["s_goal_endpoint_error_m"])})
    desc = {"s_goal_lateral_offset_m": _row(cr["s_goal_lateral_offset_m"], cb["s_goal_lateral_offset_m"], cl, paired_fn, "m (+ = toward the commanded side)", False, True),
            "s_goal_route_progress_token_ratio": _row(cr["s_goal_route_progress_token_ratio"], cb["s_goal_route_progress_token_ratio"], cl, paired_fn, "plan arc / logged arc", False, True)}
    for nm, k in (("s_goal_lateral_offset_m", "s_goal_lateral_offset_m"), ("s_goal_route_progress_token_ratio", "s_goal_route_progress_token_ratio")):
        desc[nm].update({"base_mean": mean(cb[k]), "rl_mean": mean(cr[k])})
    gsum = float(cb["gt_arc_m"].sum())
    desc["route_progress_ratio_of_sums"] = {"base": float(cb["plan_arc_m"].sum() / gsum) if gsum > 0 else None, "rl": float(cr["plan_arc_m"].sum() / gsum) if gsum > 0 else None,
                                            "note": "REFe's headline form (ratio of sums over the scored tokens); a point value, no interval"}
    heading = ("UNAVAILABLE: the dump holds the pick's plan as xy only (feat_plan [8,2]); the instrument's S_GOAL heading error needs the plan's own heading "
               "(the A7-repaired last heading of the NAVSIM seam)")
    if np.isfinite(cb["s_goal_heading_err_rad"]).any():
        heading = None
        metrics["s_goal_heading_err_rad"] = _row(cb["s_goal_heading_err_rad"], cr["s_goal_heading_err_rad"], cl, paired_fn, "rad", True, False)
    hc = plan_classes(gt[m], taniteval_dir)                                      # the human log is the ceiling of S_DEC, not an arm
    turn = (cmd[m] == LEFT) | (cmd[m] == RIGHT)
    ceiling = {"s_dec_turn_active_adherence": float((hc[turn] == cmd[m][turn]).mean()) if turn.any() else None, "n": int(turn.sum()),
               "note": "the logged human future labelled by the same labeller; the command is a route intent, so this is not 1.0 in general"}
    out = {"status": "PARTIAL" if heading else "COMPUTED", **info, "metrics": metrics, "descriptive": desc, "human_ceiling": ceiling,
           "note": "delta > 0 means the RL arm's adherence is higher / its error smaller; REPORT-ONLY, no clause of the card reads this family; the signed lateral offset and "
                   "the route-progress ratio have no better / worse direction and are descriptive"}
    if heading:
        out["s_goal_heading_err_rad"] = {"status": "UNAVAILABLE", "reason": heading, "n": info["n_scored"]}
    return out


def distance_keeping_cell(base: dict, rl: dict, clusters, paired_fn, taniteval_dir=None) -> dict:
    """LONGITUDINAL distance keeping for one (set, seed) cell: headway / time gap / TTC / time gap at 2 s of the pick of each arm against the lead agent of THE PICK'S OWN
    corridor, per CAP-5 slice (the slice from the logged human path, so it is the same for both arms), with the human's value on the same tokens.  REPORT-ONLY."""
    n = int(len(clusters))
    need = ("gt_future", "gt_future_present", "ego_speed0", "lead_grid", "lead_len", "lead_n")
    why = None
    if base.get("feat_plan") is None or rl.get("feat_plan") is None:
        why = ("the dump has no feat_plan (the pick's plan) in both arms; also absent: " + ", ".join(_missing(base, rl, need)) if _missing(base, rl, need)
               else "the dump has no feat_plan (the pick's plan) in both arms")
    shared, w2 = _shared(base, rl, need, n) if why is None else (None, None)
    why = why or w2
    if why:
        return _unavail(why, n, instrument="famext (headway / time gap / TTC from the NAVSIM metric cache)")
    lead_n = shared["lead_n"].astype(np.int64)
    got = lead_n >= 0
    if not got.any():
        return _unavail("the metric cache was not read for any token (the probe ran without --metric-cache, or with the synthetic labeller): no lead-agent track exists", n,
                        n_cache_read=0)
    pres = shared["gt_future_present"].astype(bool)
    v0 = shared["ego_speed0"].astype(np.float64)
    plan_b = np.asarray(base["feat_plan"], np.float64).reshape(n, -1, 2)
    plan_r = np.asarray(rl["feat_plan"], np.float64).reshape(n, -1, 2)
    if plan_b.shape[1] != K:
        return _unavail(f"feat_plan holds {plan_b.shape[1]} knots, the instrument is defined on {K}", n)
    use = got & pres & np.isfinite(v0) & np.isfinite(plan_b).all((1, 2)) & np.isfinite(plan_r).all((1, 2))
    idx = np.flatnonzero(use)
    if idx.size == 0:
        return _unavail("no token has the cache read, a logged future, an ego speed and a finite plan in both arms", n, n_cache_read=int(got.sum()))
    rows = {"base": [], "rl": [], "human": [], "sit": []}
    for i in idx:
        k = int(lead_n[i])
        grid = shared["lead_grid"][i][:k].astype(np.float64)
        tr = {"grid9": grid, "lens": shared["lead_len"][i][:k].astype(np.float64)}
        human = shared["gt_future"][i][:, :2].astype(np.float64)
        rows["sit"].append(situation(select_lead(human, tr, taniteval_dir), tr))
        rows["human"].append(dk_token(human, tr, v0[i], taniteval_dir))
        rows["base"].append(dk_token(plan_b[i], tr, v0[i], taniteval_dir))
        rows["rl"].append(dk_token(plan_r[i], tr, v0[i], taniteval_dir))
    cl = np.asarray(clusters)[idx]
    pres_l = np.array([r["cap5_lead_present"] for r in rows["sit"]], bool)
    sit = np.array([r["cap5_situation"] for r in rows["sit"]], dtype=object)

    def col(arm, met):
        return np.array([r[met] for r in rows[arm]], np.float64)

    out = {"status": "COMPUTED", "n": n, "n_cache_read": int(got.sum()), "n_scored": int(idx.size), "n_logs": len(set(cl.tolist())),
           "n_truncated_agent_lists": (int(np.asarray(base["lead_truncated"], bool)[idx].sum()) if base.get("lead_truncated") is not None else None),
           "lead_counts": {"slice_has_lead": int(pres_l.sum()), "n_no_lead_on_slice_rule": int((~pres_l).sum()),
                           "base_has_lead": int(sum(r["lead_found"] for r in rows["base"])), "rl_has_lead": int(sum(r["lead_found"] for r in rows["rl"])),
                           "slice_has_lead_but_base_lost_it": int(sum(1 for p, r in zip(pres_l, rows["base"]) if p and not r["lead_found"])),
                           "slice_has_lead_but_rl_lost_it": int(sum(1 for p, r in zip(pres_l, rows["rl"]) if p and not r["lead_found"]))},
           "situation_counts": {s: int((sit == s).sum()) for s in SITUATIONS}, "tier": TIER, "estimator": ESTIMATOR, "slices": {},
           "note": "delta = rl - base on the tokens where BOTH picks have the metric; descriptive (the card names no better / worse direction for headway or time gap); "
                   "the human's value on the same tokens is the reference; n < 50 is UNDERPOWERED and decides nothing"}
    slices = {"all_lead_tokens": pres_l}
    slices.update({s: (sit == s) for s in SITUATIONS})
    for name, m in slices.items():
        cell = {"n": int(m.sum()), "underpowered": bool(m.sum() < MIN_SLICE_N), "metrics": {}}
        for met in DK_METRICS:
            b, r, h = np.where(m, col("base", met), np.nan), np.where(m, col("rl", met), np.nan), np.where(m, col("human", met), np.nan)
            blk = _row(r, b, cl, paired_fn, "s" if met != "headway_min_m" else "m", False, True)
            blk.update({"n_base": int(np.isfinite(b).sum()), "n_rl": int(np.isfinite(r).sum()), "n_human": int(np.isfinite(h).sum()),
                        "base_mean": float(np.nanmean(b)) if np.isfinite(b).any() else None, "rl_mean": float(np.nanmean(r)) if np.isfinite(r).any() else None,
                        "human_mean": float(np.nanmean(h)) if np.isfinite(h).any() else None})
            cell["metrics"][met] = blk
        out["slices"][name] = cell
    return out

