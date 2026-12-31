#!/usr/bin/env python3
"""r10rl_famext_frame.py -- the famext FRAME CHECK (seal v2 D7; `tanitad/eval/r10rl_families.py` KNOWN GAP): do the ego-frame lead tracks of a stage-2 dump and the
export's logged future (`gt_future`) live in ONE frame?  Distance keeping is not quotable until this passes.

    python r10rl_famext_frame.py check --dump DIR --metric-cache ROOT --n N --tol-m X --out record.json

For N tokens of the dump (the N smallest by sha256 of the token: deterministic, no sampling) the check reads the token's NAVSIM `metric_cache.pkl`
(`<ROOT>/<log>/<scenario_type>/<token>/metric_cache.pkl`), takes the cache's OWN logged human trajectory (global frame), expresses it in the ego rear-axle frame at t0 with
the SAME transform `r10rl_families.scene_tracks_ego` applies to the agent tracks, and compares its position at the 8 plan times (0.5 .. 4.0 s) with the dump's
`gt_future[:, :2]` (the export's `human_future_poses`).  PASS = every compared pose is within `--tol-m` metres AND at least `--n` tokens were compared.  `--n` and `--tol-m`
have NO default: they are the PI's / the card's numbers, not this script's.

If the cache's trajectory layout cannot be read the verdict is UNREADABLE (exit 4, `ZZR10RL_FRAME_UNREADABLEZZ`), never PASS and never "no residual".  A residual above the
tolerance is FAIL (exit 3, `ZZR10RL_FRAME_FAILZZ`): the finding is then the size and pattern of the residual (an offset = a rear-axle / centre mix-up; a rotation = a yaw
convention), recorded in the record, and the distance-keeping rows stay UNQUOTABLE.  PASS prints `ZZR10RL_FRAME_OKZZ`.

Evidence class: the PURE comparison is MEASURED by `stack/tests/test_r10rl_thor_kit.py` on synthetic data (a deliberate offset and a deliberate yaw error each go FAIL; an
exact match PASSES).  The cache-trajectory EXTRACTION (`human_global_poses`) is written against the nuPlan `InterpolatedTrajectory` pickle layout and has NEVER met a real
cache: UNVERIFIED, which is why an unreadable layout is a refusal.  numpy only.

THE NAVSIM v1.1 CACHE HAS NO HUMAN TRAJECTORY (MM 2026-12-21, MEASURED on Thor's navtrain-sample cache, first live run: UNREADABLE on `_time_us`).  Its MetricCache fields
are file_path, trajectory (the PDM-Closed reference, NOT the human), ego_state, observation, centerline, route_lane_ids, drivable_area_map; its TimePoint pickles as
`{"time_us": ...}` (read through `_sv`, never `._time_us`).  So with `--logs-root DIR` the human future comes from the NAVSIM LOG the scene was cut from
(`<DIR>/<log>.pkl`, a list of frames at 2 Hz): frames i+1 .. i+8 after the token's own frame i, `ego2global_translation[:2]` = the REAR AXLE in the global frame
(MEASURED on one token: the log's frame-i translation equals the cache's centre - rear_axle_to_center x (cos h, sin h) to about 1 mm).  That is the source
`human_future_poses` is cut from, so a PASS says the cache's ego frame (the agents' frame) and `gt_future` agree.  The ego pose at t0 stays the CACHE's (the transform
the agent tracks get).  The record also carries `t0_offset_m` (log frame i vs the cache's rear axle) per token, and `source`.  A cache WITH a human trajectory (v2) keeps
the cache path.  Without `--logs-root` a v1.1 cache is UNREADABLE with that reason, never PASS.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import lzma
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
for _p in (_HERE, _STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "r10rl-famext-frame/1"
N_POSES = 8
DT_S = 0.5
T_TOL_S = 1e-3


class FrameUnreadable(Exception):
    pass


def to_ego(poses_global: np.ndarray, ego: tuple) -> np.ndarray:
    """[N, >=2] global -> the ego rear-axle frame at t0 (x forward, y left): the transform of `r10rl_families.scene_tracks_ego`."""
    x0, y0, h = ego
    d = np.asarray(poses_global, float)[:, :2] - np.array([x0, y0])
    c, s = math.cos(h), math.sin(h)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=-1)


def residuals(human_ego: np.ndarray, gt_future: np.ndarray) -> np.ndarray:
    """per-pose Euclidean position residual [8] (m) between the cache's human future (ego frame) and the export's `gt_future`."""
    h = np.asarray(human_ego, float)[:, :2]
    g = np.asarray(gt_future, float)[:, :2]
    if h.shape != (N_POSES, 2) or g.shape != (N_POSES, 2):
        raise ValueError(f"shapes {h.shape} / {g.shape}, need ({N_POSES}, 2)")
    return np.hypot(h[:, 0] - g[:, 0], h[:, 1] - g[:, 1])


def judge(per_token: dict, *, n_min: int, tol_m: float) -> dict:
    """pure verdict from {token: residuals[8]}."""
    if not per_token:
        return {"verdict": "FAIL", "why": "no token was compared", "n": 0}
    allr = np.concatenate([np.asarray(v, float) for v in per_token.values()])
    if not np.isfinite(allr).all():
        return {"verdict": "FAIL", "why": "a residual is not finite", "n": len(per_token)}
    mx = float(allr.max())
    out = {"n": len(per_token), "max_residual_m": mx, "mean_residual_m": float(allr.mean()), "tol_m": float(tol_m), "n_min": int(n_min)}
    if len(per_token) < int(n_min):
        return {**out, "verdict": "FAIL", "why": f"only {len(per_token)} tokens compared, {n_min} asked"}
    if mx > float(tol_m):
        worst = sorted(per_token, key=lambda t: -float(np.max(per_token[t])))[:5]
        return {**out, "verdict": "FAIL", "why": f"max residual {mx:.4f} m > {tol_m} m", "worst_tokens": worst}
    return {**out, "verdict": "PASS", "why": "every compared pose within tolerance"}


def _sv(o) -> dict:
    st = getattr(o, "_state", None)
    if isinstance(st, tuple) and len(st) == 2 and isinstance(st[1], dict):
        return st[1]
    return dict(o.__dict__)


def load_cache(path):
    from tanitad.eval import r10rl_families as RF
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        raw = lzma.decompress(raw)
    except lzma.LZMAError:
        pass
    return RF._U(io.BytesIO(raw)).load()


def _time_us(tp) -> int:
    """a pickled TimePoint -> microseconds.  The NAVSIM v1.1 cache pickles it as `{"time_us": ...}` (MEASURED); `_time_us` is accepted too."""
    st = _sv(tp)
    for k in ("time_us", "_time_us"):
        if k in st:
            return int(st[k])
    raise AttributeError(f"TimePoint carries none of time_us / _time_us (keys {sorted(st)[:6]})")


def cache_ego(mc) -> tuple:
    """-> (ego_rear_axle_global (x, y, yaw), t0_us): the transform `r10rl_families.load_scene` gives the agent tracks."""
    try:
        c = _sv(mc.ego_state._car_footprint._center)
        r = float(mc.ego_state._dynamic_car_state._rear_axle_to_center_dist)
        h = float(c["heading"])
        return (float(c["x"]) - r * math.cos(h), float(c["y"]) - r * math.sin(h), h), _time_us(mc.ego_state._time_point)
    except Exception as ex:                                              # noqa: BLE001
        raise FrameUnreadable(f"{type(ex).__name__}: {str(ex)[:160]}") from ex


LOG_T_TOL_S = 0.05     # a log frame k steps after t0 within 50 ms of t0 + 0.5 k s is on time (the 2 Hz jitter is ~0.1 ms per step; a MISSING frame is 0.5 s off)


def human_global_poses_from_log(frames: list, token: str, t0_us: int) -> tuple:
    """NAVSIM log frames (the scene's source, 2 Hz) -> (poses_global [8, 2] rear axle at frames i+1..i+8, t0 frame translation [2], max |time offset| s).

    BY INDEX, as NAVSIM cuts `human_future_poses` (`Scene.get_future_trajectory`: frames start+1 .. start+8 of the scene, never by timestamp).  A log with a
    missing frame (MEASURED 2026-12-21: 1 of the first 200 sample tokens, t0 + 7 frames = +0.4993 s late) is therefore compared as NAVSIM built it, and its
    time offset is RETURNED (the record counts such tokens), not refused: the check is about the FRAME, the 0.10 m bar is unchanged."""
    try:
        idx = [i for i, fr in enumerate(frames) if str(fr.get("token")) == str(token)]
        if len(idx) != 1:
            raise FrameUnreadable(f"the token is in its log {len(idx)} times (need exactly 1)")
        i = idx[0]
        if i + N_POSES >= len(frames):
            raise FrameUnreadable(f"the log has {len(frames) - 1 - i} frames after the token, need {N_POSES}")
        ts0 = int(frames[i]["timestamp"])
        if abs(ts0 - int(t0_us)) > T_TOL_S * 1e6:
            raise FrameUnreadable(f"the log frame's timestamp is {(ts0 - int(t0_us)) / 1e6:+.6f} s from the cache's t0")
        xy, worst = [], 0.0
        for k in range(1, N_POSES + 1):
            fr = frames[i + k]
            worst = max(worst, abs(int(fr["timestamp"]) - ts0 - int(round(k * DT_S * 1e6))) / 1e6)
            xy.append(np.asarray(fr["ego2global_translation"], float)[:2])
        return np.asarray(xy, float), np.asarray(frames[i]["ego2global_translation"], float)[:2], worst
    except FrameUnreadable:
        raise
    except Exception as ex:                                              # noqa: BLE001
        raise FrameUnreadable(f"log layout: {type(ex).__name__}: {str(ex)[:160]}") from ex


def human_global_poses(mc) -> tuple:
    """-> (ego_rear_axle_global (x, y, yaw), poses_global [8, 2]) at t0 + 0.5 k s from the cache's OWN human trajectory (a v2 cache).  Raises FrameUnreadable on any surprise."""
    ego, t0 = cache_ego(mc)
    ht = getattr(mc, "human_trajectory", None)
    if ht is None:
        raise FrameUnreadable("the metric cache carries no human trajectory (NAVSIM v1.1: the PDM-Closed reference only); pass --logs-root")
    try:
        states = list(getattr(ht, "_trajectory"))
        times, xy = [], []
        for s in states:
            cc = _sv(s._car_footprint._center)
            hh = float(cc["heading"])
            rr = float(s._dynamic_car_state._rear_axle_to_center_dist)
            xy.append((float(cc["x"]) - rr * math.cos(hh), float(cc["y"]) - rr * math.sin(hh)))
            times.append(_time_us(s._time_point))
    except Exception as ex:                                              # noqa: BLE001
        raise FrameUnreadable(f"{type(ex).__name__}: {str(ex)[:160]}") from ex
    times = np.asarray(times, np.int64)
    out = []
    for k in range(1, N_POSES + 1):
        want = t0 + int(round(k * DT_S * 1e6))
        j = int(np.argmin(np.abs(times - want)))
        if abs(int(times[j]) - want) > T_TOL_S * 1e6:
            raise FrameUnreadable(f"no logged state within {T_TOL_S} s of t0 + {k * DT_S} s")
        out.append(xy[j])
    return ego, np.asarray(out, float)


def find_cache(root: str, token: str) -> str | None:
    hits = glob.glob(os.path.join(root, "*", "*", token, "metric_cache.pkl"))
    return sorted(hits)[0] if hits else None


def pick_tokens(tokens, n: int) -> list:
    return sorted(tokens, key=lambda t: hashlib.sha256(str(t).encode()).hexdigest())[:n]


def load_log(logs_root: str, log_name: str, _memo: dict = {}) -> list:  # noqa: B006  (one log is read once per run)
    p = os.path.join(logs_root, f"{log_name}.pkl")
    if p not in _memo:
        import pickle
        if not os.path.isfile(p):
            raise FrameUnreadable(f"no NAVSIM log {log_name}.pkl under --logs-root")
        try:
            with open(p, "rb") as fh:
                _memo[p] = pickle.load(fh)
        except Exception as ex:                                      # noqa: BLE001
            raise FrameUnreadable(f"log {log_name}.pkl: {type(ex).__name__}: {str(ex)[:120]}") from ex
    return _memo[p]


def check(dump_dir: str, metric_cache: str, n: int, tol_m: float, logs_root: str = "") -> dict:
    import r10rl_probe_read as RD
    rows = RD.load_dir(dump_dir)
    if rows is None:
        raise FileNotFoundError(f"no part_*.npz in {dump_dir}")
    for k in ("token", "gt_future", "gt_future_present"):
        if k not in rows:
            raise KeyError(f"the dump has no `{k}` column (re-dump with --full-fan --family-inputs)")
    toks = [str(t) for t in rows["token"]]
    idx = {t: i for i, t in enumerate(toks)}
    usable = [t for t in toks if bool(rows["gt_future_present"][idx[t]])]
    per, skipped, t0off, gaps = {}, [], {}, []
    for t in pick_tokens(usable, n):
        p = find_cache(metric_cache, t)
        if p is None:
            skipped.append(t)
            continue
        try:
            mc = load_cache(p)
        except Exception as ex:                                      # noqa: BLE001
            raise FrameUnreadable(f"{p}: {type(ex).__name__}: {str(ex)[:120]}") from ex
        if logs_root:
            ego, t0 = cache_ego(mc)
            log_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p))))       # <ROOT>/<log>/<scenario_type>/<token>/metric_cache.pkl
            if "log_name" in rows and str(rows["log_name"][idx[t]]) != log_name:
                raise FrameUnreadable("the dump's log_name and the cache's log directory differ for a token")
            hg, xy0, late = human_global_poses_from_log(load_log(logs_root, log_name), t, t0)
            t0off[t] = float(np.hypot(*(xy0 - np.asarray(ego[:2], float))))
            if late > LOG_T_TOL_S:
                gaps.append(late)
        else:
            ego, hg = human_global_poses(mc)
        per[t] = residuals(to_ego(hg, ego), np.asarray(rows["gt_future"][idx[t]], float))
    v = judge(per, n_min=n, tol_m=tol_m)
    out = {"schema": SCHEMA, **v, "n_asked": int(n), "n_usable_in_dump": len(usable), "tokens_without_cache": skipped, "dump": os.path.abspath(dump_dir),
           "source": ("the NAVSIM log frames i+1..i+8 (ego2global_translation = rear axle), ego pose at t0 from the cache" if logs_root
                      else "the cache's own human trajectory"),
           "per_token_max_m": {t: float(np.max(r)) for t, r in sorted(per.items())}}
    if logs_root:
        out["t0_offset_m"] = {"max": float(max(t0off.values())) if t0off else None, "mean": float(np.mean(list(t0off.values()))) if t0off else None,
                              "what": "log frame i translation vs the cache's rear axle at t0 (descriptive; the verdict reads the 8 future poses)"}
        out["log_time_gaps"] = {"n_tokens": len(gaps), "max_s": float(max(gaps)) if gaps else 0.0, "tol_s": LOG_T_TOL_S,
                                "what": "tokens whose 8 future log frames are not all within tol of t0 + 0.5 k s (a missing frame); compared BY INDEX as NAVSIM builds the future"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--dump", required=True)
    c.add_argument("--metric-cache", required=True)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--tol-m", type=float, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--logs-root", default="", help="the NAVSIM logs dir (<log>.pkl): the human future of a v1.1 cache, which carries none of its own")
    a = ap.parse_args(argv)
    if a.n < 1 or not (a.tol_m > 0.0 and math.isfinite(a.tol_m)):
        print("REFUSED: --n must be >= 1 and --tol-m a positive finite number")
        return 2
    if os.path.exists(a.out):
        print(f"REFUSED: {a.out} exists (a record is never rewritten)")
        return 2
    try:
        rec = check(a.dump, a.metric_cache, a.n, a.tol_m, logs_root=a.logs_root)
    except FrameUnreadable as ex:
        rec = {"schema": SCHEMA, "verdict": "UNREADABLE", "why": str(ex), "dump": os.path.abspath(a.dump)}
        _w(a.out, rec)
        print(f"FRAME-UNREADABLE: {ex}\nZZR10RL_FRAME_UNREADABLEZZ")
        return 4
    except (FileNotFoundError, KeyError, ValueError) as ex:
        print(f"REFUSED: {ex}")
        return 2
    _w(a.out, rec)
    print(f"FRAME-{rec['verdict']}: n={rec.get('n')} max={rec.get('max_residual_m')} tol={a.tol_m} {rec['why']}")
    if rec["verdict"] == "PASS":
        print("ZZR10RL_FRAME_OKZZ")
        return 0
    print("ZZR10RL_FRAME_FAILZZ")
    return 3


def _w(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(main())
