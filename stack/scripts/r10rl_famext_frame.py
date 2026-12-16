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


def human_global_poses(mc) -> tuple:
    """-> (ego_rear_axle_global (x, y, yaw), poses_global [8, 2]) at t0 + 0.5 k s.  UNVERIFIED on a real cache; raises FrameUnreadable on any surprise."""
    try:
        c = _sv(mc.ego_state._car_footprint._center)
        r = float(mc.ego_state._dynamic_car_state._rear_axle_to_center_dist)
        h = float(c["heading"])
        ego = (float(c["x"]) - r * math.cos(h), float(c["y"]) - r * math.sin(h), h)
        t0 = int(mc.ego_state._time_point._time_us)
        ht = getattr(mc, "human_trajectory", None)
        states = list(getattr(ht, "_trajectory"))
        times, xy = [], []
        for s in states:
            cc = _sv(s._car_footprint._center)
            hh = float(cc["heading"])
            rr = float(s._dynamic_car_state._rear_axle_to_center_dist)
            xy.append((float(cc["x"]) - rr * math.cos(hh), float(cc["y"]) - rr * math.sin(hh)))
            times.append(int(s._time_point._time_us))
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


def check(dump_dir: str, metric_cache: str, n: int, tol_m: float) -> dict:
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
    per, skipped = {}, []
    for t in pick_tokens(usable, n):
        p = find_cache(metric_cache, t)
        if p is None:
            skipped.append(t)
            continue
        try:
            mc = load_cache(p)
        except Exception as ex:                                      # noqa: BLE001
            raise FrameUnreadable(f"{p}: {type(ex).__name__}: {str(ex)[:120]}") from ex
        ego, hg = human_global_poses(mc)
        per[t] = residuals(to_ego(hg, ego), np.asarray(rows["gt_future"][idx[t]], float))
    v = judge(per, n_min=n, tol_m=tol_m)
    return {"schema": SCHEMA, **v, "n_asked": int(n), "n_usable_in_dump": len(usable), "tokens_without_cache": skipped, "dump": os.path.abspath(dump_dir),
            "per_token_max_m": {t: float(np.max(r)) for t, r in sorted(per.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--dump", required=True)
    c.add_argument("--metric-cache", required=True)
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--tol-m", type=float, required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.n < 1 or not (a.tol_m > 0.0 and math.isfinite(a.tol_m)):
        print("REFUSED: --n must be >= 1 and --tol-m a positive finite number")
        return 2
    if os.path.exists(a.out):
        print(f"REFUSED: {a.out} exists (a record is never rewritten)")
        return 2
    try:
        rec = check(a.dump, a.metric_cache, a.n, a.tol_m)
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
