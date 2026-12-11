"""Builds the R10-F const table (`tanitad.r10_hier_const/1`): the TRAIN-set marginals every hierarchy feed is replaced by in `--r10-hier-feed const`
(SPEC_REFCV10_S3.md sec. 1.4 / 2.4). The marginals come from the SAME label releases A1 trains on:

  inputs (both row-aligned, same N):
    1. the v9 train release (`v9_labels_nt_train.npz`, via `tanitad.data.v9_labels.load_v9_release`, md5-bound) or, for tests / a Thor extract, a plain npz holding its rows
       (`--rows-npz`): columns `lat_v7id_a` (or `_b`), `lon_v7id`, `goal_y`, `goal_w` (int bitmasks over GOAL22)
    2. the aux npz (`tanitad.r10_hier_aux/1`), produced on Thor from `traj_tgt` with the trainer's own tagger / constraint targets (MM question Q-D in refcv10_hier.py):
       `gt_lat3` / `gt_lon6` int [N] (the GT plan's tags, -1 = none), `goal2s_xy` [N, 2] + `goal2s_valid` bool [N], `cons_lat_t` / `cons_lon_t` [N, 2] (normalised targets, NaN = undefined)
  table:
    tac8_lat_logp / tac8_lon_logp [8]   log of the smoothed class frequency of the v9 v7-id targets (ids < 0 skipped)
    behaviour_valid [22]                smoothed P(token true) over rows whose weight bit is set
    logp_lat3 [3] / logp_lon6 [6]       log of the smoothed GT-plan-tag frequency, floored at LOGP_FLOOR
    cons_lat8 / cons_lon8 [8, 2]        per v7 class: the median of the normalised constraint targets over the rows of that class (0 where the class has no row)
    goal2s_xy [2]                       the mean valid 2 s GT goal
  smoothing: additive alpha = 1 on every count. The file is deterministic (sorted keys, no timestamp): the same inputs give the same md5, which is printed and written to `<out>.md5`.

Usage:  python build_r10_hier_const.py --out table.json --aux aux.npz (--v9-release rel.npz --v9-md5 MD5 | --rows-npz rows.npz) [--lat-variant a]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Mapping

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tanitad.refs import refcv10_hier as H  # noqa: E402

SMOOTHING = 1.0
BUILDER = "scripts/build_r10_hier_const.py"
AUX_KEYS = ("gt_lat3", "gt_lon6", "goal2s_xy", "goal2s_valid", "cons_lat_t", "cons_lon_t")


def _logfreq(ids: np.ndarray, n: int, alpha: float, floor: float | None = None) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < n)]
    c = np.bincount(ids, minlength=n).astype(np.float64) + alpha
    lp = np.log(c / c.sum())
    return lp if floor is None else np.maximum(lp, floor)


def _bit(x: np.ndarray, i: int) -> np.ndarray:
    return ((np.asarray(x, dtype=np.int64) >> i) & 1).astype(bool)


def _median_by_class(cls: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, H.N_CONS), dtype=np.float64)
    for q in range(n):
        v = vals[np.asarray(cls) == q]
        for d in range(H.N_CONS):
            x = v[:, d][np.isfinite(v[:, d])]
            out[q, d] = float(np.median(x)) if x.size else 0.0
    return out


def build_table(rows: Mapping[str, np.ndarray], aux: Mapping[str, np.ndarray], lat_variant: str = "a", alpha: float = SMOOTHING) -> tuple[dict, dict]:
    """(arrays, meta). Pure: no file is read or written. Refuses misaligned inputs."""
    lat, lon = np.asarray(rows[f"lat_v7id_{lat_variant}"]), np.asarray(rows["lon_v7id"])
    gy, gw = np.asarray(rows["goal_y"]), np.asarray(rows["goal_w"])
    n = len(lat)
    miss = [k for k in AUX_KEYS if k not in aux]
    if miss:
        raise ValueError(f"[r10-hier-build] the aux file lacks {miss}")
    for k in AUX_KEYS:
        if len(aux[k]) != n:
            raise ValueError(f"[r10-hier-build] aux[{k}] has {len(aux[k])} rows, the release has {n}: the two files are not row-aligned")
    for k, a in (("lon_v7id", lon), ("goal_y", gy), ("goal_w", gw)):
        if len(a) != n:
            raise ValueError(f"[r10-hier-build] rows[{k}] has {len(a)} rows, expected {n}")
    if n == 0:
        raise ValueError("[r10-hier-build] no rows")
    beh = np.zeros(H.N_BEHAV, dtype=np.float64)
    for i in range(H.N_BEHAV):
        w = _bit(gw, i)
        pos, neg = int((w & _bit(gy, i)).sum()), int((w & ~_bit(gy, i)).sum())
        beh[i] = (pos + alpha) / (pos + neg + 2.0 * alpha)
    gl, go = np.asarray(aux["gt_lat3"]), np.asarray(aux["gt_lon6"])
    ok = np.asarray(aux["goal2s_valid"]).astype(bool)
    g2 = np.asarray(aux["goal2s_xy"], dtype=np.float64)
    ok = ok & np.all(np.isfinite(g2), axis=1)
    arrays = {
        "tac8_lat_logp": _logfreq(lat, H.N_TAC8, alpha), "tac8_lon_logp": _logfreq(lon, H.N_TAC8, alpha), "behaviour_valid": beh,
        "logp_lat3": _logfreq(gl, H.r8c.N_LAT3, alpha, H.LOGP_FLOOR), "logp_lon6": _logfreq(go, H.r8c.N_LON6, alpha, H.LOGP_FLOOR),
        "cons_lat8": _median_by_class(lat, np.asarray(aux["cons_lat_t"], dtype=np.float64), H.N_TAC8),
        "cons_lon8": _median_by_class(lon, np.asarray(aux["cons_lon_t"], dtype=np.float64), H.N_TAC8),
        "goal2s_xy": g2[ok].mean(axis=0) if ok.any() else np.zeros(2),
    }
    meta = {"schema": H.SCHEMA, "n_rows": int(n), "n_hyp_rows": int(((gl >= 0) & (go >= 0)).sum()), "n_goal2s_rows": int(ok.sum()), "smoothing": float(alpha),
            "source": {"lat_variant": lat_variant}, "builder": BUILDER}
    H.validate_arrays(arrays)
    return arrays, meta


def write_table(path, arrays: Mapping, meta: Mapping) -> str:
    """Writes the deterministic table, then RE-LOADS it through the loader with its own md5 (never trust a writer that has not been read back). Returns the md5."""
    p = Path(path)
    p.write_bytes(H.table_bytes(arrays, meta))
    md5 = H.table_md5(p)
    H.load_table(p, md5)
    Path(str(p) + ".md5").write_text(md5 + "\n", encoding="utf-8")
    return md5


def _file_md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--aux", required=True)
    ap.add_argument("--v9-release", default=None)
    ap.add_argument("--v9-md5", default=None)
    ap.add_argument("--rows-npz", default=None)
    ap.add_argument("--lat-variant", default="a", choices=("a", "b"))
    a = ap.parse_args(argv)
    if bool(a.v9_release) == bool(a.rows_npz):
        ap.error("name exactly one of --v9-release (with --v9-md5) or --rows-npz")
    if a.v9_release:
        if not a.v9_md5:
            ap.error("--v9-release needs --v9-md5")
        from tanitad.data import v9_labels as V9
        rel = V9.load_v9_release(str(a.v9_release), expect_md5=str(a.v9_md5))
        rows, src_path, src_md5 = rel.rows, a.v9_release, rel.md5
    else:
        z = np.load(a.rows_npz, allow_pickle=False)
        rows, src_path, src_md5 = {k: z[k] for k in z.files}, a.rows_npz, _file_md5(a.rows_npz)
    zx = np.load(a.aux, allow_pickle=False)
    aux = {k: zx[k] for k in zx.files}
    arrays, meta = build_table(rows, aux, a.lat_variant)
    meta["source"].update({"rows": Path(src_path).name, "rows_md5": src_md5, "aux": Path(a.aux).name, "aux_md5": _file_md5(a.aux), "aux_schema": H.AUX_SCHEMA})
    md5 = write_table(a.out, arrays, meta)
    print(f"[r10-hier-build] {a.out} md5 {md5} rows {meta['n_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
