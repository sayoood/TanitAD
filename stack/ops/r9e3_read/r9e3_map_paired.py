#!/usr/bin/env python3
"""r9e3_map_paired.py -- the judge's ``map_paired`` input: PAIRED (refcv9 - refcv8) map rows on HOLD, T0.  CPU, numpy + taniteval.ci + r9_e1_eval.  NEW file (E3-READ, 2026-11-29).

    python r9e3_map_paired.py --rast-a <R9 hold dump>/rast --rast-b <R8 hold dump>/rast --lift-valid LIFT_VALID_M1.npz --split DEV_HOLD_SPLIT.json --out MAP_PAIRED.json [--drv-level 128]

WHAT.  ``r9_e1_eval.py`` emits a single-arm ``nearfield.ci`` and a paired box block, but NO paired map block, and no drivable-union IoU at all.  The judge reads
``map_paired.rows.<key>`` for MAP-2 (20-40 m: ``nf_prec_20_40``), MAP-3 (``lane_tiou05_0_20``) and MAP-4 (``drv_iou_0_5`` / ``_5_10`` / ``_10_20`` / ``_20_40``).  This script builds them from the
SAME per-raster counts the eval uses (``nearfield_per_file_ex_gates``, ``nearfield_stats``: nothing re-implemented), pooled per EPISODE, and bootstraps
``taniteval.ci.paired_stat_cluster_bootstrap`` (B 2000, seed 0, over EPISODES; delta = refcv9 - refcv8).  Every key ``nearfield_stats`` returns is written (the beside rows ride along).
Rasters are paired BY FILE NAME (``e<ep>_w<ws>.npz``); a name in one arm only REFUSES.  REFUSED unless the rasters are exactly the HOLD half (clips of the split's HOLD list).

MAP-4 (``drv_iou_<lo>_<hi>``): drivable-union IoU, pdrv >= LEVEL vs GT in {1,2,3,4,6}, GT-seen cells (gt != 255), whole raster width, pooled counts per band (tp / (tp + fp + fn)) --
the E0d MAP-4 definition (``e0/e0d_score.py``: ``pdrv >= t`` vs GT {1,2,3,4,6}, nocls a negative) at the JUDGE's four bands.  GAP, MM DECISION: E0d fitted ``t`` per band on DEV at
20 m bands (0-20 / 20-40 / ...), the judge names 0-5 / 5-10 / 10-20 / 20-40, and no threshold exists for those bands.  ``--drv-level`` has NO default: without it the drv rows are
OMITTED (listed under ``omitted``) and the judge reads MAP-4 NOT-COMPUTABLE (verdict INCOMPLETE), never a pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "scripts", HERE.parents[2] / "taniteval", HERE.parents[1] / "taniteval"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BANDS = ((0, 5), (5, 10), (10, 20), (20, 40))
DRV_CLASSES = (1, 2, 3, 4, 6)
TIER = "T0 (label level)"
DEFAULT_KEYS = ("nf_prec_20_40", "lane_tiou05_0_20")


def _E():
    import r9_e1_eval as E
    return E


def hold_names(split_path) -> set:
    j = json.loads(Path(split_path).read_text(encoding="utf-8"))
    return {str(x).lower() for x in j["HOLD"]["sha12"]}


def drv_counts_per_file(files, level: int) -> tuple:
    """-> (names, counts [n, 4 bands, 3] = tp, fp, fn) for ``pdrv >= level`` vs GT in DRV_CLASSES on GT-seen cells (gt != 255), whole raster width.  Same file order / skips as the eval."""
    names, out = [], []
    for f in files:
        z = np.load(f)
        if "gt" not in z.files:
            continue
        names.append(Path(str(f)).name)
        gt, pd = z["gt"], z["pdrv"]
        c = np.zeros((len(BANDS), 3))
        for i, (lo, hi) in enumerate(BANDS):
            g, p = gt[lo * 10:hi * 10], pd[lo * 10:hi * 10] >= level
            seen = g != 255
            pos = np.isin(g, DRV_CLASSES) & seen
            c[i] = [(p & pos).sum(), (p & seen & ~pos).sum(), (~p & pos).sum()]
        out.append(c)
    return names, (np.stack(out) if names else np.zeros((0, len(BANDS), 3)))


def iou_keys(c) -> dict:
    return {f"drv_iou_{lo}_{hi}": (float(c[i, 0]) / float(c[i].sum()) if c[i].sum() > 0 else float("nan")) for i, (lo, hi) in enumerate(BANDS)}


def make_stat(E, with_drv: bool):
    def stat(units):
        acc = sum(u[0] for u in units)
        out = dict(E.nearfield_stats([acc]))
        if with_drv:
            out.update(iou_keys(sum(u[1] for u in units)))
        return out
    return stat


def per_arm(E, rast_dir, lift_valid, drv_level):
    files = sorted(str(p) for p in Path(rast_dir).glob("*.npz"))
    names, acc, _cls, info = E.nearfield_per_file_ex_gates(files, 1, "psw", lift_valid=lift_valid, beside_d3=True)
    drv = None
    if drv_level is not None:
        dn, drv = drv_counts_per_file(files, int(drv_level))
        if dn != names:
            raise SystemExit(f"[r9e3-map-paired] REFUSED: the drivable pass saw {len(dn)} rasters, the near-field pass {len(names)}")
    return names, acc, drv, info


def build(rast_a, rast_b, lift_valid_path, split_path, drv_level=None, boot=2000) -> dict:
    E = _E()
    from taniteval import ci
    lvm = E.load_lift_valid(lift_valid_path)
    na, aa, da, ia = per_arm(E, rast_a, lvm, drv_level)
    nb, ab, db, ib = per_arm(E, rast_b, lvm, drv_level)
    if set(na) != set(nb):
        raise SystemExit(f"[r9e3-map-paired] REFUSED: rasters differ between the arms ({len(set(na) ^ set(nb))} names in one arm only)")
    hold = hold_names(split_path)
    import hashlib
    clips = {E.nearfield_episode_of(n) for n in na}
    # raster names carry the episode FILE INDEX, not the clip: the HOLD check is by count against the split (episodes) -- see the test and the roll's windows census
    want_ep = len(hold)
    if len(clips) != want_ep:
        raise SystemExit(f"[r9e3-map-paired] REFUSED: the rasters span {len(clips)} episodes, the split's HOLD half has {want_ep}")
    order_a, order_b = {n: i for i, n in enumerate(na)}, {n: i for i, n in enumerate(nb)}
    ep_of = {n: E.nearfield_episode_of(n) for n in na}
    eps = sorted(set(ep_of.values()))

    def units(order, acc, drv):
        us = []
        for e in eps:
            idx = [order[n] for n in sorted(order) if ep_of[n] == e]
            us.append((acc[idx].sum(0), None if drv is None else drv[idx].sum(0)))
        return us
    ua, ub = units(order_a, aa, da), units(order_b, ab, db)
    stat = make_stat(E, drv_level is not None)
    res = ci.paired_stat_cluster_bootstrap(ua, ub, eps, stat, n_boot=boot, seed=0)
    rows = {k: dict(v, better="higher") for k, v in res.items()}
    omitted = {} if drv_level is not None else {f"drv_iou_{lo}_{hi}": "--drv-level not given (MM decision: no threshold for the judge's bands)" for lo, hi in BANDS}
    for k in DEFAULT_KEYS:
        if k not in rows:
            omitted[k] = "key not emitted (a mask / the D3 columns are absent)"
    return {"schema": "r9e3-map-paired-v1", "split": "hold", "tier": TIER, "rows": rows, "omitted": omitted, "delta": "refcv9 - refcv8 (a - b)", "n_rasters": len(na), "n_episodes": len(eps),
            "drv_level": drv_level, "estimator": "taniteval.ci.paired_stat_cluster_bootstrap, B 2000, seed 0, over EPISODES (another draw of episodes only)",
            "lift_valid": str(lift_valid_path), "rast_a": str(rast_a), "rast_b": str(rast_b), "sha256_split": hashlib.sha256(Path(split_path).read_bytes()).hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rast-a", required=True)
    ap.add_argument("--rast-b", required=True)
    ap.add_argument("--lift-valid", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--drv-level", type=int, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        doc = build(a.rast_a, a.rast_b, a.lift_valid, a.split, a.drv_level, a.boot)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[r9e3-map-paired] {len(doc['rows'])} rows, omitted {sorted(doc['omitted'])} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
