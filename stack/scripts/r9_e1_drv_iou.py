#!/usr/bin/env python3
"""r9_e1_drv_iou.py -- the drivable-union IoU rows of the F1 verdict's clause-3 veto (PREREG_F1_MAP_LEVER_2026-11-30 s3: "drv IoU in any band"). CPU, numpy.

``r9_e1_eval.py`` emits NO drivable-union IoU row. This module reads it from the SAME raster dirs the E1 verdict already reads (``--rast-arm`` / ``--rast-ref``) plus the
floor's two (``--drv-floor-rast-c0`` / ``-c1``): per band, ``drv_iou_<lo>_<hi>`` = tp / (tp + fp + fn) of ``pdrv >= level`` against GT in {1, 2, 3, 4, 6} on GT-seen cells
(``gt != 255``), whole raster width, pooled by COUNTS per episode -- the E0d MAP-4 definition and the SAME counting as ``ops/r9e3_read/r9e3_map_paired.py`` (a parity test pins the
counts). Bands are MAP-4's 0-5 / 5-10 / 10-20 / 20-40 m (each nests inside one fit band of the 0-10 / 10-40 / 40-100 m thresholds, so ``level()`` never straddles).

LEVEL: each side is cut at ITS OWN FIT level when a thresholds file is given for it (the plane ``pdrv`` of that file, else 128: ``MapThresholds.level``), exactly as every other
E1 map row (arm and reference each on their own FIT cuts); no thresholds -> fixed 128 (stamped). The FLOOR is read on the same protocol (its own two thresholds files) -- a floor
cut at 128 against an arm cut at a FIT level is not a floor.

PAIRING: arm - reference, and the floor C1 - C0, by ``taniteval.ci.paired_stat_cluster_bootstrap`` over EPISODES (the floor module's own ``make_row``): the rows drop into the
verdict's ``pair_rows`` and the floor's ``rows`` unchanged, so ``lever_read`` / ``clause3_vetoes`` judge them exactly like every other key. The four raster sets must hold the
same file names (REFUSED otherwise) and carry a ``pdrv`` plane wherever they carry a ``gt`` plane (a raster set without it -> ``DrvIouError``: the verdict then marks the veto
NOT-COMPUTABLE with that reason, never clean).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BANDS = ((0, 5), (5, 10), (10, 20), (20, 40))
DRV_CLASSES = (1, 2, 3, 4, 6)
FIXED_LEVEL = 128
KEYS = tuple("drv_iou_%d_%d" % b for b in BANDS)
GROUP = "drivable-union IoU, pdrv >= level vs GT {1,2,3,4,6}, GT-seen cells, whole raster width (E0d MAP-4; veto of PREREG_F1_MAP_LEVER s3)"


class DrvIouError(Exception):
    """The drv IoU rows cannot be computed from these inputs (the verdict marks the veto NOT-COMPUTABLE with this reason)."""


def levels_of(thr) -> dict:
    """{(lo, hi): pdrv cut} for the four bands: the thresholds' own ``pdrv`` level (128 when the file lacks the plane), or the fixed 128 with no file."""
    if thr is None:
        return {b: FIXED_LEVEL for b in BANDS}
    return {b: int(thr.level("pdrv", b[0], b[1])) for b in BANDS}


def counts_per_file(files, levels: dict, stride: int = 1) -> tuple:
    """``(names, counts [n, 4, 3])`` = (tp, fp, fn) per band, files taken as ``list(files)[::stride]`` and a file without a ``gt`` plane skipped (the near-field pass's rule)."""
    names, out = [], []
    for f in list(files)[::int(stride)]:
        z = np.load(f)
        if "gt" not in z.files:
            continue
        if "pdrv" not in z.files:
            raise DrvIouError("raster %s carries a gt plane but no `pdrv` plane: the drivable-union IoU cannot be read from it" % Path(str(f)).name)
        gt, pd = z["gt"], z["pdrv"]
        c = np.zeros((len(BANDS), 3))
        for i, (lo, hi) in enumerate(BANDS):
            g, p = gt[lo * 10:hi * 10], pd[lo * 10:hi * 10] >= levels[(lo, hi)]
            seen = g != 255
            pos = np.isin(g, DRV_CLASSES) & seen
            c[i] = [(p & pos).sum(), (p & seen & ~pos).sum(), (~p & pos).sum()]
        names.append(Path(str(f)).name)
        out.append(c)
    return names, (np.stack(out) if names else np.zeros((0, len(BANDS), 3)))


def iou_stat(units) -> dict:
    """Pooled drv IoU per band over a list of per-episode count blocks ``[4, 3]`` (NaN where a band has no positive / flag)."""
    acc = sum(units)
    return {"drv_iou_%d_%d" % b: (float(acc[i, 0]) / float(acc[i].sum()) if acc[i].sum() > 0 else float("nan")) for i, b in enumerate(BANDS)}


def _listing(d, names_file):
    fs = {p.name: str(p) for p in Path(d).glob("*.npz")}
    if names_file:
        keep = {ln.strip() for ln in Path(names_file).read_text(encoding="utf-8").splitlines() if ln.strip()}
        fs = {k: v for k, v in fs.items() if Path(k).stem in keep}
    return fs


def _units(ev, names, counts, eps_sorted, eps):
    return [counts[[i for i in range(len(names)) if eps[i] == e]].sum(0) for e in eps_sorted]


def drv_rows(rast_ref, rast_arm, rast_c0, rast_c1, *, names_file=None, stride=1, thr_ref=None, thr_arm=None, thr_c0=None, thr_c1=None, boot=2000, seed=0) -> dict:
    """-> ``{"pair": {key: floor-module row (c0 = ref, c1 = arm)}, "floor": {key: floor row (c0 = C0, c1 = C1)}, "meta": {...}}``. Raises :class:`DrvIouError`."""
    import r9_e1_eval as ev
    import r9_e1_floor as fl
    ci = ev._import_ci()
    dirs = {"ref": rast_ref, "arm": rast_arm, "c0": rast_c0, "c1": rast_c1}
    thr_paths = {"ref": thr_ref, "arm": thr_arm, "c0": thr_c0, "c1": thr_c1}
    lists = {k: _listing(d, names_file) for k, d in dirs.items()}
    common = sorted(set.intersection(*[set(v) for v in lists.values()]))
    odd = {k: len(set(v) - set(common)) for k, v in lists.items()}
    if not common or any(odd.values()):
        raise DrvIouError("the four raster sets (ref / arm / C0 / C1) hold different file names (names outside the intersection %s, common %d): not the same windows" % (odd, len(common)))
    thr = {}
    for k, p in thr_paths.items():
        try:
            thr[k] = ev.load_map_thresholds(p) if p else None
        except ev.ThresholdsError as e:
            raise DrvIouError("map thresholds refused for %s: %s" % (k, e))
    if (thr["ref"] is None) != (thr["arm"] is None) or (thr["c0"] is None) != (thr["c1"] is None):
        raise DrvIouError("thresholds must be given for both sides of a pair or neither (ref/arm, C0/C1)")
    try:
        lv = {k: levels_of(t) for k, t in thr.items()}
    except ev.ThresholdsError as e:
        raise DrvIouError("pdrv level refused: %s" % e)
    got = {}
    for k in dirs:
        got[k] = counts_per_file([lists[k][n] for n in common], lv[k], stride)
    n0 = got["ref"][0]
    if any(got[k][0] != n0 for k in got) or not n0:
        raise DrvIouError("rasters with a gt plane differ between the four sets (%s): the GT plane is the label and must be the same" % {k: len(v[0]) for k, v in got.items()})
    eps = [ev.nearfield_episode_of(n) for n in n0]
    ue = sorted(set(eps))
    units = {k: _units(ev, n0, got[k][1], ue, eps) for k in got}
    pa = ci.paired_stat_cluster_bootstrap(units["arm"], units["ref"], ue, iou_stat, n_boot=boot, seed=seed)       # arm - ref
    pf = ci.paired_stat_cluster_bootstrap(units["c1"], units["c0"], ue, iou_stat, n_boot=boot, seed=seed)         # C1 - C0
    s = {k: iou_stat(units[k]) for k in units}
    rows = {"pair": {}, "floor": {}}
    for m in KEYS:
        for tag, (lo_k, hi_k), p in (("pair", ("ref", "arm"), pa), ("floor", ("c0", "c1"), pf)):
            r = fl.make_row(m, s[lo_k][m], s[hi_k][m], p[m], n_windows=len(n0), n_episodes=len(ue), unit="raster files", family="MAP", seed=seed)
            r["group"] = GROUP
            rows[tag][m] = r
    meta = {"n_files": len(n0), "n_episodes": len(ue), "stride": int(stride), "bands_m": [list(b) for b in BANDS], "classes": list(DRV_CLASSES),
            "levels": {k: {"%d-%d" % b: lv[k][b] for b in BANDS} for k in lv},
            "level_source": {k: ("the thresholds file's pdrv plane (sha256 %s)" % thr[k].sha256[:12] if thr[k] is not None else "fixed 128 (no thresholds file)") for k in thr},
            "estimator": "taniteval.ci.paired_stat_cluster_bootstrap, B %d, seed %d, over EPISODES (arm - ref; floor C1 - C0)" % (boot, seed)}
    return dict(rows, meta=meta)
