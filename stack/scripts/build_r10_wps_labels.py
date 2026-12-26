"""refcv10 P1 / R10-WPS -- the OFFLINE builder of the waypoint-scene label store (`tanitad.r10_wps/1`, `drv_def` pdm_dac_cellcentre/2, see tanitad/refs/refcv10_wps_labels.py).

    python build_r10_wps_labels.py --token-table <token_table_nt.json> --logs-dir <openscene navsim_logs/trainval|test> \
        --maps-root <nuplan maps> --out <store.zip> [--workers N] [--limit N] [--now-row 9]

One record per NAVSIM token: the drivable mask (PDM's DAC test at cell centres, `drv_def` pdm_dac_cellcentre/2) and the oriented boxes of every annotated object at the 8 future frames (t0 + 0.5 k s), in the t0 ego frame.
The token table is the trainer's own `token_table_nt.json` (`{"rows": [{token, clip_id, log_name, ...}]}`), so the store is keyed by the SAME clip ids the trainer joins on.
Reuses R10-BEV's loader / token-table plumbing (`build_r10_bev_labels.py`) and its rasteriser. Runs where a NAVSIM build + nuplan-devkit import (the Thor `navsim-cpu` venv or the
dev-box `navsim-crun` venv). CPU only. Never imports torch.

THE FIDELITY CONTROL IS BUILT IN: the HUMAN driver's own future poses (frames 1..8, already in the scene) are labelled with the very definitions the trainer uses. The human drives on
the drivable area and does not touch an agent, so `ego_path_drivable_frac` must be ~1 and `ego_path_occupied_frac` ~0 (both in `<out>.build.json`); a time-alignment or frame error shows up
as occupied hits on the ego's own path. Failures are never silent: a token that cannot be built is listed in `failures`, and the run exits non-zero unless `--allow-failures N` covers them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_r10_bev_labels import NUM_HISTORY, load_rows, make_loader  # noqa: E402
from tanitad.refs import refcv10_bevsem_labels as BL  # noqa: E402
from tanitad.refs import refcv10_wps_labels as L  # noqa: E402

#: the t0 frame of a NAVSIM token is index NUM_HISTORY - 1; the 8 future frames follow it
SLOT_FRAMES_AUDIT = (1, 2, 3, 4, 6, 8)           # the labelled waypoint slots' frames (V3_HORIZONS 0.5 / 1 / 1.5 / 2 / 3 / 4 s); pinned to refcv10_wps.SLOT_FRAMES by tests


def drivable_from_objects(objs, layers, p0):
    """The `drv` of one token from the map objects `get_proximal_map_objects` returned: `objs[layer]` -> objects with a `.polygon`; `layers` = the PDM-drivable layers
    (`L.DRIVABLE_LAYERS`, resolved to the devkit's enum). -> (bool [240, 128], number of polygons with holes (handled: PDM's `contains` excludes a hole), number of polygons)."""
    polys, holes = [], 0
    for layer in layers:
        for mo in objs[layer]:
            for ext, hl in L.rings_of(mo.polygon):
                holes += int(len(hl) > 0)
                polys.append((ext, hl))
    return L.drivable_mask(polys, p0), holes, len(polys)


def label_scene(scene) -> dict:
    """-> {"drv": bool [240,128], "frames": [8 x (boxes5 float32, class codes uint8)], "ego_path": [(x, y) per audit slot], "n_holes": int, "dropped": {name: n}}."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.abstract_map import SemanticMapLayer
    i0 = scene.scene_metadata.num_history_frames - 1
    if len(scene.frames) < i0 + 1 + L.N_FRAMES:
        raise ValueError(f"the scene has {len(scene.frames)} frames, {i0 + 1 + L.N_FRAMES} are needed (t0 + {L.N_FRAMES} future frames)")
    f0 = scene.frames[i0]
    p0 = tuple(float(v) for v in f0.ego_status.ego_pose[:3])
    layers = [getattr(SemanticMapLayer, n) for n in L.DRIVABLE_LAYERS]
    objs = scene.map_api.get_proximal_map_objects(point=Point2D(p0[0], p0[1]), radius=float(L.FRAME.covering_radius_m + 1.0), layers=layers)
    drv, holes, _ = drivable_from_objects(objs, layers, p0)
    frames, dropped, ego = [], {}, []
    for k in range(1, L.N_FRAMES + 1):
        fk = scene.frames[i0 + k]
        pk = tuple(float(v) for v in fk.ego_status.ego_pose[:3])
        b5 = L.boxes_to_t0(fk.annotations.boxes, pk, p0)
        names = list(fk.annotations.names)
        keep, codes = [], []
        for j, nm in enumerate(names):
            if str(nm) in L.AGENT_CLASSES:
                keep.append(j)
                codes.append(L.AGENT_CLASSES.index(str(nm)))
            else:
                dropped[str(nm)] = dropped.get(str(nm), 0) + 1
        b5, codes = b5[keep] if len(b5) else b5, np.asarray(codes, np.uint8)
        rel = b5[L.relevant(b5)] if len(b5) else b5
        cls = codes[L.relevant(b5)] if len(b5) else codes
        frames.append((rel, cls))
        ego.append(L.rel_xyh(pk, p0)[:2])
    return {"drv": drv, "frames": frames, "ego_path": ego, "n_holes": holes, "dropped": dropped}


def audit_ego_path(rec: dict) -> dict:
    """The human's own future points, labelled with the trainer's definitions (the oracle): counts of in-grid points, drivable and occupied ones."""
    xy = [rec["ego_path"][k - 1] for k in SLOT_FRAMES_AUDIT]
    bs = [rec["frames"][k - 1][0] for k in SLOT_FRAMES_AUDIT]
    r = L.reference_point_labels(rec["drv"].astype(np.uint8), bs, xy)
    m = r["valid"]
    return {"n": int(m.sum()), "drivable": int(r["drivable"][m].sum()), "occupied": int(r["occupied"][m].sum())}


def _work(job):
    logs_dir, blobs_dir, maps_root, log_name, items = job
    os.environ.setdefault("NUPLAN_MAPS_ROOT", maps_root)
    done, fails = [], []
    t0 = time.process_time()
    try:
        sl = make_loader(logs_dir, blobs_dir, log_name, [t for _, t in items])
    except Exception as e:                                           # noqa: BLE001 -- the whole log is listed, never dropped
        return [], [(c, f"loader: {type(e).__name__}: {e}"[:300]) for c, _ in items], 0.0
    have = set(sl.tokens)
    for cid, tok in items:
        if tok not in have:
            fails.append((cid, "token not in the log"))
            continue
        try:
            rec = label_scene(sl.get_scene_from_token(tok))
            rec["audit"] = audit_ego_path(rec)
            done.append((cid, tok, rec))
        except Exception as e:                                       # noqa: BLE001
            fails.append((cid, f"{type(e).__name__}: {e}"[:300]))
    return done, fails, time.process_time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--token-table", required=True)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--maps-root", required=True, help="NUPLAN_MAPS_ROOT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--now-row", type=int, default=L.DEFAULT_NOW_ROW, help="the trainer's raw row of t0 (v2ep `nt.raw_now_row`): 9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N token-table rows only (a measurement run); 0 = all")
    ap.add_argument("--allow-failures", type=int, default=0)
    a = ap.parse_args(argv)
    rows = load_rows(a.token_table)
    if a.limit:
        rows = rows[: a.limit]
    by_log = defaultdict(list)
    for r in rows:
        by_log[r["log_name"]].append((r["clip_id"], r["token"]))
    jobs = [(a.logs_dir, a.logs_dir, a.maps_root, lg, it) for lg, it in sorted(by_log.items())]
    toks, cids, drvs, boxes, fails, cpu, t0 = [], [], [], [], [], 0.0, time.time()
    holes = np.zeros(1, np.int64)
    aud = {"n": 0, "drivable": 0, "occupied": 0}
    dropped: dict = {}
    if a.workers <= 1:
        results = map(_work, jobs)
    else:
        import multiprocessing as mp
        results = mp.get_context("spawn").Pool(a.workers).imap_unordered(_work, jobs)
    for done, fl, c in results:
        for cid, tok, rec in done:
            toks.append(tok)
            cids.append(cid)
            drvs.append(rec["drv"])
            boxes.append(rec["frames"])
            holes += rec["n_holes"]
            for k in aud:
                aud[k] += rec["audit"][k]
            for nm, n in rec["dropped"].items():
                dropped[nm] = dropped.get(nm, 0) + n
        fails += fl
        cpu += c
    wall = time.time() - t0
    meta = {"now_row": a.now_row, "source": {"token_table": str(a.token_table), "logs_dir": str(a.logs_dir), "n_requested": len(rows)},
            "builder": {"script": "scripts/build_r10_wps_labels.py", "labels": "tanitad/refs/refcv10_wps_labels.py", "drivable": "PDM DAC drivable polygons " + "/".join(L.DRIVABLE_LAYERS) + " at cell centres (" + L.DRV_DEF + ")",
                        "polygons_with_holes_handled": int(holes[0]), "ego_path_audit": aud, "classes_dropped": dropped}}
    info = L.write_store(a.out, toks, cids, drvs, boxes, meta)
    info.update(n_failed=len(fails), cpu_s=round(cpu, 1), wall_s=round(wall, 1), cpu_s_per_token=round(cpu / max(len(toks), 1), 4), bytes_per_token=round(info["bytes"] / max(len(toks), 1), 1),
                ego_path_audit=aud, ego_path_drivable_frac=round(aud["drivable"] / max(aud["n"], 1), 4), ego_path_occupied_frac=round(aud["occupied"] / max(aud["n"], 1), 4),
                polygons_with_holes_handled=int(holes[0]), classes_dropped=dropped)
    Path(str(a.out) + ".build.json").write_text(json.dumps({**info, "failures": fails[:2000]}, indent=1), encoding="utf-8")
    print(json.dumps(info), flush=True)
    if len(fails) > a.allow_failures:
        print(f"[r10-wps-labels] {len(fails)} tokens could not be built (see {a.out}.build.json); allowed {a.allow_failures}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
