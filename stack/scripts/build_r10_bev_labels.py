"""refcv10 R10-BEV -- the OFFLINE builder of the NAVSIM BEV-semantic label store.

    python build_r10_bev_labels.py --token-table <token_table_nt.json> --logs-dir <openscene navsim_logs/trainval> \
        --maps-root <nuplan maps> --out <store.npz> [--workers N] [--limit N] [--frame planner|navsim] [--now-row 9]

One uint8 map per NAVSIM token, built from the nuPlan map plus the t0 annotations by `refcv10_bevsem_labels.rasterize_scene`
(TransFuser's builder, same classes, same orientation, in the planner's BEV frame by default). The token table is the trainer's own
`token_table_nt.json` (`{"rows": [{token, clip_id, log_name, ...}]}`), so the store is keyed by the SAME clip ids the trainer joins on.

Runs where a NAVSIM build + nuplan-devkit import (the Thor `navsim-cpu` venv, or the dev-box `navsim-crun` venv). CPU only. Never imports torch.
The NAVSIM API is read by signature (`SceneLoader` differs between the v1.1 and v2 devkits: UNVERIFIED on Thor's v1.1, MEASURED on the dev-box v2.0).

Failures are never silent: a token that cannot be built is listed in `<out>.build.json` (`failures`) and the run exits non-zero unless
`--allow-failures N` covers them. Memory: each worker holds the nuPlan maps it touches (a few hundred MB per map, UNMEASURED here): size `--workers` to RAM.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tanitad.refs import refcv10_bevsem_labels as L  # noqa: E402

FRAMES = {"planner": L.PLANNER_FRAME, "navsim": L.NAVSIM_FRAME}
NUM_HISTORY = 4          # NAVSIM's scene filter; the token is the frame at index NUM_HISTORY - 1


def load_rows(path) -> list:
    with open(str(path), encoding="utf-8") as f:
        d = json.load(f)
    rows = d["rows"] if isinstance(d, dict) else d
    out, seen = [], set()
    for r in rows:
        cid, tok = str(r["clip_id"]), str(r["token"])
        if cid in seen:
            raise SystemExit(f"[r10-bev-labels] token table {path!r}: clip_id {cid} twice")
        seen.add(cid)
        out.append({"clip_id": cid, "token": tok, "log_name": str(r["log_name"])})
    return out


def make_loader(logs_dir: str, blobs_dir: str, log_name: str, tokens: list):
    """A SceneLoader over ONE log restricted to `tokens`, with no sensors. Passes only the kwargs the installed devkit accepts."""
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    # frame_interval=1: a scene at EVERY frame. NAVSIM defaults it to num_frames (14), which silently drops every token whose t0 is not
    # at a 14-frame window start (MEASURED 2026-12-06 on the navtrain token table: 16 of 200 built; with 1: 200 of 200, the 16 bit-identical).
    sf_kw = {"num_history_frames": NUM_HISTORY, "num_future_frames": 10, "frame_interval": 1, "has_route": False, "log_names": [log_name],
             "tokens": list(tokens)}
    sf_sig = inspect.signature(SceneFilter).parameters
    if "frame_interval" not in sf_sig:
        raise SystemExit("[r10-labels] this devkit's SceneFilter has no frame_interval: scenes would start only every num_frames frames "
                         "and most trainer tokens would be missing")
    sf = SceneFilter(**{k: v for k, v in sf_kw.items() if k in sf_sig})
    sl_sig = inspect.signature(SceneLoader.__init__).parameters
    kw = {}
    for name, val in (("data_path", Path(logs_dir)), ("original_sensor_path", Path(blobs_dir)), ("sensor_blobs_path", Path(blobs_dir)),
                      ("scene_filter", sf), ("sensor_config", SensorConfig.build_no_sensors())):
        if name in sl_sig:
            kw[name] = val
    return SceneLoader(**kw)


def label_scene(scene, spec: L.FrameSpec, query_radius_m=None):
    """-> (uint8 map, now_row_index_in_scene). The t0 frame is `num_history_frames - 1` (devkit `compute_targets`)."""
    idx = scene.scene_metadata.num_history_frames - 1
    fr = scene.frames[idx]
    pose = fr.ego_status.ego_pose
    return L.rasterize_scene(scene.map_api, (float(pose[0]), float(pose[1]), float(pose[2])), list(fr.annotations.names), fr.annotations.boxes,
                             spec, query_radius_m), idx


def _work(job):
    """One log: [(clip_id, token)] -> ([(clip_id, array)], [(clip_id, reason)], cpu_s). Runs in a worker process."""
    logs_dir, blobs_dir, maps_root, log_name, items, frame, qrad = job
    os.environ.setdefault("NUPLAN_MAPS_ROOT", maps_root)
    spec = FRAMES[frame]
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
            arr, _idx = label_scene(sl.get_scene_from_token(tok), spec, qrad)
            done.append((cid, arr))
        except Exception as e:                                       # noqa: BLE001
            fails.append((cid, f"{type(e).__name__}: {e}"[:300]))
    return done, fails, time.process_time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--token-table", required=True)
    ap.add_argument("--logs-dir", required=True, help="the OpenScene log folder holding <log_name>.pkl")
    ap.add_argument("--sensor-blobs", default=None, help="not read (no sensors); defaults to --logs-dir")
    ap.add_argument("--maps-root", required=True, help="NUPLAN_MAPS_ROOT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", choices=sorted(FRAMES), default="planner")
    ap.add_argument("--now-row", type=int, default=9, help="the trainer's raw row of t0 (v2ep `nt.raw_now_row`, INTERFACE.md): 9")
    ap.add_argument("--query-radius-m", type=float, default=None, help="map query radius; default = the circle covering the frame")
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
    jobs = [(a.logs_dir, a.sensor_blobs or a.logs_dir, a.maps_root, lg, it, a.frame, a.query_radius_m) for lg, it in sorted(by_log.items())]
    spec = FRAMES[a.frame]
    writer = L.StoreWriter(spec, a.now_row, meta={
        "source": {"token_table": str(a.token_table), "logs_dir": str(a.logs_dir), "n_requested": len(rows)},
        "builder": {"script": "scripts/build_r10_bev_labels.py", "rasteriser": "tanitad/refs/refcv10_bevsem_labels.py",
                    "devkit_reference": "navsim/agents/transfuser/transfuser_features.py TransfuserTargetBuilder._compute_bev_semantic_map",
                    "query_radius_m": a.query_radius_m if a.query_radius_m is not None else spec.covering_radius_m + 1.0}})
    fails, cpu, t0 = [], 0.0, time.time()
    if a.workers <= 1:
        results = map(_work, jobs)
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(_work, jobs)
    for done, fl, c in results:
        for cid, arr in done:
            writer.add(cid, a.now_row, arr)
        fails += fl
        cpu += c
    wall = time.time() - t0
    info = writer.write(a.out)
    info.update(n_built=len(writer), n_failed=len(fails), cpu_s=round(cpu, 1), wall_s=round(wall, 1),
                cpu_s_per_token=round(cpu / max(len(writer), 1), 4), bytes_per_token=round(info["payload_bytes"] / max(len(writer), 1), 1))
    side = Path(str(a.out) + ".build.json")
    side.write_text(json.dumps({**info, "failures": fails[:2000]}, indent=1), encoding="utf-8")
    print(json.dumps(info), flush=True)
    if len(fails) > a.allow_failures:
        print(f"[r10-bev-labels] ⛔ {len(fails)} tokens could not be built (see {side}); allowed {a.allow_failures}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
