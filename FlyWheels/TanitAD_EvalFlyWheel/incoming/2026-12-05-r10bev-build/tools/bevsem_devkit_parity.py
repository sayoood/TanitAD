"""R10-BEV fidelity control + cost measurement: our rasteriser vs the NAVSIM devkit's own TransFuser target builder, on REAL tokens.

Run with the NAVSIM venv (devkit + nuplan-devkit + torch importable), CPU only:

    <navsim venv>/python bevsem_devkit_parity.py --logs-dir <openscene logs dir> --maps-root <nuplan maps> --n 40 --out parity.json

For N tokens (evenly spaced over the logs found) it computes
  (1) the devkit's `TransfuserTargetBuilder._compute_bev_semantic_map(annotations, map_api, ego_pose)` (128 x 256, 0.25 m, 32 m radius) and
      OUR `rasterize_scene(spec=NAVSIM_FRAME, query_radius_m=32.0)`: the two must be EQUAL cell for cell (the known-value control);
  (2) OUR builder at PLANNER_FRAME: cpu seconds per token, class histogram, and the zlib-9 payload bytes per token (the label-size estimate);
  (3) a determinism control: the same token twice gives identical bytes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "stack"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "stack" / "scripts"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--maps-root", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", a.maps_root)
    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_features import TransfuserTargetBuilder
    from tanitad.refs import refcv10_bevsem_labels as L
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader

    logs = sorted(Path(a.logs_dir).glob("*.pkl"))
    sf = SceneFilter(num_history_frames=4, num_future_frames=10, has_route=False)
    import inspect
    kw = {k: v for k, v in (("data_path", Path(a.logs_dir)), ("original_sensor_path", Path(a.logs_dir)), ("sensor_blobs_path", Path(a.logs_dir)),
                            ("scene_filter", sf), ("sensor_config", SensorConfig.build_no_sensors()))
          if k in inspect.signature(SceneLoader.__init__).parameters}
    sl = SceneLoader(**kw)
    toks = sl.tokens
    step = max(len(toks) // a.n, 1)
    pick = toks[::step][: a.n]
    cfg = TransfuserConfig()
    # v2.0 builds it from (trajectory_sampling, config); the Thor v1.1 devkit takes (config) only -- bind by signature, never by version
    _tb_params = inspect.signature(TransfuserTargetBuilder.__init__).parameters
    tb = TransfuserTargetBuilder(trajectory_sampling=None, config=cfg) if "trajectory_sampling" in _tb_params else TransfuserTargetBuilder(config=cfg)
    rec_devkit = {"navsim_file": str(Path(inspect.getsourcefile(TransfuserTargetBuilder))), "has_trajectory_sampling_arg": "trajectory_sampling" in _tb_params}
    rec = {"n_tokens_available": len(toks), "n": len(pick), "devkit": rec_devkit, "per_token": []}
    mism, cpu_dev, cpu_mine, sizes, hist = 0, 0.0, 0.0, [], np.zeros(L.N_CLASSES, dtype=np.int64)
    nondet = 0
    for tok in pick:
        sc = sl.get_scene_from_token(tok)
        idx = sc.scene_metadata.num_history_frames - 1
        fr = sc.frames[idx]
        pose = fr.ego_status.ego_pose
        t0 = time.process_time()
        dev = np.asarray(tb._compute_bev_semantic_map(fr.annotations, sc.map_api, StateSE2(*pose))).astype(np.uint8)
        cpu_dev += time.process_time() - t0
        mine_nav = L.rasterize_scene(sc.map_api, (float(pose[0]), float(pose[1]), float(pose[2])), list(fr.annotations.names), fr.annotations.boxes,
                                     L.NAVSIM_FRAME, 32.0)
        eq = bool(np.array_equal(dev, mine_nav))
        mism += 0 if eq else 1
        t0 = time.process_time()
        mine = L.rasterize_scene(sc.map_api, (float(pose[0]), float(pose[1]), float(pose[2])), list(fr.annotations.names), fr.annotations.boxes, L.PLANNER_FRAME)
        cpu_mine += time.process_time() - t0
        again = L.rasterize_scene(sc.map_api, (float(pose[0]), float(pose[1]), float(pose[2])), list(fr.annotations.names), fr.annotations.boxes, L.PLANNER_FRAME)
        nondet += 0 if np.array_equal(mine, again) else 1
        sizes.append(len(zlib.compress(mine.tobytes(), 9)))
        hist += np.bincount(mine.ravel(), minlength=L.N_CLASSES)
        rec["per_token"].append({"token": tok, "devkit_equal": eq, "n_diff_cells": int((dev != mine_nav).sum()), "planner_zlib9_bytes": sizes[-1]})
    rec.update(devkit_mismatch_tokens=mism, nondeterministic_tokens=nondet, devkit_cpu_s_per_token=round(cpu_dev / len(pick), 4),
               ours_planner_cpu_s_per_token=round(cpu_mine / len(pick), 4),
               planner_frame={"shape": list(L.PLANNER_FRAME.shape), "raw_bytes": int(np.prod(L.PLANNER_FRAME.shape))},
               planner_zlib9_bytes={"mean": float(np.mean(sizes)), "p95": float(np.percentile(sizes, 95)), "max": int(max(sizes))},
               planner_class_share={nm: float(hist[i] / hist.sum()) for i, nm in enumerate(L.CLASS_NAMES)})
    Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "per_token"}), flush=True)
    return 0 if mism == 0 and nondet == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
