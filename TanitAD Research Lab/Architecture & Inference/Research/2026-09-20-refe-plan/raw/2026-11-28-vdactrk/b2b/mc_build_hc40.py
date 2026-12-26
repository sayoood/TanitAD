#!/usr/bin/env python3
"""mc_build_hc40.py -- B2b: NAVSIM metric cache for given (log, token) pairs with NAVSIM's OWN caching code, UNCHANGED, the settings of the banked navtest cache.

Calls `navsim.planning.metric_caching.caching.cache_scenarios` (caching.py:27-112) as run_metric_caching.py does (caching.py:115-): Scene.from_scene_dict_list(num_history/future from the
scene_filter) -> NavSimScenario(scene, map_root=$NUPLAN_MAPS_ROOT, map_version="nuplan-maps-v1.0") (caching.py:47-56, map version hard-coded there) -> MetricCacheProcessor(force_feature_computation
=False).compute_metric_cache.  No nuPlan DB is read.  The cfg is the banked navtest run's OWN resolved hydra config (below) with only log_names / tokens / navsim_log_path / cache_path replaced:
  F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest/metadata/code/hydra/overrides.yaml = [train_test_split=navtest, cache.cache_path=..., worker=sequential]
  .../hydra/config.yaml : scene_filter num_history_frames 4, num_future_frames 10, frame_interval 1, has_route true, max_scenes null; cache.force_feature_computation false.
  (navtest.yaml = navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml, same values.)
Layout written: <cache-root>/<log>/unknown/<token>/metric_cache.pkl (lzma pickle) -- exactly what trk_dump_c1.py (line 136) and transp_score.load_cache_parts read.

    mc_build_hc40.py --meta-dir <dir with <log>.pkl> --pairs <npz token,log | json {token: log}> --cache-root <dir> [--log <one log>] [--hc40-only | --gate-mode] [--num-history N]
--hc40-only (default): REFUSES any log not in HC40.txt (and checks HC40.sha256).  --gate-mode: navtest identity gate (G0-MC), no HC40 restriction.
--num-history N: DELIBERATE-REGRESSION knob (G0-MC arm c2); default = the banked 4.
NAVSIM venv, CPU, env NUPLAN_MAPS_ROOT (default F:/Archive/devbox-C/navsim/data/maps = the devbox navsim env's maps) and PYTHONPATH=<navsim 3e8291b>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BANKED_CFG = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest/metadata/code/hydra/config.yaml"
MAPS_DEFAULT = "F:/Archive/devbox-C/navsim/data/maps"
HC40_LIST = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
HC40_SHA = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.sha256"


def read_hc40():
    want = [x.strip() for x in open(HC40_LIST, encoding="utf-8") if x.strip()]
    got = hashlib.sha256(open(HC40_LIST, "rb").read()).hexdigest()
    if got != open(HC40_SHA, encoding="utf-8").read().split()[0]:
        raise SystemExit("REFUSED: HC40.txt sha256 differs from HC40.sha256")
    if len(want) != 40 or len(set(want)) != 40:
        raise SystemExit("REFUSED: HC40 list is not 40 distinct logs")
    return want


def load_pairs(p):
    if p.endswith(".json"):
        m = json.load(open(p, encoding="utf-8"))
        return {str(t): str(l) for t, l in m.items()}
    z = np.load(p, allow_pickle=False)
    return {str(t): str(l) for t, l in zip(z["token"], z["log"])}


def make_cfg(meta_dir, cache_root, log, tokens, num_history=None):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(BANKED_CFG)
    sf = cfg.train_test_split.scene_filter
    sf.log_names = [log]
    sf.tokens = list(tokens)
    if num_history is not None:
        sf.num_history_frames = int(num_history)
    cfg.navsim_log_path = str(meta_dir)
    cfg.cache.cache_path = str(cache_root)
    cfg.cache.force_feature_computation = False
    return cfg


def build_log(meta_dir, cache_root, log, tokens, num_history=None):
    from navsim.planning.metric_caching.caching import cache_scenarios      # NAVSIM's own, unchanged
    cfg = make_cfg(meta_dir, cache_root, log, tokens, num_history)
    res = cache_scenarios([{"log_file": log, "tokens": list(tokens), "cfg": cfg}])
    return res[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--gate-mode", action="store_true")
    ap.add_argument("--num-history", type=int, default=None)
    a = ap.parse_args()
    os.environ.setdefault("NUPLAN_MAPS_ROOT", MAPS_DEFAULT)
    pairs = load_pairs(a.pairs)
    by = {}
    for t, l in pairs.items():
        by.setdefault(l, []).append(t)
    if a.log:
        by = {a.log: by[a.log]}
    if not a.gate_mode:
        extra = sorted(set(by) - set(read_hc40()))
        if extra:
            raise SystemExit(f"REFUSED: logs not in HC40.txt: {extra[:3]} (+{max(0, len(extra) - 3)})")
    root = Path(a.cache_root)
    root.mkdir(parents=True, exist_ok=True)
    tot_ok = tot_fail = 0
    for lg, toks in by.items():
        pk = Path(a.meta_dir) / f"{lg}.pkl"
        if not pk.is_file():
            raise SystemExit(f"FATAL no metadata pickle for {lg} at {pk}")
        t0 = time.time()
        r = build_log(a.meta_dir, root, lg, toks, a.num_history)
        have = [t for t in toks if (root / lg / "unknown" / t / "metric_cache.pkl").is_file()]
        tot_ok += len(have)
        tot_fail += len(toks) - len(have)
        print(f"ZZMC {lg} asked {len(toks)} cached {len(have)} failures {r.failures} {time.time() - t0:.0f}s", flush=True)
        (root / f"{lg}.mc_report.json").write_text(json.dumps({"log": lg, "asked": len(toks), "cached": len(have), "missing": [t for t in toks if t not in have], "failures": r.failures}))
    print(f"ZZMC_TOTAL cached {tot_ok} missing {tot_fail}", flush=True)
    return 0 if tot_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
