#!/usr/bin/env python3
"""trk_run_mc.py -- runs trk_dump_c1.py UNCHANGED (its main()) on a metric cache + props8 dump; only three module constants of the byte-copied trk_dump_c1 are pointed elsewhere:
  T.PROPOSALS -> an adaptor npz {token, proposals = props8}   (trk_dump_c1.main line 115-116 reads those two keys)
  T.TABLE_GLOB -> a mc_label_hc40.py jsonl                    (load_table: rows token, log, tr.dac -- the d0 == table identity check then runs on the new tokens)
  T.MC_ROOTS  -> [the cache root]                             (line 136 reads <root>/<log>/unknown/<token>/metric_cache.pkl)
Output parts: <out>/trk_0of1_part%04d.npz (trk_dump_c1's format, idx = row of the dump) + DONE_0of1 ("n= d0_table_mismatch= wall=").
    trk_run_mc.py --dump <npz token, props8, log> --label-jsonl <rows> --cache-root <root> --out <dir> [--limit N]
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIN = "57516314c2084e56aea2ed79de4420dc2ac289e6e891d52826bab7117f3ea6a3"
if hashlib.sha256((HERE / "trk_dump_c1.py").read_bytes()).hexdigest() != PIN:
    sys.exit("FATAL trk_dump_c1.py is not the G0-TRK-C1-gated byte copy")
sys.path.insert(0, str(HERE))
import trk_dump_c1 as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--label-jsonl", required=True)
ap.add_argument("--cache-root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
z = np.load(a.dump, allow_pickle=False)
adaptor = Path(a.out) / "_adaptor_props.npz"
Path(a.out).mkdir(parents=True, exist_ok=True)
np.savez(adaptor, token=z["token"], proposals=z["props8"])
T.PROPOSALS, T.TABLE_GLOB, T.MC_ROOTS = str(adaptor), [a.label_jsonl], [a.cache_root]
sys.argv = ["trk_dump_c1.py", "--shard", "0/1", "--out", a.out] + (["--limit", str(a.limit)] if a.limit else [])
T.main()
