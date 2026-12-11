#!/usr/bin/env python3
"""r9_pr_v1_train_inputs.py -- the inputs of the V1 train300 roll (Thor side, runs under /home/nvidia/venvs/tanitad-train/bin/python).  NEW (V1 kit, 2026-12-05).

The roll reads TRAIN clips through the eval machinery exactly as refcv8's `roll_seed_r8_train.py` did: the loader's remap overrides point `--eval-cache`, `--eval-labels`,
`--speed-max-sidecar-v6-eval`, `--r8-v9-labels-eval` at their TRAIN counterparts, and the run's `--r8-v9-eval-md5` is set to the train release's md5.  This file builds those three inputs:

  windows  ids file + train cache dir -> windows json {clip_id: [ws ...]}: ws = 7, 12, ... <= N - 24 (t % 5 == 0, ws = t + W - 1, W = 8).  The dataset index admits only ws <= N - 24 (MEASURED on the 300 train clips: every window at N-22 / N-23 was refused, none at N-24;
           the banked eval139 grid also never exceeds N-24, but its first ws varies 7..11 per clip, so it is NOT this rule; train starts at ws 7 = t 0).  N is the clip's pose count, read with torch.load(mmap=True) (no 85 MB JPEG buffer is read).  The windows file holds RAW ids: it stays on Thor, never lands.
  remap    the E3 read's remap (REFCV8 eval remap, Thor) + the four train overrides -> a remap json.  Every file it names must exist (REFUSED otherwise); the v9 train file's md5 is checked.
  config   E3's config.json -> a copy with `--r8-v9-eval-md5` replaced by the train md5 (the ONLY edit; the diff is printed).  The checkpoint's own config.json is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TRAIN_V9_MD5 = "83e30bd3791f0767707eade5f4671759"                 # == E3's --r8-v9-md5 (the train release); MEASURED on Thor 2026-12-05 (md5sum of release_train4572/v9_labels_train.npz)
TRAIN_OVERRIDES = {
    "--eval-cache": "/home/nvidia/data/refcv8-b1-416x1024-train-4572",
    "--eval-labels": "/home/nvidia/data/v8labels/labels/s2_labels_v8_train.jsonl.gz",
    "--speed-max-sidecar-v6-eval": "/home/nvidia/data/refcv6_speed_max_v8_train.jsonl",
    "--r8-v9-labels-eval": "/home/nvidia/refcv8_v9labels/release_train4572/v9_labels_train.npz",
}
W_OBS, STRIDE, FIRST_WS, TAIL = 8, 5, 7, 24   # TAIL 24 (was 22): MEASURED 2026-12-06 on Thor, 20 of train300's windows at ws = N-22 / N-23 were not in the dataset index (r7_roll.py:420); the index is t < N - W - 22 => ws <= N - 24


def _fail(msg):
    print(f"[v1-train-inputs] REFUSING: {msg}", file=sys.stderr)
    raise SystemExit(4)


def ws_list(n_poses: int, stride: int = STRIDE) -> list:
    return list(range(FIRST_WS, n_poses - TAIL + 1, stride))


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def build_windows(ids, cache_dir, n_poses_of=None) -> dict:
    if n_poses_of is None:
        import torch

        def n_poses_of(p):
            return int(torch.load(p, map_location="cpu", weights_only=False, mmap=True)["poses"].shape[0])
    out = {}
    for cid in ids:
        p = Path(cache_dir) / f"{cid}.v2ep.pt"
        if not p.exists():
            _fail(f"{p} is missing")
        out[cid] = ws_list(n_poses_of(str(p)))
    return out


def build_remap(base_remap: dict, overrides: dict = None, check_files: bool = True, md5=None) -> dict:
    ov = dict(overrides or TRAIN_OVERRIDES)
    if any("eval139" in str(v) or v.endswith("_eval.jsonl.gz") for v in ov.values()):
        _fail("an override names an EVAL file")
    if check_files:
        for k, v in ov.items():
            if not Path(v).exists():
                _fail(f"{k}: {v} does not exist")
        if md5 is not False and md5_file(ov["--r8-v9-labels-eval"]) != TRAIN_V9_MD5:
            _fail("the train v9 labels file does not hash to the train release md5")
    return {**base_remap, **ov}


def patch_config(cfg: dict, md5: str = TRAIN_V9_MD5) -> tuple:
    """Replace the value after `--r8-v9-eval-md5` in every argv list of the config (top-level 'argv' and 'argv_effective'); returns (new_cfg, list of (key, old, new))."""
    import copy
    new, diffs = copy.deepcopy(cfg), []
    for key in ("argv", "argv_effective"):
        a = new.get(key)
        if isinstance(a, list) and "--r8-v9-eval-md5" in a:
            i = a.index("--r8-v9-eval-md5")
            diffs.append((key, a[i + 1], md5))
            a[i + 1] = md5
    if not diffs:
        _fail("the config carries no --r8-v9-eval-md5 in argv / argv_effective")
    return new, diffs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("windows")
    p.add_argument("--ids", required=True), p.add_argument("--cache", required=True), p.add_argument("--out", required=True)
    p = sp.add_parser("remap")
    p.add_argument("--base", required=True), p.add_argument("--out", required=True)
    p = sp.add_parser("config")
    p.add_argument("--src", required=True), p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "windows":
        ids = [ln.strip() for ln in Path(a.ids).read_text(encoding="utf-8").splitlines() if ln.strip()]
        w = build_windows(ids, a.cache)
        Path(a.out).write_text(json.dumps(w), encoding="utf-8")
        print(f"[v1-train-inputs] windows: {len(w)} clips, {sum(len(v) for v in w.values())} windows -> {a.out}")
    elif a.cmd == "remap":
        r = build_remap(json.loads(Path(a.base).read_text(encoding="utf-8")))
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        print(f"[v1-train-inputs] remap -> {a.out}")
    else:
        new, diffs = patch_config(json.loads(Path(a.src).read_text(encoding="utf-8")))
        Path(a.out).write_text(json.dumps(new), encoding="utf-8")
        for d in diffs:
            print(f"[v1-train-inputs] config {d[0]}: --r8-v9-eval-md5 {d[1]} -> {d[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
