"""refcv10 S3 / WP4 / L8-C -- the OFFLINE builder of the strategic label store (`tanitad.r10_str/1`, see tanitad/refs/refcv10_str.py).

    python build_r10_str_labels.py --token-table <token_table_nt.json> --logs-dir <openscene navsim_logs/trainval|test> --out <store.zip> [--workers N] [--limit N] [--now-row 9]

One record per NAVSIM token: the ego's position at T_s = 10 s (20 frames of the 2 Hz OpenScene log after t0) in the t0 ego frame, in metres. A token whose log ends before T_s is written MASKED
(`log_ok` = 0), never dropped and never extrapolated. The token table is the trainer's own `token_table_nt.json` (`{"rows": [{token, clip_id, log_name, ...}]}`), so the store is keyed by the
SAME clip ids the trainer joins on. DETERMINISTIC (sorted rows, a fixed-timestamp zip): the same inputs give the same bytes, and its md5 is what the launch binds.

Needs NAVSIM (`SceneLoader`) on Thor's `navsim-cpu` venv or the dev box's `navsim-crun` venv; NO map (nuplan-devkit is not needed: the label is the log's own poses). CPU only. Does not import torch itself (the package `tanitad.refs.__init__` does).
The loader depth is 20 future frames, NOT `build_r10_wps_labels.make_loader`'s 10: a devkit scene filter DROPS a token without that many frames, so a second pass reloads exactly the dropped
tokens with 1 future frame and masks them (UNVERIFIED against Thor's v1.1 SceneFilter, see the MM questions in refcv10_str.py; the dry run in tests/test_r10_str.py is on a synthetic log).
Failures are never silent: a token that cannot be built is listed in `<out>.build.json` and the run exits non-zero unless `--allow-failures N` covers them.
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

from tanitad.refs import refcv10_str as S  # noqa: E402

NUM_HISTORY = 4          # NAVSIM's scene filter; the token is the frame at index NUM_HISTORY - 1


def load_rows(path) -> list:
    """The trainer's token table -> [{clip_id, token, log_name}] (a clip id twice is a refusal)."""
    with open(str(path), encoding="utf-8") as f:
        d = json.load(f)
    rows = d["rows"] if isinstance(d, dict) else d
    out, seen = [], set()
    for r in rows:
        cid, tok = str(r["clip_id"]), str(r["token"])
        if cid in seen:
            raise SystemExit(f"[r10-str-labels] token table {path!r}: clip_id {cid} twice")
        seen.add(cid)
        out.append({"clip_id": cid, "token": tok, "log_name": str(r["log_name"])})
    return out


def make_loader(logs_dir: str, blobs_dir: str, log_name: str, tokens: list, num_future: int = S.K_FUT):
    """A SceneLoader over ONE log restricted to `tokens`, no sensors, `num_future` future frames, a scene at EVERY frame (frame_interval 1). Passes only the kwargs the devkit accepts."""
    from navsim.common.dataclasses import SceneFilter, SensorConfig
    from navsim.common.dataloader import SceneLoader
    sf_kw = {"num_history_frames": NUM_HISTORY, "num_future_frames": int(num_future), "frame_interval": 1, "has_route": False, "log_names": [log_name], "tokens": list(tokens)}
    sf_sig = inspect.signature(SceneFilter).parameters
    if "frame_interval" not in sf_sig:
        raise SystemExit("[r10-str-labels] this devkit's SceneFilter has no frame_interval: scenes would start only every num_frames frames and most trainer tokens would be missing")
    sf = SceneFilter(**{k: v for k, v in sf_kw.items() if k in sf_sig})
    sl_sig = inspect.signature(SceneLoader.__init__).parameters
    kw = {}
    for name, val in (("data_path", Path(logs_dir)), ("original_sensor_path", Path(blobs_dir)), ("sensor_blobs_path", Path(blobs_dir)),
                      ("scene_filter", sf), ("sensor_config", SensorConfig.build_no_sensors())):
        if name in sl_sig:
            kw[name] = val
    return SceneLoader(**kw)


def label_scene(scene) -> dict:
    """-> {"xy": (x, y) at t0 + T_s in the t0 ego frame ((0, 0) when masked), "log_ok": bool, "n_frames": frames after t0 the scene holds}. Reads only `scene.scene_metadata.num_history_frames`
    and each frame's `ego_status.ego_pose` (x, y, heading) [+ `timestamp`, microseconds, when present]."""
    i0 = scene.scene_metadata.num_history_frames - 1
    frames = scene.frames
    poses = [tuple(float(v) for v in f.ego_status.ego_pose[:3]) for f in frames]
    ts = None
    if all(getattr(f, "timestamp", None) is not None for f in frames):
        ts = [float(f.timestamp) for f in frames]
    xy, ok = S.label_from_poses(poses, i0, ts)
    return {"xy": xy, "log_ok": bool(ok), "n_frames": max(len(frames) - i0 - 1, 0)}


def _work(job, loader_factory=None):
    """One log. `loader_factory(logs_dir, blobs_dir, log_name, tokens, num_future)` is injectable (the dry run); default = the NAVSIM loader."""
    logs_dir, blobs_dir, log_name, items = job
    mk = loader_factory or make_loader
    done, fails = [], []
    t0 = time.process_time()
    toks = [t for _, t in items]
    try:
        sl = mk(logs_dir, blobs_dir, log_name, toks, S.K_FUT)
    except Exception as e:                                           # noqa: BLE001 -- the whole log is listed, never dropped
        return [], [(c, f"loader: {type(e).__name__}: {e}"[:300]) for c, _ in items], 0.0
    have = set(sl.tokens)
    short = [(c, t) for c, t in items if t not in have]
    sl_short = None
    if short:
        try:
            sl_short = mk(logs_dir, blobs_dir, log_name, [t for _, t in short], 1)
        except Exception as e:                                       # noqa: BLE001
            fails += [(c, f"short loader: {type(e).__name__}: {e}"[:300]) for c, _ in short]
    for cid, tok in items:
        loader = sl if tok in have else sl_short
        if loader is None or tok not in set(loader.tokens):
            if not any(f[0] == cid for f in fails):
                fails.append((cid, "token not in the log"))
            continue
        try:
            rec = label_scene(loader.get_scene_from_token(tok))
            rec["masked_by_short_log"] = tok not in have
            done.append((cid, tok, rec))
        except Exception as e:                                       # noqa: BLE001
            fails.append((cid, f"{type(e).__name__}: {e}"[:300]))
    return done, fails, time.process_time() - t0


def build(rows, logs_dir, out, now_row=S.DEFAULT_NOW_ROW, workers=1, allow_failures=0, loader_factory=None, token_table="") -> tuple[dict, int]:
    """Build and write the store. -> (info, exit code). `workers` > 1 uses a spawn pool (the default loader only: an injected factory runs in-process)."""
    by_log = defaultdict(list)
    for r in rows:
        by_log[r["log_name"]].append((r["clip_id"], r["token"]))
    jobs = [(logs_dir, logs_dir, lg, it) for lg, it in sorted(by_log.items())]
    toks, cids, xys, oks, fails, cpu, t0, short = [], [], [], [], [], 0.0, time.time(), 0
    if workers <= 1 or loader_factory is not None:
        results = (_work(j, loader_factory) for j in jobs)
    else:
        import multiprocessing as mp
        results = mp.get_context("spawn").Pool(workers).imap_unordered(_work, jobs)
    for done, fl, c in results:
        for cid, tok, rec in done:
            toks.append(tok)
            cids.append(cid)
            xys.append(rec["xy"])
            oks.append(rec["log_ok"])
            short += int(rec["masked_by_short_log"])
        fails += fl
        cpu += c
    wall = time.time() - t0
    meta = {"now_row": now_row, "source": {"token_table": str(token_table), "logs_dir": str(logs_dir), "n_requested": len(rows)},
            "builder": {"script": "scripts/build_r10_str_labels.py", "labels": "tanitad/refs/refcv10_str.py", "target": f"ego position at t0 + {S.T_S} s ({S.K_FUT} frames x {S.DT_FRAME_S} s), t0 ego frame",
                        "masked_by_short_log": short}}
    info = S.write_store(out, toks, cids, xys, oks, meta)
    info.update(n_failed=len(fails), n_masked=len(toks) - info["n_ok"], masked_by_short_log=short, cpu_s=round(cpu, 1), wall_s=round(wall, 1))
    Path(str(out) + ".build.json").write_text(json.dumps({**info, "failures": fails[:2000]}, indent=1), encoding="utf-8")
    code = 0
    if len(fails) > allow_failures:
        print(f"[r10-str-labels] {len(fails)} tokens could not be built (see {out}.build.json); allowed {allow_failures}", file=sys.stderr)
        code = 2
    return info, code


def main(argv=None, loader_factory=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--token-table", required=True)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--now-row", type=int, default=S.DEFAULT_NOW_ROW, help="the trainer's raw row of t0 (v2ep `nt.raw_now_row`): 9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N token-table rows only (a measurement run); 0 = all")
    ap.add_argument("--allow-failures", type=int, default=0)
    a = ap.parse_args(argv)
    rows = load_rows(a.token_table)
    if a.limit:
        rows = rows[: a.limit]
    info, code = build(rows, a.logs_dir, a.out, a.now_row, a.workers, a.allow_failures, loader_factory, a.token_table)
    print(json.dumps(info), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
