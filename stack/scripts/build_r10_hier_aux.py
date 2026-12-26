"""Builds the R10-F aux file (`tanitad.r10_hier_aux/1`) that `build_r10_hier_const.py --aux` consumes (R10S3-HIER-AUX, WP16).

One row per row of the v9 release, in the release's own row order. The six keys (`build_r10_hier_const.AUX_KEYS`):
  gt_lat3 / gt_lon6   int64 [N]    the GT plan's tags (-1 = none)                 `r8_before_forward`'s prep["gt_lat3"] / ["gt_lon6"]
  cons_lat_t / cons_lon_t float32 [N, 2]  the normalised constraint targets, NaN where the trainer's validity mask (prep["lat_v"] / ["lon_v"], stored as cons_*_v) is False
                                         prep["lat_t"] / ["lon_t"]
  goal2s_xy / goal2s_valid  float32 [N, 2] / bool [N]   the GT goal at the 2 s tau (`goal_tac[:, tau_slot_2s, :2]`, `goal_tac_valid`)
Nothing is re-implemented: the window fields come out of the trainer's OWN `V3Dataset.__getitem__` (over episodes whose frames are a shape-only shim, so no image
is read or decoded: ONLY `poses` and `actions`, which the v2 manifest holds resident), the tags / targets out of the trainer's OWN
`refcv8_train.r8_before_forward` (called as the trainer calls it, `refc_v3_train.py:6260-6263`), the index out of the trainer's own `restrict_window_starts`, and the
release row out of the trainer's own join (`V3Dataset.enable_r8_v9` -> `R8LabelJoin.row` -> `v9_labels.row_for_now`: key (sid, k = t + w - 1 + raw_offset), the trainer's
now_s checked against the release clock to 1e-6 s). A release row that no trained window maps to carries the sentinel (-1 / NaN / valid False): the builder skips those.

Usage (Thor, training venv):
  python build_r10_hier_aux.py --out aux.npz --v9-release v9_labels_nt_train.npz --v9-md5 MD5 --v2-cache DIR [DIR ..] --clip-clock-sidecar clip_clock_nt.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

SCHEMA = "tanitad.r10_hier_aux/1"
BUILDER = "scripts/build_r10_hier_aux.py"
AUX_KEYS = ("gt_lat3", "gt_lon6", "goal2s_xy", "goal2s_valid", "cons_lat_t", "cons_lon_t")
EXTRA_KEYS = ("row_window", "row_sid", "row_k", "cons_lat_v", "cons_lon_v")
CHUNK = 2048


class _PoseOnlyFrames:
    """Shape-only stand-in for `LazyV2Episode.frames`: the same `.shape`, and a slice returns a zero tensor of the right row / channel count with a 1 x 1 raster, so the
    dataset's window code runs unchanged and NO image is read. Everything the aux needs lives in `poses` / `actions`."""

    def __init__(self, shape):
        self.shape = torch.Size(tuple(int(s) for s in shape))

    def __getitem__(self, idx):
        t = int(self.shape[0])
        if isinstance(idx, slice):
            a, b, step = idx.indices(t)
            if step != 1:
                raise ValueError("pose-only frames: contiguous slices only")
            return torch.zeros((max(b - a, 0), int(self.shape[1]), 1, 1), dtype=torch.uint8)
        i = int(idx)
        return torch.zeros((int(self.shape[1]), 1, 1), dtype=torch.uint8)


def pose_only(ep):
    """An episode with the trainer's attribute surface and no pixels."""
    return types.SimpleNamespace(frames=_PoseOnlyFrames(ep.frames.shape), actions=ep.actions, poses=ep.poses,
                                 episode_id=ep.episode_id, maneuvers=None)


def _blob_sha1(p) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _stub_model(T):
    """What `r8_before_forward` reads on its EVAL path with an empty batch: `cfg.refcv8`, `cfg.core.trajectory.horizons`, `training`, and the decoder's `r8_gen`. The tags and
    constraint targets do not depend on the model or on any random draw (the training-only branch that calls `set_r8_teacher` is skipped by `training=False`)."""
    cfg = T.v3.refc_v3_hier_config()
    hz = tuple(int(h) for h in cfg.core.trajectory.horizons)
    if hz != tuple(T.v3.V3_HORIZONS):
        raise SystemExit(f"[r10-hier-aux] trajectory.horizons {hz} != V3_HORIZONS {tuple(T.v3.V3_HORIZONS)}")
    return types.SimpleNamespace(cfg=cfg, training=False, core=types.SimpleNamespace(
        decoder=types.SimpleNamespace(r8_gen=T.r8c.R8Generator(0))))


def sentinel_arrays(n: int) -> dict:
    return {"gt_lat3": np.full(n, -1, np.int64), "gt_lon6": np.full(n, -1, np.int64),
            "goal2s_xy": np.full((n, 2), np.nan, np.float32), "goal2s_valid": np.zeros(n, bool),
            "cons_lat_t": np.full((n, 2), np.nan, np.float32), "cons_lon_t": np.full((n, 2), np.nan, np.float32),
            "cons_lat_v": np.zeros((n, 2), bool), "cons_lon_v": np.zeros((n, 2), bool)}


def window_prep(T, stub, items) -> dict:
    """The trainer's own call (`refc_v3_train.py:6260-6263`) on a list of dataset items -> numpy blocks."""
    dev = "cpu"
    pose_last = torch.stack([it["pose_last"] for it in items])
    fut_ext = torch.stack([it["future_poses_ext"] for it in items])
    fut_valid = torch.stack([it["future_valid_ext"] for it in items])
    hz = stub.cfg.core.trajectory.horizons
    tt = T.refb_labels.waypoint_targets(pose_last, fut_ext, hz)
    svv = torch.stack([fut_valid[:, h - 1] for h in hz], dim=1)
    v0 = pose_last[:, 3]
    prep = T.r8train.r8_before_forward(stub, {}, dev, tt, svv, pose_last, fut_ext, fut_valid, v0)
    slot = list(T.v3.GOAL_TAU_STEPS).index(20)                       # `RefCV3Model._tau_slot_2s`: the 2 s tau
    goal = torch.stack([it["goal_tac"] for it in items])
    gv = torch.stack([it["goal_tac_valid"] for it in items])
    lat_t, lon_t = prep["lat_t"].cpu().numpy().astype(np.float32), prep["lon_t"].cpu().numpy().astype(np.float32)
    lat_v, lon_v = prep["lat_v"].cpu().numpy().astype(bool), prep["lon_v"].cpu().numpy().astype(bool)
    # the builder's contract is "NaN = undefined"; the trainer keeps a VALIDITY MASK beside the value (the heads' loss masks by it), so an invalid entry is stored as NaN and the
    # mask is stored too (`cons_*_v`): the raw trainer value is never lost and a defined value is stored bit for bit.
    return {"gt_lat3": prep["gt_lat3"].cpu().numpy().astype(np.int64), "gt_lon6": prep["gt_lon6"].cpu().numpy().astype(np.int64),
            "cons_lat_t": np.where(lat_v, lat_t, np.float32("nan")).astype(np.float32), "cons_lon_t": np.where(lon_v, lon_t, np.float32("nan")).astype(np.float32),
            "cons_lat_v": lat_v, "cons_lon_v": lon_v,
            "goal2s_xy": goal[:, slot, :2].cpu().numpy().astype(np.float32), "goal2s_valid": gv[:, slot].cpu().numpy().astype(bool)}


def compute_aux(eps, release, *, window: int = 8, max_horizon: int = 20, window_starts: str = "first", clip_clock_sidecar=None,
                limit: int | None = None, log=print, T=None) -> tuple[dict, dict]:
    """(arrays, meta). `eps` are provider episodes (`.frames.shape`, `.poses`, `.actions`, `.episode_id`); only poses / actions are read."""
    if T is None:
        import refc_v3_train as T                                        # noqa: N812
    from tanitad.train import refcv8_train as r8train
    if limit:
        eps = list(eps)[:int(limit)]
    ds = T.V3Dataset([pose_only(e) for e in eps], window=int(window), max_horizon=int(max_horizon), channels=None)
    ws = T.restrict_window_starts(ds, window_starts)
    clk = ds.enable_clip_clock(clip_clock_sidecar)
    if getattr(ds, "pose_sync", None) is not None:
        raise SystemExit("[r10-hier-aux] a pose-sync dataset is not supported (the NT profiles drop --pose-sync-sidecar)")
    join = r8train.R8LabelJoin(release)
    census = ds.enable_r8_v9(join, targets=False)
    rows = np.asarray(census["rows"], dtype=np.int64)                    # window i -> release row; the trainer's own refusing lookup
    ds.r8_join = None                                                    # the join is used for its ROW MAP only: items must not read the release's nav / rc fields
    ds.r8_v9_targets = False
    n_rel = int(release.n_rows)
    if len(np.unique(rows)) != len(rows):
        raise SystemExit(f"[r10-hier-aux] two windows map to one release row ({len(rows) - len(np.unique(rows))} duplicates): the alignment key is not injective")
    out = sentinel_arrays(n_rel)
    stub = _stub_model(T)
    t0 = time.time()
    for a in range(0, len(ds.index), CHUNK):
        idx = list(range(a, min(a + CHUNK, len(ds.index))))
        blk = window_prep(T, stub, [ds[i] for i in idx])
        r = rows[idx]
        for k in AUX_KEYS + ("cons_lat_v", "cons_lon_v"):
            out[k][r] = blk[k]
        log(f"[r10-hier-aux] {idx[-1] + 1}/{len(ds.index)} windows ({time.time() - t0:.0f}s)")
    rel_k = np.asarray(release.rows["k"], dtype=np.int64)
    row_sid = np.full(n_rel, -1, np.int64)
    for sid, (r0, n, _k0) in release.clips.items():
        row_sid[r0:r0 + n] = int(sid)
    row_window = np.full(n_rel, -1, np.int64)
    row_window[rows] = np.arange(len(rows), dtype=np.int64)
    out.update({"row_window": row_window, "row_sid": row_sid, "row_k": rel_k})
    assert set(out) == set(AUX_KEYS) | set(EXTRA_KEYS)
    meta = {"n_release_rows": n_rel, "n_windows": int(len(rows)), "n_episodes": int(len(ds.episodes)), "window": int(window), "max_horizon": int(max_horizon),
            "window_starts": ws or {"mode": "all"}, "clip_clock": {k: v for k, v in clk.items() if not isinstance(v, (list, dict))} if isinstance(clk, dict) else str(clk),
            "limit": None if not limit else int(limit), "horizons": [int(h) for h in stub.cfg.core.trajectory.horizons],
            "goal_tau_steps": [int(s) for s in T.v3.GOAL_TAU_STEPS], "goal2s_slot": list(T.v3.GOAL_TAU_STEPS).index(20),
            "n_hyp_rows": int(((out["gt_lat3"] >= 0) & (out["gt_lon6"] >= 0)).sum()), "n_goal2s_valid": int(out["goal2s_valid"].sum())}
    return out, meta


def write_aux(path, arrays: dict, meta: dict, prov: dict) -> str:
    """Writes the npz (temp + replace), then RE-LOADS it and checks keys / lengths. Refuses to overwrite. Returns the file md5."""
    p = Path(path)
    if p.exists():
        raise SystemExit(f"[r10-hier-aux] {p} exists: never overwritten")
    record = dict(prov, **{"meta": meta})
    pj = json.dumps(record, sort_keys=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, schema=np.array(SCHEMA), provenance_json=np.array(pj), **arrays)
    os.replace(tmp, p)
    z = np.load(p, allow_pickle=False)
    n = int(meta["n_release_rows"])
    for k in AUX_KEYS + EXTRA_KEYS:
        if k not in z.files or len(z[k]) != n:
            raise SystemExit(f"[r10-hier-aux] read-back of {p}: key {k} missing or not {n} rows")
    if str(z["schema"]) != SCHEMA:
        raise SystemExit(f"[r10-hier-aux] read-back schema {str(z['schema'])!r}")
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    Path(str(p) + ".md5").write_text(md5 + "\n", encoding="utf-8")
    Path(str(p) + ".provenance.json").write_text(json.dumps(dict(record, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), aux_md5=md5), indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8")
    return md5


def _provenance(args, release) -> dict:
    import refc_v3_train as T                                            # noqa: N812
    src = {"r8_before_forward_sha1": hashlib.sha1(inspect.getsource(T.r8train.r8_before_forward).encode()).hexdigest()}
    for rel in ("scripts/refc_v3_train.py", "tanitad/train/refcv8_train.py", "tanitad/refs/refcv8_conditioning.py", "tanitad/refs/refcv10_hier.py", "scripts/refb_labels.py"):
        src[rel] = _blob_sha1(_ROOT / rel)
    return {"schema": SCHEMA, "builder": BUILDER, "builder_blob": _blob_sha1(__file__), "v9_release": {"name": Path(release.path).name, "md5": release.md5, "split": release.split},
            "v2_cache": [str(x) for x in args.v2_cache], "clip_clock_sidecar": args.clip_clock_sidecar, "sources": src,
            "alignment": "row i = the v9 release row i; window (sid, t) -> row_for_now(sid, k = t + window - 1 + raw_offset, trainer now_s) via V3Dataset.enable_r8_v9 (the trainer's join)",
            "reads": "poses + actions only (v2 manifest, mmap meta scan); no JPEG / PNG is decoded"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--v9-release", required=True)
    ap.add_argument("--v9-md5", required=True)
    ap.add_argument("--v2-cache", nargs="+", required=True)
    ap.add_argument("--clip-clock-sidecar", default=None)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--max-horizon", type=int, default=20)
    ap.add_argument("--window-starts", choices=("all", "first"), default="first")
    ap.add_argument("--limit", type=int, default=None, help="the first N episodes only (a timing run; the file is stamped partial)")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"[r10-hier-aux] {a.out} exists: never overwritten")
    from tanitad.data import v9_labels as V9
    from tanitad.data.v2_dataset import build_v2_providers
    rel = V9.load_v9_release(str(a.v9_release), expect_md5=str(a.v9_md5))
    eps = build_v2_providers(a.v2_cache if len(a.v2_cache) > 1 else a.v2_cache[0], lru_size=1, verbose=False)
    print(f"[r10-hier-aux] {len(eps)} providers, {rel.n_rows} release rows", flush=True)
    arrays, meta = compute_aux(eps, rel, window=a.window, max_horizon=a.max_horizon, window_starts=a.window_starts, clip_clock_sidecar=a.clip_clock_sidecar,
                               limit=a.limit)
    md5 = write_aux(a.out, arrays, meta, _provenance(a, rel))
    print(f"[r10-hier-aux] {a.out} md5 {md5} release_rows {meta['n_release_rows']} windows {meta['n_windows']}{' PARTIAL(limit)' if a.limit else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
