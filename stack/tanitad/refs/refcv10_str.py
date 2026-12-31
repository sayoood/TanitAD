"""refcv10 S3 / WP4 / L8-C -- the strategic layer re-enabled, feeding the TACTICAL layer only: the label store, the dataset join, the loss, the flags, G-DVB.
(SPEC_REFCV10_S3.md sec. 2.3; leak rules sec. 2.5; MM decisions sec. 8: T_s = 10 s confirmed, inside the PI strategic band 6-30 s.)

STATUS: MODEL-WIRED by WP7 (the hook's `bypass_split`, `RefCV3Model.r10_open_strategic_tac` called from `attach`, the detached strategic context in refc.py;
tests/test_r10_l8_wiring.py); the trainer / loader hops (`loss_term`, `attach_dataset`) are WP8's. Defaults are OFF: with no flag named, `attach` touches
nothing, `pin_args` is a no-op, `attach_dataset` returns {} and `register_dvb_levers` only records four levers. This module has no top-level torch import (torch is imported lazily
inside the functions that use tensors; the label / store half is numpy-only, as `refcv10_wps_labels`), so the builder `scripts/build_r10_str_labels.py` itself never imports torch
(the package `tanitad.refs.__init__` does, regardless).

What it adds
  * the label  = the ego's position at T_s = 10 s (frame i0 + 20 of the 2 Hz OpenScene log) in the t0 ego frame (x forward, y LEFT), stored as metres; the reader derives the three
                 `g_str` dims: bearing (cos, sin) = xy / |xy| and `tanh(|xy| / DIST_SCALE_M)`. Label-time privileged (the PI's labels-may-use-ego ruling); never an input.
  * masks      two, both from the store, never from the model: `dvalid` = the log reaches T_s (a record with `log_ok`), `bvalid` = `dvalid` AND |xy| >= MIN_BEARING_DIST_M
                 (a bearing of a standing vehicle is arbitrary noise, not a route).
  * the loss   `strategic_loss`: the `refc_v3.strategic_goal_loss` form (cosine bearing + L1 distance) with the two masks above; equal to it when the masks are equal (pinned).
                 `loss_term` multiplies by `model._w_r10_str`; training only.
  * the bypass `bypass_split(no_strategic, r10_strategic_tac)` -> (bypass_ctx, bypass_tac) is the ONE definition WP7's hook calls: ctx_dec / route prior / E15 stay cut (bypass_ctx = no_strategic),
                 the E4 FiLM g_str -> z_tac runs (bypass_tac = no_strategic and not flag). So the strategic layer reaches the plan ONLY through z_tac.
  * `strategic_input(pooled_seq)` = `pooled_seq.detach()` (v1): the strategic loss then trains only the strategic modules, not the trunk.
  * `assert_strategic_via_tactical_only(run)` the intervention probe (the C-1 / C-2 pair): the plan must be a function of the strategic context ONLY through z_tac.
  No new parameters: `str_goal_head`, `gstr_embed`, `gstr_film`, `StrategicCtx` already live in A1's state_dict (spec sec. 2.3) => `declared_prefixes` is always ().

REACHABILITY, one hop per line (the wiring hops WP7 / WP8 add are marked WIRE; each non-WIRE hop is pinned in tests/test_r10_str.py)
  argv `--r10-strategic-tac / --w-r10-str / --r10-str-labels / --r10-str-labels-md5` (off / 0.0 / None / None; ALL FOUR named in the arm's argv) + `--no-strategic`
  -> `pin_args` (both directions) -> `attach(model, args)` (`model._r10_strategic_tac`, `model._w_r10_str`) -> WIRE the hook calls `bypass_split`
  -> `attach_dataset(ds, args, sid2clip)` (before the DataLoader: `ds._r10_str`, a join of EVERY window) -> V3Dataset.__getitem__ -> WIRE `item_fields` -> default collate
  -> `compute_losses_v3` -> WIRE `loss_term(model, out, batch, device, extra)` -> `loss = loss + term` -> `.backward()` -> `str_goal_head` (and `StrategicCtx` / `nav_to_str`).

MM answers (MM 4a3d05, 2026-12-10, at the land review)
  Q-W4-1  ACCEPTED: two masks. A bearing is undefined for a standing ego (the same class as the yaw-rate standstill mask, RETR-2026-09-26-YAWMASK).
  Q-W4-2  ACCEPTED: DIST_SCALE_M = 100 m (the 10 s displacement stays below tanh saturation up to ~25 m/s).
  Q-W4-3  WP7 MUST verify the bearing frame (x forward, y left) against the existing strategic / E3 supervision on the real RefCV3Model before wiring.
  Q-W4-4  WP10 MUST measure the 20-future-frame loader depth and the masking on Thor's v1.1 SceneFilter (the label build runs there).
  Q-W4-5  WP10 records the valid fraction of the built store; the minimum is set from that measurement and enforced by WP9's gate profile, not guessed now.
  Q-W4-6  ACCEPTED as written.
MM questions (as asked by WP4)
  Q-W4-1  Two masks, not one. The spec's loss form has a single `valid`. A standing ego (|xy| < MIN_BEARING_DIST_M = 2 m at 10 s) has no defined bearing but a perfectly defined distance (0).
          One mask would either train a random bearing or drop the "stay" distance. This module keeps `dvalid` for the distance L1 and `bvalid` for the cosine. Accept, or take the single mask?
  Q-W4-2  DIST_SCALE_M = 100 m (tanh(d / 100): 10 s at 10 m/s -> 0.76, at 30 m/s -> 0.995). The spec says only "tanh-scaled distance". `goal_targets` (refc.py:4685) uses an INDEX-based dist_pref in
          [-1, 1], a different object; no scale is on record for the E3 head. Confirm 100 m or name another (it is stamped and bound by the store header, so a change is a new store).
  Q-W4-3  Bearing frame. This store is x forward, y LEFT (the t0 ego frame, as `refcv10_wps_labels`). `g_str[:, :2]` is a unit vector in WHATEVER frame `goal_targets`' LAN label used
          (UNVERIFIED here). WP7 must confirm the axis order/sign convention of the existing E3 supervision before the first launch; a swapped axis trains a rotated goal.
  Q-W4-4  Loader depth. `build_r10_wps_labels.make_loader` hard-codes num_future_frames = 10 (5 s); 10 s needs 20. The builder here builds its own loader with 20 and, for a token the devkit drops
          because the log is shorter, retries with 1 future frame and writes the record MASKED (`log_ok` = 0) instead of losing the token. UNVERIFIED against the Thor v1.1 devkit's SceneFilter
          (no network here): the dry run uses a synthetic OpenScene-shaped log.
  Q-W4-5  No minimum valid fraction is enforced at `attach_dataset` (coverage of RECORDS is enforced at 0.999; masked rows are legal). The census reports `frac_dvalid` / `frac_bvalid`; name a floor
          if one is wanted (navtrain scenes near the log end could be a few percent).
  Q-W4-6  Frame spacing: when a frame carries `timestamp` (microseconds) the builder checks the t0 -> t0 + T_s gap is within SPACING_TOL_S of T_s, else the record is masked. Frames with no timestamp are trusted at 0.5 s.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import os
import zipfile

import numpy as np

FLAG, DEST = "--r10-strategic-tac", "r10_strategic_tac"
W_FLAG, W_DEST = "--w-r10-str", "w_r10_str"
LABELS_FLAG, LABELS_DEST = "--r10-str-labels", "r10_str_labels"
MD5_FLAG, MD5_DEST = "--r10-str-labels-md5", "r10_str_labels_md5"
FLAG_ATTR, WEIGHT_ATTR, CFG_ATTR = "_r10_strategic_tac", "_w_r10_str", "_r10_str_cfg"
BATCH_KEYS = ("r10_str_tgt", "r10_str_bvalid", "r10_str_dvalid", "r10_str_label")
KEY_PREFIXES: tuple = ()                       # no new state_dict keys (sec. 2.3): the union exemption stays empty
SCHEMA = "tanitad.r10_str/1"
DT_FRAME_S = 0.5                               # OpenScene / NAVSIM frame interval
T_S = 10.0                                     # the strategic target horizon (MM decision Q7, sec. 8)
BAND_LO_S, BAND_HI_S = 6.0, 30.0               # PI strategic band
K_FUT = int(round(T_S / DT_FRAME_S))           # 20 future frames
DIST_SCALE_M = 100.0
MIN_BEARING_DIST_M = 2.0
SPACING_TOL_S = 0.05
DEFAULT_NOW_ROW = 9                            # the trainer's raw row of t0 (as the R10-WPS / R10-BEV stores)
MIN_COVERAGE = 0.999
ARRAYS = ("token", "clip_id", "xy", "log_ok", "meta")
assert abs(K_FUT * DT_FRAME_S - T_S) < 1e-9 and BAND_LO_S <= T_S <= BAND_HI_S, "T_s must sit on an OpenScene frame and inside the PI strategic band"


def _t():
    import torch
    return torch


# ------------------------------------------------------------------------------------------------------------------------------ the label (numpy)
def rel_xy(pose_f, pose_0) -> tuple[float, float]:
    """The global position of `pose_f` (x, y, heading) in the t0 ego frame of `pose_0` (x forward, y LEFT)."""
    dx, dy = float(pose_f[0]) - float(pose_0[0]), float(pose_f[1]) - float(pose_0[1])
    c, s = math.cos(float(pose_0[2])), math.sin(float(pose_0[2]))
    return (c * dx + s * dy, -s * dx + c * dy)


def label_from_poses(poses, i0: int, timestamps=None, k_fut: int = K_FUT, dt_s: float = DT_FRAME_S) -> tuple[tuple[float, float], bool]:
    """THE LABEL. poses: global (x, y, heading) per log frame; i0 = the t0 frame. -> ((x, y) at t0 + k_fut * dt in the t0 ego frame, log_ok). If the log ends first (or a timestamp gap breaks
    the spacing) -> ((0, 0), False): MASKED, never extrapolated."""
    j = int(i0) + int(k_fut)
    if j >= len(poses):
        return (0.0, 0.0), False
    if timestamps is not None:
        gap = (float(timestamps[j]) - float(timestamps[i0])) * 1e-6
        if abs(gap - k_fut * dt_s) > SPACING_TOL_S:
            return (0.0, 0.0), False
    xy = rel_xy(poses[j], poses[i0])
    if not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
        return (0.0, 0.0), False
    return xy, True


def derive_targets(xy, log_ok):
    """xy [n, 2] metres, log_ok [n] -> (tgt [n, 3] float32 = (bearing cos, sin, tanh(d / DIST_SCALE_M)), bvalid [n], dvalid [n]). Masked rows are all-zero targets."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    ok = np.asarray(log_ok).astype(bool).reshape(-1)
    d = np.hypot(xy[:, 0], xy[:, 1])
    dvalid = ok
    bvalid = ok & (d >= MIN_BEARING_DIST_M)
    safe = np.where(d > 0.0, d, 1.0)
    tgt = np.zeros((len(xy), 3), np.float32)
    tgt[:, 0] = np.where(bvalid, xy[:, 0] / safe, 0.0)
    tgt[:, 1] = np.where(bvalid, xy[:, 1] / safe, 0.0)
    tgt[:, 2] = np.where(dvalid, np.tanh(d / DIST_SCALE_M), 0.0)
    return tgt, bvalid, dvalid


# ------------------------------------------------------------------------------------------------------------------------------ the store
def file_md5(path) -> str:
    h = hashlib.md5()
    with open(str(path), "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_store(path, tokens, clip_ids, xy, log_ok, meta: dict) -> dict:
    """Rows are sorted by token and the zip carries fixed timestamps (ZIP_STORED, no zlib): the same inputs give the same bytes. -> {"path", "md5", "n_tokens", "n_ok", ...}."""
    tokens, clip_ids = [str(t) for t in tokens], [str(c) for c in clip_ids]
    n = len(tokens)
    xy = np.asarray(xy, np.float32).reshape(n, 2)
    ok = np.asarray(log_ok, np.uint8).reshape(n)
    if not (n == len(clip_ids)):
        raise SystemExit("[r10-str] write_store: token / clip_id lengths disagree")
    if len(set(tokens)) != n or len(set(clip_ids)) != n:
        raise SystemExit("[r10-str] write_store: a token or a clip id appears twice")
    if not np.isfinite(xy[ok.astype(bool)]).all():
        raise SystemExit("[r10-str] write_store: a non-finite target on an unmasked row")
    order = np.argsort(np.asarray(tokens)) if n else np.zeros(0, int)
    xy_s, ok_s = xy[order] * ok[order, None].astype(np.float32), ok[order]
    _, bv, dv = derive_targets(xy_s, ok_s)
    meta = dict(meta, schema=SCHEMA, n_tokens=n, n_ok=int(ok.sum()), n_bvalid=int(bv.sum()), t_s=T_S, k_fut=K_FUT, dt_frame_s=DT_FRAME_S, dist_scale_m=DIST_SCALE_M,
                min_bearing_dist_m=MIN_BEARING_DIST_M, frame="t0 ego frame, x forward, y left, metres", now_row=int(meta.get("now_row", DEFAULT_NOW_ROW)))
    arrs = {"token": np.asarray(tokens)[order] if n else np.zeros(0, "U1"), "clip_id": np.asarray(clip_ids)[order] if n else np.zeros(0, "U1"), "xy": xy_s, "log_ok": ok_s,
            "meta": np.asarray(json.dumps(meta, sort_keys=True))}
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with zipfile.ZipFile(str(path), "w", zipfile.ZIP_STORED) as zf:
        for name in ARRAYS:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arrs[name], allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, 0o644 << 16
            zf.writestr(zi, buf.getvalue())
    return {"path": str(path), "md5": file_md5(path), "n_tokens": n, "n_ok": int(ok.sum()), "n_bvalid": int(bv.sum()), "bytes": os.path.getsize(str(path))}


class StrStore:
    """The md5-bound reader. Read-only, picklable, fork-safe. REFUSES a different file (md5), a wrong schema / horizon / spacing / scale, an empty store, a store in which no row is unmasked
    (a loss on constant masks would read as a result) and a store in which no row has a defined bearing."""

    def __init__(self, path, expect_md5):
        self.path = str(path)
        if not expect_md5:
            raise SystemExit("[r10-str] --r10-str-labels-md5 is not set: the launch must bind the exact label file")
        self.md5 = file_md5(self.path)
        if self.md5 != str(expect_md5).strip().lower():
            raise SystemExit(f"[r10-str] md5 mismatch: {self.path} is {self.md5}, the launch binds {expect_md5}: a different file is a different experiment")
        z = np.load(self.path, allow_pickle=False)
        miss = [k for k in ARRAYS if k not in z.files]
        if miss:
            raise SystemExit(f"[r10-str] {self.path} is not a {SCHEMA} store: missing {miss}")
        self.meta = json.loads(str(z["meta"]))
        for key, want in (("schema", SCHEMA), ("t_s", T_S), ("k_fut", K_FUT), ("dt_frame_s", DT_FRAME_S), ("dist_scale_m", DIST_SCALE_M), ("min_bearing_dist_m", MIN_BEARING_DIST_M)):
            if self.meta.get(key) != want:
                raise SystemExit(f"[r10-str] {self.path}: {key} {self.meta.get(key)!r} != {want!r}: a different label is a different experiment")
        self.tokens, self.clip_ids = [str(t) for t in z["token"]], [str(c) for c in z["clip_id"]]
        n = len(self.clip_ids)
        if n == 0:
            raise SystemExit(f"[r10-str] {self.path} holds no token")
        if len(set(self.clip_ids)) != n:
            raise SystemExit(f"[r10-str] {self.path}: a clip id appears twice")
        xy, ok = np.asarray(z["xy"], np.float32), np.asarray(z["log_ok"], np.uint8)
        if xy.shape != (n, 2) or ok.shape != (n,):
            raise SystemExit(f"[r10-str] {self.path}: the arrays disagree on the token count {n}")
        if not np.isfinite(xy).all():
            raise SystemExit(f"[r10-str] {self.path}: a non-finite target")
        self.tgt, self.bvalid, self.dvalid = derive_targets(xy, ok)
        if not self.dvalid.any():
            raise SystemExit(f"[r10-str] {self.path} has no unmasked row: every log ends before T_s = {T_S} s")
        if not self.bvalid.any():
            raise SystemExit(f"[r10-str] {self.path} has no row with a defined bearing (|xy| >= {MIN_BEARING_DIST_M} m)")
        self.now_row = int(self.meta.get("now_row", DEFAULT_NOW_ROW))
        self._ix = {c: i for i, c in enumerate(self.clip_ids)}

    def __len__(self) -> int:
        return len(self.clip_ids)

    def has(self, clip_id) -> bool:
        return str(clip_id) in self._ix

    def row(self, clip_id):
        """(tgt [3] float32, bvalid, dvalid) of one clip."""
        i = self._ix[str(clip_id)]
        return self.tgt[i], bool(self.bvalid[i]), bool(self.dvalid[i])


# ------------------------------------------------------------------------------------------------------------------------------ dataset side
class LabelSource:
    def __init__(self, store: StrStore, sid2clip: dict):
        self.store, self.sid2clip = store, dict(sid2clip)

    def empty(self) -> dict:
        t = _t()
        return {"r10_str_tgt": t.zeros(3, dtype=t.float32), "r10_str_bvalid": t.tensor(False), "r10_str_dvalid": t.tensor(False), "r10_str_label": t.tensor(False)}


def item_fields(src: LabelSource, sid: int, raw_row: int) -> dict:
    """ALWAYS all four keys, for every window. A window with no record, or not at the label's instant, is all-zero + label False (zero valid rows, counted -- never a goal at the origin)."""
    cid = src.sid2clip.get(int(sid))
    if cid is None or int(raw_row) != src.store.now_row or not src.store.has(cid):
        return src.empty()
    t = _t()
    tgt, bv, dv = src.store.row(cid)
    return {"r10_str_tgt": t.from_numpy(np.array(tgt, np.float32)), "r10_str_bvalid": t.tensor(bv), "r10_str_dvalid": t.tensor(dv), "r10_str_label": t.tensor(True)}


def attach_dataset(ds, args, sid2clip: dict) -> dict:
    """Train-time wiring (`train()`, BEFORE the DataLoader). OFF: touches nothing. Loads the store (md5 bound), joins EVERY window at k = t + w - 1 + raw_offset, REFUSES a window not at the
    label's instant and a RECORD coverage below `MIN_COVERAGE` (masked rows are legal: they are the log-end windows). Returns the census config.json stamps."""
    if not is_on(args):
        return {}
    store = StrStore(args.r10_str_labels, expect_md5=args.r10_str_labels_md5)
    src = LabelSource(store, sid2clip)
    w = int(ds.window)
    n, hit, bad_row, no_clip, nb, nd = 0, 0, 0, 0, 0, 0
    for e_i, tt in ds.index:
        ep = ds.episodes[e_i]
        k = int(tt) + w - 1 + int(ds._raw_offset(ep))
        n += 1
        if k != store.now_row:
            bad_row += 1
            continue
        cid = src.sid2clip.get(int(ep.episode_id))
        if cid is None:
            no_clip += 1
        elif store.has(cid):
            hit += 1
            _, bv, dv = store.row(cid)
            nb += int(bv)
            nd += int(dv)
    if bad_row:
        raise SystemExit(f"[r10-str] {bad_row} of {n} windows are not at the label's instant (raw row {store.now_row}): the labels are the t0 frame of a NAVSIM token; "
                         f"run with --window-starts so every token-episode contributes exactly its t0 window")
    frac = hit / max(n, 1)
    if frac < MIN_COVERAGE:
        raise SystemExit(f"[r10-str] the label store covers {hit} of {n} windows ({frac:.4f} < {MIN_COVERAGE}; {no_clip} windows have no clip in the manifest): the strategic head would "
                         f"train on a subset. Rebuild the labels for every train token")
    ds._r10_str = src
    return {"path": store.path, "md5": store.md5, "n_windows": n, "n_labelled": hit, "frac": frac, "n_dvalid": nd, "n_bvalid": nb, "frac_dvalid": nd / max(n, 1), "frac_bvalid": nb / max(n, 1),
            "now_row": store.now_row, "t_s": T_S, "meta": {k: store.meta[k] for k in ("schema", "n_tokens", "n_ok", "n_bvalid", "dist_scale_m", "builder", "source") if k in store.meta}}


# ------------------------------------------------------------------------------------------------------------------------------ the loss (torch)
def strategic_loss(g_str, tgt, bvalid, dvalid):
    """The `refc_v3.strategic_goal_loss` form with two masks: (1 - cos) over `bvalid` rows + L1 on the tanh distance over `dvalid` rows, each a mean over ITS valid rows. g_str [B, 3] (unit
    bearing + tanh distance, the model's own layout); tgt [B, 3]; masks [B] bool. A masked row's gradient is EXACTLY 0.0 (the mask multiplies the summand). -> (loss, l_bearing, l_dist)."""
    mb, md = bvalid.to(g_str.dtype), dvalid.to(g_str.dtype)
    cos = (g_str[:, :2] * tgt[:, :2].to(g_str.dtype)).sum(-1)
    l_b = ((1.0 - cos) * mb).sum() / mb.sum().clamp_min(1.0)
    l_d = ((g_str[:, 2] - tgt[:, 2].to(g_str.dtype)).abs() * md).sum() / md.sum().clamp_min(1.0)
    return l_b + l_d, l_b, l_d


def strategic_input(pooled_seq):
    """v1: the strategic context's input is DETACHED, so the strategic loss trains only the strategic modules (an attached loss "would still shape the trunk", refc_v3_train.py:6345)."""
    return pooled_seq.detach()


def loss_term(model, out: dict, batch: dict, device, extra: dict):
    """The weighted term, or `None` (flag not built, or an EVAL forward: training-only). Every missing input REFUSES (never skips): no `g_str`, no batch key."""
    if not bool(getattr(model, FLAG_ATTR, False)) or not model.training:
        return None
    if "g_str" not in out:
        raise SystemExit("[r10-str] the forward returned no `g_str`: the strategic goal head did not run (hier off?) -- nothing to supervise")
    miss = [k for k in BATCH_KEYS if k not in batch]
    if miss:
        raise SystemExit(f"[r10-str] the batch carries no {miss}: the flag is built but the dataset hook is not (attach_dataset / V3Dataset.__getitem__). Refuse: the term is neither skipped nor rebuilt on the step")
    tgt, bv, dv, lab = (batch[k].to(device) for k in BATCH_KEYS)
    lab = lab.bool()
    loss, l_b, l_d = strategic_loss(out["g_str"], tgt, bv.bool() & lab, dv.bool() & lab)
    extra["r10_str"], extra["r10_str_bearing"], extra["r10_str_dist"] = loss, l_b.detach(), l_d.detach()
    extra["r10_str_n_windows"], extra["r10_str_n_labelled"] = float(lab.shape[0]), float(int(lab.sum()))
    extra["r10_str_n_bvalid"], extra["r10_str_n_dvalid"] = float(int((bv.bool() & lab).sum())), float(int((dv.bool() & lab).sum()))
    return float(getattr(model, WEIGHT_ATTR)) * loss


# ------------------------------------------------------------------------------------------------------------------------------ the bypass split + the tactical-only probe
def bypass_split(no_strategic: bool, r10_strategic_tac: bool) -> tuple[bool, bool]:
    """-> (bypass_ctx, bypass_tac). `--no-strategic` made ONE flag do four things (sec. 2.3): ctx_dec = None, route prior = None, the E15 goal bypassed, and the E4 FiLM g_str -> z_tac bypassed.
    With `--r10-strategic-tac` the first three stay cut (bypass_ctx = no_strategic) and only the E4 FiLM runs (bypass_tac = no_strategic and not flag). The flag REQUIRES `--no-strategic`."""
    if r10_strategic_tac and not no_strategic:
        raise ValueError("--r10-strategic-tac requires --no-strategic (it re-opens ONE edge of a bypassed layer; with the layer on there is nothing to split)")
    return bool(no_strategic), bool(no_strategic) and not bool(r10_strategic_tac)


class StrategicLeakError(AssertionError):
    pass


def assert_strategic_via_tactical_only(run, atol: float = 0.0) -> dict:
    """The intervention probe of sec. 2.3 C-1 / C-2. `run(ctx_delta: float, ztac_override: Tensor | None) -> {"z_tac": Tensor, "plan": Tensor}` is one forward of the arm where `ctx_delta`
    scales a perturbation of the strategic context and `ztac_override`, if given, REPLACES the tactical state the plan reads (every consumer: E7, E9, g_tac). It must hold:
      (1) strategic -> tactical: perturbing ctx MOVES z_tac (the FiLM is open) and the plan;
      (2) tactical-only: with z_tac pinned to the unperturbed value, the SAME ctx perturbation leaves the plan identical (|diff| <= atol): the strategic layer has no other road to the plan.
    A violation of (2) raises `StrategicLeakError` naming the size; of (1), a plain AssertionError (a dead edge). -> the measured numbers."""
    t = _t()
    with t.no_grad():
        base = run(0.0, None)
        pert = run(1.0, None)
        frozen = run(1.0, base["z_tac"])
    moved_z = float((pert["z_tac"] - base["z_tac"]).abs().max())
    moved_plan = float((pert["plan"] - base["plan"]).abs().max())
    leak = float((frozen["plan"] - base["plan"]).abs().max())
    if not moved_z > 0.0 or not moved_plan > 0.0:
        raise AssertionError(f"the strategic context does not reach the tactical layer (z_tac moved {moved_z:g}, plan {moved_plan:g}): the E4 FiLM edge is closed")
    if leak > atol:
        raise StrategicLeakError(f"the strategic context reaches the plan by another road than z_tac: with z_tac pinned the plan still moves by {leak:g}")
    return {"z_tac_moved": moved_z, "plan_moved": moved_plan, "plan_leak_with_ztac_pinned": leak}


# ------------------------------------------------------------------------------------------------------------------------------ argv contract
@dataclasses.dataclass(frozen=True, slots=True)
class R10StrConfig:
    """Declared configuration. FROZEN + slots: an undeclared attribute raises (G-HYG). Stamped in config.json[r10_str], read back by G-DVB."""
    enabled: bool = False
    w: float = 0.0
    t_s: float = T_S
    dist_scale_m: float = DIST_SCALE_M
    min_bearing_dist_m: float = MIN_BEARING_DIST_M
    pooled_detached: bool = True


def is_on(args) -> bool:
    return bool(getattr(args, DEST, False))


def config_from_args(args) -> R10StrConfig:
    return R10StrConfig(enabled=is_on(args), w=float(getattr(args, W_DEST, 0.0) or 0.0))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, action="store_true", help="R10 L8-C: re-open the strategic -> tactical FiLM (E4) under --no-strategic and supervise g_str with the 10 s log position. Needs --no-strategic, "
                   "--w-r10-str > 0 and the label store. The strategic layer reaches the plan ONLY through the tactical layer.")
    g.add_argument(W_FLAG, dest=W_DEST, type=float, default=0.0, help="strategic-goal loss weight; REQUIRED > 0 with --r10-strategic-tac. Default 0.0 = the zero-default invariant")
    g.add_argument(LABELS_FLAG, dest=LABELS_DEST, type=str, default=None, help="the strategic label store (`tanitad.r10_str/1` zip built by scripts/build_r10_str_labels.py) covering every train token")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None, help="the label store's md5 (the launch binds the exact labels)")


def pin_args(args) -> None:
    """Refusals, BOTH directions (the default-0.0 class). OFF + no orphan: a no-op."""
    on, w = is_on(args), float(getattr(args, W_DEST, 0.0) or 0.0)
    labels, md5 = getattr(args, LABELS_DEST, None), getattr(args, MD5_DEST, None)
    if not on:
        if w != 0.0 or labels or md5:
            raise SystemExit(f"[r10-str] {W_FLAG} {w:g} / {LABELS_FLAG} / {MD5_FLAG} without {FLAG}: they would reach nothing (a dead flag)")
        return
    bad = []
    if not w > 0.0:
        bad.append(f"{W_FLAG} is {w:g}: the strategic goal would feed the tactical layer and never be trained; name a positive weight in the argv")
    if not labels:
        bad.append(f"{LABELS_FLAG} is not set: no labels, nothing to train on")
    if not md5:
        bad.append(f"{MD5_FLAG} is not set: the launch must bind the exact label file")
    if not bool(getattr(args, "no_strategic", False)):
        bad.append("--no-strategic is not set: the flag re-opens ONE edge of a bypassed strategic layer; with the layer on, the full strategic wiring (ctx_dec, route prior, E15) would also run")
    if not getattr(args, "v2_cache", None):
        bad.append("--v2-cache is not set: the labels join on the run's clips")
    if bad:
        raise SystemExit(f"[r10-str] {FLAG} refused:\n  - " + "\n  - ".join(bad))


# ------------------------------------------------------------------------------------------------------------------------------ build
def _core_cfg(model):
    return getattr(getattr(model, "cfg", None), "core", None)


def attach(model, args) -> R10StrConfig:
    """Set the attributes G-DVB and the loss read, iff `--r10-strategic-tac`. Builds NO parameter (they are in A1's state_dict). OFF: nothing is touched. Refuses a model whose strategic
    modules do not exist or whose strategic layer is not bypassed."""
    cfg = config_from_args(args)
    if not cfg.enabled:
        return cfg
    missing = [n for n in ("str_goal_head", "gstr_embed", "gstr_film") if getattr(model, n, None) is None]
    if missing:
        raise SystemExit(f"[r10-str] the model has no {missing}: the strategic goal head and its FiLM into the tactical state must exist (v3 hier build)")
    if not bool(getattr(_core_cfg(model), "no_strategic", False)):
        raise SystemExit("[r10-str] the model's core is not built with no_strategic: the flag re-opens one edge of a bypassed layer")
    if getattr(model, FLAG_ATTR, None) is not None:
        raise SystemExit("[r10-str] the strategic -> tactical edge is already attached")
    setattr(model, FLAG_ATTR, True)
    setattr(model, WEIGHT_ATTR, float(cfg.w))
    setattr(model, CFG_ATTR, cfg)
    # WP7: the real RefCV3Model un-freezes the strategic -> tactical modules `--no-strategic` declared grad-unreachable and makes the
    # strategic context read the trunk DETACHED (`RefCV3Model.r10_open_strategic_tac`). A stand-in without the method has neither.
    opener = getattr(model, "r10_open_strategic_tac", None)
    if callable(opener):
        opener()
    return cfg


def stamp(model, args) -> dict | None:
    """config.json[r10_str]: what the launch declares AND what was built. None when OFF (a default config is unchanged)."""
    if not bool(getattr(model, FLAG_ATTR, False)):
        return None
    ns = bool(getattr(_core_cfg(model), "no_strategic", False))
    bctx, btac = bypass_split(ns, True)
    return {"schema": SCHEMA, "declared": dataclasses.asdict(config_from_args(args)), "built": True, "bypass_ctx": bctx, "bypass_tac": btac, "t_s": T_S, "k_fut": K_FUT,
            "dist_scale_m": DIST_SCALE_M, "min_bearing_dist_m": MIN_BEARING_DIST_M, "new_state_dict_keys": 0,
            "n_params_trained": int(sum(p.numel() for n in ("str_goal_head", "gstr_embed", "gstr_film") for p in getattr(model, n).parameters())),
            "input": "StrategicCtx input DETACHED (v1): the strategic loss trains the strategic modules only", "reaches": "the plan ONLY through z_tac (E4 FiLM); ctx_dec stays None",
            "labels": getattr(args, LABELS_DEST, None), "labels_md5": getattr(args, MD5_DEST, None)}


def declared_prefixes(args) -> tuple:
    """The warm-restart union exemption: NONE (no new keys; strict for these modules)."""
    return ()


# ------------------------------------------------------------------------------------------------------------------------------ G-DVB
def dvb_check(model, args) -> list:
    """`built`: the flag is built <=> declared; the hook's `bypass_tac` is False <=> flag, while `no_strategic` is True (so ctx_dec stays None); the three strategic modules exist."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = is_on(args), bool(getattr(model, FLAG_ATTR, False))
    out = []
    if declared != built:
        out.append(Mismatch(DEST, declared, built, "model." + FLAG_ATTR, "argv and the build disagree"))
    if built:
        ns = bool(getattr(_core_cfg(model), "no_strategic", False))
        if not ns:
            out.append(Mismatch(DEST, "no_strategic True (ctx_dec None)", ns, "model.cfg.core.no_strategic", "the flag re-opens one edge of a bypassed layer: ctx_dec would no longer be None"))
        else:
            bctx, btac = bypass_split(ns, built)
            if btac or not bctx:
                out.append(Mismatch(DEST, "bypass_tac False, bypass_ctx True", (btac, bctx), "refcv10_str.bypass_split", "the E4 FiLM is not open, or ctx_dec is"))
        for n in ("str_goal_head", "gstr_embed", "gstr_film"):
            if getattr(model, n, None) is None:
                out.append(Mismatch(DEST, f"model.{n}", None, "model." + n, "the strategic goal head / FiLM the flag re-opens does not exist"))
    return out


def dvb_check_weight(model, args) -> list:
    """`loss`: the argv's weight equals the attribute the loss multiplies by, and a weight needs the flag built."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = float(getattr(args, W_DEST, 0.0) or 0.0), float(getattr(model, WEIGHT_ATTR, 0.0) or 0.0)
    out = []
    if abs(declared - built) > 1e-12:
        out.append(Mismatch(W_DEST, declared, built, "model." + WEIGHT_ATTR, "argv and the weight the LOSS multiplies by disagree"))
    if declared > 0.0 and not bool(getattr(model, FLAG_ATTR, False)):
        out.append(Mismatch(W_DEST, declared, "flag not built", "model." + FLAG_ATTR, "a weight with the edge closed multiplies nothing"))
    return out


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(W_DEST, "loss", dvb_check_weight)
    register(LABELS_DEST, "elsewhere", reason="the label store path: `pin_args` refuses it unset; `attach_dataset` loads it, joins EVERY window and refuses a gap; G-LIVE shows r10_str_n_labelled == the batch on every row")
    register(MD5_DEST, "elsewhere", reason="the label store's md5, checked at load (`StrStore`): a different file is a different experiment")
