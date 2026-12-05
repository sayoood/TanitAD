#!/usr/bin/env python3
"""VDT head trainer (PREREG_VDAC_TRK section 3 / B1): the drivable-area head of `refe/aux_drivable_head.py` on C1's FROZEN `visual_ctx`, S1c's recipe, HC40 excluded.

WHAT IT IS.  `scorer_finetune.py --aux-drv` (the trainer the VDAC-P6 heads ran on) is welded to P6's pod data (the on-policy bank, PDM labels, the scorer pair that trains
alongside), none of which exists for C1 on the dev box.  This is the SAME head, loss, optimiser and schedule on the label store's (log, token) frames, with no scorer:
  * the model (C1, `--ckpt`, sha256 pinned) is built exactly as the planner builds it (ckpt_io.config_for_checkpoint + load_for_inference), put in eval mode and every parameter
    frozen; `visual_ctx` = scene_proj(backbone tokens + 3D position), the tensor model.py:759 hands the scoring decoder (`visual_ctx()` below; test_vdt.py proves it bit-identical
    to the one the full forward builds).  It is computed under no_grad: C1's weights never see a gradient and never change (asserted by a state sha256 before == after).
  * head = AUX.AuxDrivable (2,440,450 parameters at cell 2 m, depth 2, feed off), loss = AUX.aux_loss (BCE on the 4x4-block mask fraction + w_sdf * Huber), total = w_aux * L_aux
    with w_aux 0.1, its own AdamW (lr 2e-4, wd 0.01), the scorer-finetune warm-up (50) + cosine shape, head grad clip 1.0, batch 8, accum 1.  (scorer_finetune.py:3003, 3116-3122.)
  * the training frames (AMENDMENT_2, PI 2026-11-28 "50% pool") = every (log, token) key of the label store whose log is in `--include-logs` (POOL50_logs.txt: 524 logs, 49,841 keys; its
    BYTES must hash to `--include-sha256`).  The pool is asserted disjoint from `--exclude-logs` (HC40, sha256 pinned) and from the navtest store's logs; every other store log is BLOCKED
    (its labels cannot be read, and the HT-SHUF derangement's domain and range are the pool).  The draw order is torch DataLoader(shuffle=True, generator=manual_seed(seed),
    drop_last=True) over the key index.  ONE epoch = 49,841 // 8 = 6,230 batches < the 10,000 updates, so `--epochs 2` (12,460 batches) and the loader is re-iterated (EpochStream):
    each epoch is a fresh shuffle drawn from the seed's generator, with drop_last (refe/vdt_frame_cost.py replicates the FIRST epoch's order only).  The trainer REFUSES a launch whose
    max-updates x accum exceed epochs x steps-per-epoch, and logs the epoch on every train row.
  * HT-SHUF (`--shuffle-seed`): the label of key k is the label of derangement(k), a derangement over the TRAINING keys only (so no HC40 or navtest label can be reached through it).
  * a real run needs a launch-gate PASS token (`TANITAD_VDT_GATE_TOKEN`, profiles refe_vdt_s0 / _s1 / _shuf in refe/vdt_gate.py).  `--build-only` and `--smoke-steps N` are the gate's
    own modes (forbidden in a launch argv); `TANITAD_GATE_ARM` selects a deliberate regression and is honoured ONLY in those two modes.

FRAMES.  `--frames <root>`: <root>/<log>/<CAM>/<hash>.jpg for the four cameras of the model's config (the layout sh_fetch.py extracts the OpenScene archives into); a key's four
hashes come from EXACTLY ONE of two sources: `--db-root` (the log DB's nearest image per camera within 120 ms of the lidar_pc timestamp of its token; planner.FrameResolver.resolve's rule), or
`--frame-index <file> --frame-index-sha256 <sha>` (B1b: a vdt_frame_index/1 file built from OpenScene's per-token metadata by build_frame_index.py, which covers logs WITHOUT a local DB and was
proved equal to the DB rule on every DB log; the file's bytes are checked and a key it lacks is REFUSED).  Image
preprocessing = REFePlanner._image_for (cv2.imread, resize to img_w x img_h, BGR->RGB, /255).  Calibration = the per-log rig of `--calib` (calib_table.json: logs -> camera -> 16
floats) when the checkpoint's meta says per_sample_calib.  A key whose frame is missing is REFUSED, never skipped; only `--smoke-steps` draws from the keys whose four frames exist.
PRECISION.  On CUDA the trunk and head run under bf16 autocast (S1c's trainer); on CPU in fp32.

    python refe/vdt_train.py --ckpt <C1 model_final.pt> --ckpt-sha256 f09949e2... --labels <label_store> --exclude-logs HC40.txt --exclude-sha256 d37db6af... \
        --navtest-store <label_store_navtest> --frames <root> --calib <calib_table.json> --seed 0 --max-updates 10000 ... --out <dir>
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import aux_drivable_head as AUX  # noqa: E402
import ckpt_io  # noqa: E402

TOOL = "vdt_train/1"
ARM_ENV = "TANITAD_GATE_ARM"
TOKEN_ENV = "TANITAD_VDT_GATE_TOKEN"
C1_SHA256 = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
HEAD_PARAMS = 2440450
FORMAT = "aux_drv/1"                                             # the file the aux_navtest_forward / vdac_postgate readers know
# the recipe: scorer_finetune.py's (S1c / VDAC): batch 8, accum 1, head lr 2e-4 (AdamW, wd 0.01), w_aux 0.1, warm-up 50 + cosine, head clip 1.0, visual tap, depth 2, feed off
WEIGHT_DECAY, CLIP = 0.01, 1.0
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")


# ============================================================================================ CLI and config
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="C1's model_final.pt (the frozen trunk)")
    ap.add_argument("--ckpt-sha256", required=True, help="the sha256 the --ckpt BYTES must have (refused otherwise)")
    ap.add_argument("--labels", required=True, help="the label store dir (manifest.json + shards/; AUX pinned store sha256)")
    ap.add_argument("--exclude-logs", required=True, help="HC40.txt: one log name per line; the head never sees these logs' labels")
    ap.add_argument("--exclude-sha256", required=True, help="the sha256 the --exclude-logs BYTES must have")
    ap.add_argument("--include-logs", required=True, help="POOL50_logs.txt (AMENDMENT_2): the logs the head TRAINS on, one per line; every other store log is blocked")
    ap.add_argument("--include-sha256", required=True, help="the sha256 the --include-logs BYTES must have (refused otherwise)")
    ap.add_argument("--navtest-store", required=True, help="label_store_navtest dir: its logs must be disjoint from every training key")
    ap.add_argument("--frames", required=True, help="<root>/<log>/<CAM>/<hash>.jpg (the layout sh_fetch.py extracts the OpenScene archives into)")
    ap.add_argument("--db-root", default="", help="nuPlan log DBs (<root>[/trainval|/test|/mini]/<log>.db): the token -> per-camera frame hash map (planner.FrameResolver's rule). Exactly one of --db-root / --frame-index")
    ap.add_argument("--frame-index", default="", help="B1b: a vdt_frame_index/1 JSON (build_frame_index.py): {log: {token: [4 camera jpg paths]}} from OpenScene's metadata, covering logs WITHOUT a local nuPlan DB; "
                    "a key missing from it is REFUSED, never skipped. Exactly one of --db-root / --frame-index")
    ap.add_argument("--frame-index-sha256", default="", help="the sha256 the --frame-index BYTES must have (refused otherwise); required with --frame-index")
    ap.add_argument("--calib", default="", help="calib_table.json (needed when the checkpoint's meta says per_sample_calib)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True, help="the head's init stream AND the sampler's generator")
    ap.add_argument("--max-updates", type=int, required=True)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--w-aux", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--aux-tap", default="visual", choices=("visual", "scene"))
    ap.add_argument("--aux-depth", type=int, default=0)
    ap.add_argument("--aux-feed", default="off", choices=("off", "on"))
    ap.add_argument("--shuffle-seed", type=int, default=-1, help=">= 0: HT-SHUF, the label of key k is that of derangement(k) over the training keys")
    ap.add_argument("--backbone", default="vitl16")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--smoke-steps", type=int, default=0, help="GATE ONLY: train N updates on the keys whose frames exist, then probe")
    ap.add_argument("--smoke-batch", type=int, default=0, help="GATE ONLY: the smoke's batch (0 = --batch)")
    ap.add_argument("--build-only", action="store_true", help="GATE ONLY: build everything, write built.json, stop")
    return ap


@dataclasses.dataclass(frozen=True)
class VdtConfig:
    ckpt: str
    ckpt_sha256: str
    labels: str
    exclude_logs: str
    exclude_sha256: str
    include_logs: str
    include_sha256: str
    navtest_store: str
    frames: str
    db_root: str
    frame_index: str
    frame_index_sha256: str
    calib: str
    out: str
    seed: int
    max_updates: int
    batch: int
    accum: int
    epochs: int
    lr: float
    w_aux: float
    warmup: int
    aux_tap: str
    aux_depth: int
    aux_feed: str
    shuffle_seed: int
    backbone: str
    workers: int
    smoke_steps: int
    smoke_batch: int
    build_only: bool


def build_config(a) -> VdtConfig:
    return VdtConfig(ckpt=a.ckpt, ckpt_sha256=a.ckpt_sha256, labels=a.labels, exclude_logs=a.exclude_logs, exclude_sha256=a.exclude_sha256, include_logs=a.include_logs, include_sha256=a.include_sha256, navtest_store=a.navtest_store,
                     frames=a.frames, db_root=a.db_root, frame_index=a.frame_index, frame_index_sha256=a.frame_index_sha256, calib=a.calib, out=a.out, seed=a.seed, max_updates=a.max_updates, batch=a.batch, accum=a.accum, epochs=a.epochs, lr=a.lr, w_aux=a.w_aux,
                     warmup=a.warmup, aux_tap=a.aux_tap, aux_depth=a.aux_depth, aux_feed=a.aux_feed, shuffle_seed=a.shuffle_seed, backbone=a.backbone, workers=a.workers,
                     smoke_steps=a.smoke_steps, smoke_batch=a.smoke_batch, build_only=bool(a.build_only))


# ============================================================================================ small helpers
def sha256_file(p, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def state_sha256(model) -> str:
    """sha256 over every parameter and buffer (sorted names, raw bytes): the 'C1 is unchanged' fingerprint."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode() + str(t.dtype).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def read_list(path: str, declared_sha256: str) -> list:
    """a log list (HC40 / POOL50): sorted names, refused unless its BYTES hash to the declared sha256 / empty / repeating (scorer_finetune.read_exclude_logs)."""
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if got != declared_sha256:
        raise SystemExit(f"REFUSED: {path} sha256 {got} is not the declared {declared_sha256}")
    names = [x.strip() for x in raw.decode("utf-8").splitlines() if x.strip()]
    if not names or len(set(names)) != len(names):
        raise SystemExit(f"REFUSED: {path} is empty or repeats a log")
    return sorted(names)


def lr_at(u: int, lr: float, warmup: int, total: int) -> float:
    """scorer_finetune.py:3003 at the head's peak lr: linear warm-up, then cosine to 0 over `total` updates."""
    return lr * (u + 1) / warmup if u < warmup else lr * 0.5 * (1 + math.cos(math.pi * (u - warmup) / max(total - warmup, 1)))


# ============================================================================================ labels and keys
class VdtLabelSource(AUX.AuxLabelSource):
    """AuxLabelSource that can never hand out a label of an excluded log: `all_keys` (hence the derangement's domain AND range) leaves them out, and a direct request raises."""

    def __init__(self, store, exclude, **kw):
        super().__init__(store, **kw)
        self.exclude = frozenset(exclude)

    def all_keys(self) -> list:
        return [k for k in super().all_keys() if k[0] not in self.exclude]

    def label(self, log, token):
        if log in self.exclude and os.environ.get("VDT_MUTATE_NOEXCLUDE") != "1":
            raise AssertionError(f"label of an EXCLUDED log requested: {log}")
        return super().label(log, token)


class KeyIndex:
    """(log, token) keys of the store minus `exclude`, ordered by (log, token); key_at(i) reads the shard header of one log lazily."""

    def __init__(self, src: AUX.AuxLabelSource, exclude):
        files = src._files
        self.src, self.exclude = src, frozenset(exclude)
        self.logs = sorted(rel[len("shards/"):-len(".aux1")] for rel in files if rel[len("shards/"):-len(".aux1")] not in self.exclude)
        self.n = {lg: int(files[f"shards/{lg}.aux1"]["n"]) for lg in self.logs}
        self.cum, tot = [], 0
        for lg in self.logs:
            tot += self.n[lg]
            self.cum.append(tot)
        self.total, self._tok = tot, {}

    def __len__(self):
        return self.total

    def tokens(self, log):
        if log not in self._tok:
            head, _ = AUX._als().read_shard(self.src.store / f"shards/{log}.aux1", with_blobs=False)
            toks = sorted(e["t"] for e in head["entries"])
            if len(toks) != self.n[log]:
                raise AssertionError(f"{log}: shard header holds {len(toks)} keys, the manifest says {self.n[log]}")
            self._tok[log] = toks
        return self._tok[log]

    def key_at(self, i):
        import bisect
        k = bisect.bisect_right(self.cum, i)
        base = self.cum[k - 1] if k else 0
        return self.logs[k], self.tokens(self.logs[k])[i - base]


class KeyList:
    """an explicit key list (the gate's smoke: only keys whose frames exist)."""

    def __init__(self, keys):
        self.keys = list(keys)
        self.logs = sorted({k[0] for k in self.keys})
        self.total = len(self.keys)

    def __len__(self):
        return self.total

    def key_at(self, i):
        return self.keys[i]


class EpochStream:
    """AMENDMENT_2's sampler loop: `next()` returns the next batch of `dl`; when the epoch is exhausted it re-iterates `dl`, which draws a FRESH shuffle from the DataLoader's own generator
    (the seed's), so epoch e+1 is another permutation, still drop_last.  `epoch` counts completed epochs (0 during the first).  Nothing is skipped or repeated inside an epoch."""

    def __init__(self, dl):
        self.dl, self.epoch, self.it = dl, 0, iter(dl)

    def next(self):
        try:
            return next(self.it)
        except StopIteration:
            self.epoch += 1
            self.it = iter(self.dl)
            return next(self.it)


def present_keys(index: KeyIndex, fr, cams, limit_logs: int = 3) -> list:
    """keys of the first `limit_logs` logs (sorted) whose four camera frames all exist (the gate's smoke only)"""
    out, logs = [], 0
    for lg in index.logs:
        if not all(os.path.isdir(os.path.join(fr.root, lg, c)) for c in cams) or not fr.index.has_log(lg):
            continue

        def ok(t):
            try:
                return all(os.path.isfile(p) for p in fr.paths(lg, t))
            except (FileNotFoundError, KeyError):
                return False
        ks = [(lg, t) for t in index.tokens(lg) if ok(t)]
        if ks:
            out += ks
            logs += 1
        if logs >= limit_logs:
            break
    return out


# ============================================================================================ frames and calibration
class DbFrameIndex:
    """(log, token) -> the relative jpg of each camera, from the log's nuPlan DB: the camera `image` row nearest in time to the token's lidar_pc timestamp, refused beyond 120 ms
    (sh_lib.frame_names == planner.FrameResolver.resolve).  Per-log tables are read once."""

    def __init__(self, db_root, cams, max_dt_ms=120.0):
        self.root, self.cams, self.max_dt, self._c = db_root, tuple(cams), float(max_dt_ms), {}

    def db_path(self, log):
        for sub in ("", "trainval", "test", "mini"):
            p = os.path.join(self.root, sub, f"{log}.db")
            if os.path.exists(p):
                return p
        return None

    def has_log(self, log):
        return self.db_path(log) is not None

    def _load(self, log):
        import sqlite3
        p = self.db_path(log)
        if p is None:
            raise FileNotFoundError(f"no nuPlan DB for log {log} under {self.root}: its keys have no token -> frame map")
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
            cam = {}
            for ch in self.cams:
                row = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()
                rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (row[0],)).fetchall() if row else []
                cam[ch] = (np.array([r[0] for r in rs], np.int64), [r[1] for r in rs])
        finally:
            c.close()
        self._c[log] = (ts, cam)

    def names(self, log, token):
        if log not in self._c:
            self._load(log)
        ts, cam = self._c[log]
        t0, out = ts[token], []
        for ch in self.cams:
            a, nm = cam[ch]
            if a.size == 0:
                return None
            j = int(np.argmin(np.abs(a - t0)))
            if abs(int(a[j]) - t0) / 1000.0 > self.max_dt:
                return None
            out.append(nm[j])
        return out


class FrameIndexMiss(RuntimeError):
    """a (log, token) the --frame-index does not hold.  Deliberately NOT a KeyError / FileNotFoundError: present_keys() and friends must not turn it into a skipped key."""


class FileFrameIndex:
    """(log, token) -> the relative jpg of each camera, read from a `vdt_frame_index/1` file (OpenScene metadata's per-token `cams[c].data_path`; build_frame_index.py).  Same interface as DbFrameIndex.
    The file's BYTES must hash to `declared_sha256` (REFUSED otherwise); a log or token it does not hold raises FrameIndexMiss (REFUSED, never skipped)."""
    FORMAT = "vdt_frame_index/1"

    def __init__(self, path, declared_sha256, cams):
        raw = open(path, "rb").read()
        got = hashlib.sha256(raw).hexdigest()
        if got != declared_sha256:
            raise SystemExit(f"REFUSED: --frame-index {path} sha256 {got} is not the declared {declared_sha256}")
        d = json.loads(raw.decode("utf-8"))
        if d.get("format") != self.FORMAT:
            raise SystemExit(f"REFUSED: --frame-index {path} format {d.get('format')!r} is not {self.FORMAT!r}")
        have = list(d["cams"])
        if any(c not in have for c in cams):
            raise SystemExit(f"REFUSED: --frame-index cameras {have} do not hold the model's {list(cams)}")
        self.pos = [have.index(c) for c in cams]
        self.logs, self.sha256, self.cams = d["logs"], got, tuple(cams)

    def has_log(self, log):
        return log in self.logs

    def has_key(self, log, token):
        return token in self.logs.get(log, ())

    def names(self, log, token):
        if log not in self.logs:
            raise FrameIndexMiss(f"{log}: no entry in --frame-index: its keys have no token -> frame map (REFUSED, never skipped)")
        r = self.logs[log].get(token)
        if r is None:
            raise FrameIndexMiss(f"{log}/{token}: not in --frame-index (REFUSED, never skipped)")
        return [r[i] for i in self.pos]


def make_frame_index(cfg, cams):
    """the token -> frame map the run reads: exactly one of --db-root (nuPlan DBs) / --frame-index (+ its sha256)"""
    if bool(cfg.db_root) == bool(cfg.frame_index):
        raise SystemExit("REFUSED: name exactly one frame-map source: --db-root (nuPlan DBs) or --frame-index (+ --frame-index-sha256)")
    if cfg.frame_index:
        if not cfg.frame_index_sha256:
            raise SystemExit("REFUSED: --frame-index needs --frame-index-sha256 (the bytes are checked)")
        return FileFrameIndex(cfg.frame_index, cfg.frame_index_sha256, cams)
    if cfg.frame_index_sha256:
        raise SystemExit("REFUSED: --frame-index-sha256 without --frame-index")
    return DbFrameIndex(cfg.db_root, cams)


class FrameReader:
    def __init__(self, root, cams, img_h, img_w, index):
        self.root, self.cams, self.h, self.w, self.index = root, tuple(cams), int(img_h), int(img_w), index

    def paths(self, log, token):
        rel = self.index.names(log, token)
        if rel is None:
            raise FileNotFoundError(f"{log}/{token}: no camera frame within 120 ms in the log DB (a key without its frame is refused, never skipped)")
        return [os.path.join(self.root, r) for r in rel]

    def load(self, log, token):
        import cv2
        fr = []
        for p in self.paths(log, token):
            im = cv2.imread(p)
            if im is None:
                raise FileNotFoundError(f"frame missing or unreadable: {p} (a key without its frame is refused, never skipped)")
            im = cv2.resize(im, (self.w, self.h))[:, :, ::-1]
            fr.append(np.ascontiguousarray(im.astype(np.float32).transpose(2, 0, 1)) / 255.0)
        return np.stack(fr, 0)                                     # [n_cam, 3, H, W]


class CalibTable:
    def __init__(self, path, cams):
        d = json.load(open(path, encoding="utf-8"))
        self.logs, self.cams = d["logs"], tuple(cams)

    def get(self, log):
        r = self.logs[log]
        return np.asarray([r[c] for c in self.cams], dtype=np.float64)       # [n_cam, 16]


class VdtData(torch.utils.data.Dataset):
    """position i -> (img float32 [n_cam,3,H,W], calib float64 [n_cam,16] or [0], label int8 [160,128], valid bool).  Labels come from `src` (shuffled when the source was built so)."""

    def __init__(self, index, frames: FrameReader, calib, src):
        self.index, self.frames, self.calib, self.src = index, frames, calib, src

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        log, tok = self.index.key_at(int(i))
        img = torch.from_numpy(self.frames.load(log, tok))
        cal = torch.from_numpy(self.calib.get(log)) if self.calib is not None else torch.zeros(0, dtype=torch.float64)
        lab, valid = self.src.labels([(log, tok)])
        return img, cal, lab[0], valid[0]


# ============================================================================================ the trunk path
def visual_ctx(model, img, calib=None):
    """REFe.forward's `visual_ctx` (model.py:741-759) without the decoders: scene_proj(backbone(img) + pos3d).  img [B, N_cam, 3, H, W] or [B, 3, H, W]."""
    if img.dim() == 4:
        img = img.unsqueeze(1)
    B, N = img.shape[0], img.shape[1]
    if N != model.cfg.n_cameras:
        raise ValueError(f"the model is configured for {model.cfg.n_cameras} cameras, got {N}")
    tok = model.backbone(img.reshape(B * N, *img.shape[2:]))
    visual = tok.reshape(B, N * tok.shape[1], tok.shape[2])
    visual = visual + model._pos3d(img, N, calib)
    return model.scene_proj(visual)


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_trunk(cfg: VdtConfig, device, test_cfg=None):
    """`test_cfg` (a JSON of REFeConfig fields, from VDT_TEST_MODEL_CFG, gate mode only) lets test_vdt.py run the real build / smoke path on a tiny model."""
    from model import REFe, REFeConfig
    got = sha256_file(cfg.ckpt)
    if got != cfg.ckpt_sha256:
        raise SystemExit(f"REFUSED: {cfg.ckpt} sha256 {got} is not the declared --ckpt-sha256 {cfg.ckpt_sha256}")
    base = REFeConfig(**{**json.loads(test_cfg), **({"cameras": tuple(json.loads(test_cfg)["cameras"])} if test_cfg and "cameras" in json.loads(test_cfg) else {})}) if test_cfg else REFeConfig.for_backbone(cfg.backbone)
    mcfg = ckpt_io.config_for_checkpoint(base, cfg.ckpt)
    model = REFe(mcfg).to(device)
    meta: dict = {}
    ckpt_io.load_for_inference(model, cfg.ckpt, map_location=device, backbone=cfg.backbone, meta_out=meta)
    return freeze(model), meta, got


def cast_ctx(ctx):
    return ctx


# ============================================================================================ probes
def grad_probe(model, aux, batch, device, *, scope="all", detach=True, w_aux=None, mutate_head_detach=False):
    """One forward + backward of the head loss through the head's REAL input path.  Returns raw fields the gate re-judges (it never trusts an `ok`):
    head_grad_abs (sum |g| over the head's grads), head_n_with_grad / head_n, trunk_grad_abs_max / trunk_n_with_grad (probe params' .grad; None counts as 0.0).
    scope 'all' = every trunk parameter is armed (requires_grad True) so a leak could show anywhere; 'proj' = only scene_proj is armed and the backbone runs under no_grad (a ViT-L
    graph on 7,680 tokens does not fit this box's commit budget): recorded.  detach=False is the POSITIVE control: the same probe with the ctx left attached must give the armed trunk
    parameters a non-zero gradient, which proves the zero reading above it is a reading."""
    img, cal, lab, valid = (x.to(device) for x in batch)
    cal = cal if cal.numel() else None
    armed = [p for p in (model.parameters() if scope == "all" else model.scene_proj.parameters())]
    for p in armed:
        p.requires_grad_(True)
        p.grad = None
    aux.zero_grad(set_to_none=True)
    old_w = aux.w_aux
    if w_aux is not None:
        aux.w_aux = float(w_aux)
    try:
        if scope == "all":
            ctx = visual_ctx(model, img, cal)
        else:
            with torch.no_grad():
                im = img.unsqueeze(1) if img.dim() == 4 else img
                B, N = im.shape[:2]
                tok = model.backbone(im.reshape(B * N, *im.shape[2:]))
                visual = tok.reshape(B, N * tok.shape[1], tok.shape[2]) + model._pos3d(im, N, cal)
            ctx = model.scene_proj(visual)
        if detach and os.environ.get("VDT_MUTATE_TRUNK_LEAK") != "1":
            ctx = ctx.detach()
        logit, sdf = aux.predict(ctx)
        if mutate_head_detach or os.environ.get("VDT_MUTATE_DROP_LOSS") == "1":
            logit, sdf = logit.detach(), sdf.detach()
        l_aux, bce, hub = aux.loss(logit, sdf, lab, valid)
        tot = aux.combine(torch.zeros((), device=device), l_aux)
        if tot.requires_grad:
            tot.backward()
        hg = [p.grad for p in aux.head.parameters() if p.grad is not None]
        tg = [p.grad for p in armed if p.grad is not None]
        out = {"scope": scope, "detach": bool(detach), "w_aux": float(aux.w_aux), "bce": float(bce), "huber": float(hub),
               "head_n": sum(1 for _ in aux.head.parameters()), "head_n_with_grad": len(hg), "head_grad_abs": float(sum(g.abs().sum() for g in hg)) if hg else 0.0,
               "trunk_n_armed": len(armed), "trunk_n_with_grad": len(tg), "trunk_grad_abs_max": float(max((g.abs().max() for g in tg), default=torch.zeros(()))) if tg else 0.0}
    finally:
        aux.w_aux = old_w
        for p in armed:
            p.requires_grad_(False)
            p.grad = None
        aux.zero_grad(set_to_none=True)
    return out


def ctx_parity(model, img, calib, device):
    """G-EVAL's identity: the ctx this trainer feeds the head == the `visual_ctx` REFe.forward builds (the 2nd scene_proj call), bit for bit, same weights, same input."""
    img = img.to(device)
    calib = calib.to(device) if calib is not None and calib.numel() else None
    seen = []
    h = model.scene_proj.register_forward_hook(lambda m, i, o: seen.append(o.detach().clone()))
    try:
        B = img.shape[0]
        ego = torch.zeros(B, model.cfg.ego_dim, device=device)
        goal = torch.zeros(B, model.cfg.n_commands if model.cfg.nav_mode != "goal" else 2 * model.cfg.n_goal_points, device=device)
        with torch.no_grad():
            model(img, ego, goal, calib=calib)
    finally:
        h.remove()
    with torch.no_grad():
        mine = visual_ctx(model, img, calib)
        if os.environ.get("VDT_MUTATE_CTX_TAP") == "1":
            mine = mine.flip(1)
    return {"n_scene_proj_calls": len(seen), "max_abs_diff": float((seen[1] - mine).abs().max()) if len(seen) == 2 else float("nan"), "shape": list(mine.shape)}


# ============================================================================================ run
def require_token(argv):
    import gate_token as GT
    import vdt_gate as VDG
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile refe_vdt_s0|_s1|_shuf` first (CLAUDE.md, PI 2026-09-26)")
    prof = VDG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, info = GT.verify_token(tok, list(argv), HERE.parent, key=key, profile=prof, data_flags=VDG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": sha256_file(tok), "profile": prof}


def run(argv: list, _model=None, _store_pins=None) -> int:
    """`_model` / `_store_pins` are for test_vdt.py only (a tiny REFe; a synthetic store's pinned sha256 / key count)."""
    a = build_parser().parse_args(argv)
    cfg = build_config(a)
    gate_mode = bool(cfg.smoke_steps or cfg.build_only)
    arm = os.environ.get(ARM_ENV) if gate_mode else None
    if not gate_mode:
        live = sorted(k for k in os.environ if k.startswith(("VDT_MUTATE_", "VDT_TEST_")))
        if live:
            raise SystemExit(f"REFUSED: a deliberate-regression switch is set ({live}): a training launch never runs under one")
        if os.environ.get(ARM_ENV):
            raise SystemExit(f"REFUSED: a regression arm is active ({os.environ[ARM_ENV]}): a training launch never runs under one")
        for f, v in (("--batch", cfg.batch), ("--accum", cfg.accum), ("--epochs", cfg.epochs), ("--lr", cfg.lr), ("--w-aux", cfg.w_aux), ("--warmup", cfg.warmup), ("--aux-depth", cfg.aux_depth)):
            if not v > 0:
                raise SystemExit(f"REFUSED: {f} is {v}: a recipe lever whose default disables it must be NAMED in the argv (the 2026-09-10/11 class)")
        if cfg.smoke_batch:
            raise SystemExit("REFUSED: --smoke-batch is a gate-only control")
        tok = require_token(argv)
    else:
        tok = None
    batch = cfg.smoke_batch or cfg.batch if cfg.smoke_steps else cfg.batch
    if min(batch, cfg.accum, cfg.epochs, cfg.max_updates, cfg.aux_depth) <= 0:
        raise SystemExit("REFUSED: batch / accum / epochs / max-updates / aux-depth must be positive")
    if cfg.aux_tap != "visual" or cfg.aux_feed != "off":
        raise SystemExit("REFUSED: this trainer feeds the head visual_ctx and no scorer: --aux-tap scene / --aux-feed on are not built here (card section 3: tap visual, feed off)")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"REFUSED: --out {out} is not empty (a run never writes over another)")
    device = torch.device("cuda" if torch.cuda.is_available() and not gate_mode else "cpu")
    torch.manual_seed(cfg.seed)

    # ---- the frozen trunk ---------------------------------------------------------------------------------------------------
    if _model is None:
        model, meta, ckpt_sha = load_trunk(cfg, device, os.environ.get("VDT_TEST_MODEL_CFG") if gate_mode else None)
    else:
        model, meta, ckpt_sha = freeze(_model.to(device)), {"per_sample_calib": False}, cfg.ckpt_sha256
    trunk_before = state_sha256(model)
    trunk_params = list(model.parameters())

    # ---- the labels and keys: HC40 and navtest never reach the head ----------------------------------------------------------
    excl = read_list(cfg.exclude_logs, cfg.exclude_sha256)
    incl = read_list(cfg.include_logs, cfg.include_sha256)
    pins = json.loads(os.environ["VDT_TEST_STORE_PINS"]) if (gate_mode and os.environ.get("VDT_TEST_STORE_PINS")) else (_store_pins or {})
    mf = json.load(open(os.path.join(cfg.labels, "manifest.json"), encoding="utf-8"))
    store_logs = {rel[len("shards/"):-len(".aux1")] for rel in mf["files"]}
    blocked = sorted(store_logs - set(incl))                       # HC40 + every store log outside POOL50: no label of these is ever readable
    if arm == "vdt_dvb_include_ignored":                           # deliberate regression: --include-logs read but not applied (the pre-AMENDMENT-2 pool)
        blocked = sorted(set(excl) & store_logs)
    src = VdtLabelSource(cfg.labels, blocked, shuffle_seed=(cfg.shuffle_seed if cfg.shuffle_seed >= 0 else None), **pins)
    nt = json.load(open(os.path.join(cfg.navtest_store, "manifest.json"), encoding="utf-8"))
    nt_logs = {rel[len("shards/"):-len(".aux1")] for rel in nt["files"]}
    index = KeyIndex(src, blocked if os.environ.get("VDT_MUTATE_NOEXCLUDE") != "1" or not gate_mode else ())
    audit = {"exclude_logs": len(excl), "exclude_logs_in_store": len(set(excl) & store_logs), "store_keys": int(sum(int(e["n"]) for e in src._files.values())),
             "store_keys_in_excluded_logs": int(sum(int(src._files[f"shards/{lg}.aux1"]["n"]) for lg in set(excl) & store_logs)), "pool_keys": len(index),
             "pool_logs_in_excluded": len(set(index.logs) & set(excl)), "navtest_logs": len(nt_logs), "pool_logs_in_navtest": len(set(index.logs) & nt_logs),
             "include_logs": len(incl), "include_logs_in_store": len(set(incl) & store_logs), "include_logs_in_excluded": len(set(incl) & set(excl)), "include_logs_in_navtest": len(set(incl) & nt_logs),
             "pool_logs_outside_include": len(set(index.logs) - set(incl)), "include_logs_missing_from_pool": len(set(incl) - set(index.logs)),
             "store_keys_blocked": int(sum(int(src._files[f"shards/{lg}.aux1"]["n"]) for lg in set(blocked)))}
    audit["pool_keys_expected"] = audit["store_keys"] - audit["store_keys_blocked"]
    # ---- the token -> frame map (B1b): a --frame-index must hold EVERY training key; a hole is refused, never skipped -------------------------------
    fidx = make_frame_index(cfg, tuple(model.cfg.cameras))
    if isinstance(fidx, FileFrameIndex):
        if arm == "vdt_dvb_index_key_dropped":                      # deliberate regression: the index silently lacks one training key
            lg0 = index.logs[0]
            fidx.logs[lg0] = {t: v for t, v in fidx.logs[lg0].items() if t != index.tokens(lg0)[0]}
        miss_logs = [lg for lg in index.logs if not fidx.has_log(lg)]
        miss_keys = sum(index.n[lg] if not fidx.has_log(lg) else sum(1 for t in index.tokens(lg) if not fidx.has_key(lg, t)) for lg in index.logs)
        audit.update({"frame_source": "index", "frame_index_sha256": ("0" * 64 if arm == "vdt_dvb_index_sha_unbound" else fidx.sha256), "frame_index_logs": len(fidx.logs),
                      "frame_index_logs_missing": len(miss_logs), "frame_index_keys_missing": int(miss_keys)})
        if (miss_keys or miss_logs) and not gate_mode:
            raise SystemExit(f"REFUSED: --frame-index lacks {miss_keys} training keys ({len(miss_logs)} whole logs): a key without its frame map is refused, never skipped")
    else:
        audit.update({"frame_source": "db", "frame_index_sha256": None, "frame_index_logs": None, "frame_index_logs_missing": None, "frame_index_keys_missing": None})
    if audit["pool_logs_in_excluded"] or audit["pool_logs_in_navtest"] or audit["exclude_logs_in_store"] != len(excl) or audit["pool_keys"] != audit["pool_keys_expected"] \
            or audit["include_logs_in_store"] != len(incl) or audit["include_logs_in_excluded"] or audit["include_logs_in_navtest"] or audit["pool_logs_outside_include"] or audit["include_logs_missing_from_pool"]:
        if not gate_mode:
            raise SystemExit(f"REFUSED: exclusion audit failed: {audit}")
    shuf = {"seed": cfg.shuffle_seed if cfg.shuffle_seed >= 0 else None}
    if cfg.shuffle_seed >= 0:
        km = src.key_map()
        if arm == "vdt_dvb_shuf_fixed_point":
            k0 = next(iter(km))
            km[k0] = k0
        train_keys = {k for k in km}
        shuf.update({"keys": len(km), "fixed_points": sum(1 for k, v in km.items() if k == v), "domain_has_excluded": sum(1 for k in km if k[0] not in set(incl)),
                     "range_has_excluded": sum(1 for v in km.values() if v[0] not in set(incl)), "range_has_navtest": sum(1 for v in km.values() if v[0] in nt_logs),
                     "domain_equals_pool": len(train_keys) == len(index)})

    # ---- the head and its optimiser -------------------------------------------------------------------------------------------
    acfg = AUX.AuxDrivableConfig(tap=cfg.aux_tap, depth=cfg.aux_depth, feed=cfg.aux_feed, w_aux=cfg.w_aux, seed=cfg.seed)
    aux = AUX.AuxDrivable(acfg).to(device)
    lr_built = cfg.lr * (2.0 if arm == "vdt_dvb_lr_drift" else 1.0)
    opt = torch.optim.AdamW(list(aux.head.parameters()), lr=lr_built, weight_decay=WEIGHT_DECAY)
    epochs_built = 1 if arm == "vdt_dvb_epochs_drift" else cfg.epochs      # deliberate regression: the sampler plan is built for 1 epoch although the argv says more
    steps_epoch = len(index) // batch
    total = min(cfg.max_updates, int(math.ceil(len(index) / batch * epochs_built / cfg.accum)))
    if cfg.smoke_steps:
        total = cfg.smoke_steps
    if not cfg.smoke_steps and cfg.max_updates * cfg.accum > steps_epoch * epochs_built and arm != "vdt_dvb_epochs_drift":
        raise SystemExit(f"REFUSED: {cfg.max_updates} updates x accum {cfg.accum} exceed {cfg.epochs} drop_last epoch(s) of {steps_epoch} batches")
    trunk_ids = {id(p) for p in trunk_params}
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    built = {"tool": TOOL, "seed": cfg.seed, "max_updates": cfg.max_updates, "total_updates": total, "batch": cfg.batch, "accum": cfg.accum, "epochs": epochs_built,
             "lr": [g["lr"] for g in opt.param_groups], "warmup": cfg.warmup, "w_aux": aux.w_aux, "tap": acfg.tap, "depth": len(aux.head.blocks), "feed": "on" if aux.feed is not None else "off",
             "cell": aux.head.cell, "optimizer": type(opt).__name__, "weight_decay": [g["weight_decay"] for g in opt.param_groups], "betas": [list(g["betas"]) for g in opt.param_groups],
             "head_params": sum(p.numel() for p in aux.head.parameters()), "head_params_in_optimiser": sum(p.numel() for g in opt.param_groups for p in g["params"]),
             "trunk_params_in_optimiser": len(trunk_ids & opt_ids), "trunk_params_requiring_grad": sum(1 for p in trunk_params if p.requires_grad),
             "ckpt_sha256": ckpt_sha, "trunk_state_sha256": trunk_before, "exclude_sha256": hashlib.sha256(open(cfg.exclude_logs, "rb").read()).hexdigest(), "include_sha256": hashlib.sha256(open(cfg.include_logs, "rb").read()).hexdigest(),
             "store_sha256": src.manifest["store_sha256"], "audit": audit, "shuffle": shuf, "gate_mode": "build" if cfg.build_only else ("smoke" if cfg.smoke_steps else None), "arm": arm,
             "sampler": {"kind": "DataLoader(shuffle=True, generator=manual_seed(seed), drop_last=True), re-iterated per epoch (EpochStream)", "n_keys": len(index), "steps_per_epoch": steps_epoch,
                         "epochs_declared": epochs_built, "batches_available": steps_epoch * epochs_built // cfg.accum, "updates_reachable": steps_epoch * epochs_built // cfg.accum >= cfg.max_updates},
             "per_sample_calib": bool(meta.get("per_sample_calib")), "n_cameras": model.cfg.n_cameras}
    (out / "built.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    if cfg.build_only:
        print("ZZVDT_BUILD_OK", flush=True)
        return 0

    # ---- data -----------------------------------------------------------------------------------------------------------------
    cams = tuple(model.cfg.cameras)
    calib = CalibTable(cfg.calib, cams) if (meta.get("per_sample_calib") and cfg.calib) else None
    if meta.get("per_sample_calib") and calib is None:
        raise SystemExit("REFUSED: the checkpoint was trained per-sample (meta.per_sample_calib) and --calib is not named: it must not be fed the baked rig")
    fr = FrameReader(cfg.frames, cams, model.cfg.img_h, model.cfg.img_w, fidx)
    train_index = KeyList(present_keys(index, fr, cams)) if cfg.smoke_steps else index
    if not len(train_index) >= batch:
        raise SystemExit(f"REFUSED: {len(train_index)} training keys with frames, batch {batch}")
    ds = VdtData(train_index, fr, calib, src)
    g = torch.Generator().manual_seed(cfg.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, generator=g, num_workers=cfg.workers, drop_last=True)
    log_p = out / ("smoke.jsonl" if cfg.smoke_steps else "vdt.jsonl")

    def log(row):
        row["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    log({"event": "data", **{k: v for k, v in built.items() if k not in ("audit", "shuffle")}, "audit": audit, "shuffle": shuf, "train_keys": len(train_index), "device": str(device)})
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext

    def save(upd):
        p = out / "aux_drv.pt"
        head_sd = aux.head.state_dict()
        if arm == "vdt_ckpt_head_dropped":
            head_sd = {k: (v * 0 if i == 0 else v) for i, (k, v) in enumerate(head_sd.items())}
        ckpt_io.atomic_save({"format": FORMAT, "head": head_sd, "feed": None, "opt": opt.state_dict(), "update": upd,
                             "meta": {"config": {k: getattr(acfg, k) for k in acfg.__dataclass_fields__}, "store_sha256": built["store_sha256"], "frames": audit["pool_keys"],
                                      "shuffle_seed": shuf["seed"], "head_file": "aux_drv.pt", "ckpt_sha256": ckpt_sha, "exclude_sha256": built["exclude_sha256"], "include_sha256": built["include_sha256"], "tool": TOOL, "seed": cfg.seed}}, str(p))
        return p

    # ---- the real-data probes (smoke: the gate's G-LIVE / G-EVAL read them) ------------------------------------------------------
    probe, first = None, None
    if cfg.smoke_steps:
        first = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)))
        scope = "all" if sum(p.numel() for p in trunk_params) < 50_000_000 else "proj"
        pr = {"live": grad_probe(model, aux, first, device, scope=scope, mutate_head_detach=(arm == "vdt_live_head_detached")),
              "zero_w": grad_probe(model, aux, first, device, scope=scope, w_aux=0.0), "positive_control": grad_probe(model, aux, first, device, scope=scope, detach=False)}
        pr["ctx_parity"] = ctx_parity(model, first[0][:2], first[1][:2], device)
        probe = pr
        log({"event": "probe", **pr})

    t0 = time.time()
    model.eval()
    upd, micro = 0, 0
    acc = {"bce": 0.0, "huber": 0.0, "n": 0}
    stream = EpochStream(dl)
    metrics = []
    while upd < total:
        batch_t = stream.next()
        if first is None:
            first = tuple(x.clone() for x in batch_t)
        img, cal, lab, valid = (x.to(device) for x in batch_t)
        with torch.no_grad(), amp():
            ctx = visual_ctx(model, img, cal if cal.numel() else None)
        with amp():
            logit, sdf = aux.predict(ctx)
        if arm == "vdt_live_head_detached":
            logit, sdf = logit.detach(), sdf.detach()
        l_aux, bce, hub = aux.loss(logit, sdf, lab, valid)
        tot = aux.combine(torch.zeros((), device=device), l_aux) / cfg.accum
        if tot.requires_grad:
            tot.backward()
        acc["bce"] += float(bce); acc["huber"] += float(hub); acc["n"] += 1
        micro += 1
        if micro % cfg.accum:
            continue
        hg = float(sum(p.grad.abs().sum() for p in aux.head.parameters() if p.grad is not None))
        torch.nn.utils.clip_grad_norm_(aux.head.parameters(), CLIP)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(upd, cfg.lr, cfg.warmup, total) * (2.0 if arm == "vdt_dvb_lr_drift" else 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        upd += 1
        row = {"event": "train", "step": upd, "bce": acc["bce"] / acc["n"], "huber": acc["huber"] / acc["n"], "loss": (acc["bce"] + acc["huber"]) / acc["n"],
               "head_grad_abs": hg, "epoch": stream.epoch, "lr": opt.param_groups[0]["lr"], "s_per_update": (time.time() - t0) / upd}
        acc = {"bce": 0.0, "huber": 0.0, "n": 0}
        metrics.append(row)
        if cfg.smoke_steps or upd % 100 == 0 or upd == total:
            log(row)
        if not cfg.smoke_steps and upd % 1000 == 0:
            save(upd)
    if os.environ.get("VDT_MUTATE_TRUNK_DRIFT") == "1" and gate_mode:
        next(model.parameters()).data.add_(1e-3)
    trunk_after = state_sha256(model)
    p = save(upd)
    # the in-memory head's output on the probe ctx, for G-EVAL / G-CKPT (a head rebuilt from the saved file must reproduce it exactly)
    aux.head.eval()                    # the readers (aux_navtest_forward, G-EVAL, G-CKPT) run the head in eval mode: nn.MultiheadAttention takes a fused kernel there that is not bit-equal to train mode
    with torch.no_grad():
        pctx = visual_ctx(model, first[0][:2].to(device), first[1][:2].to(device) if first[1].numel() else None)
        lg, sd = aux.predict(pctx)
    aux.head.train()
    np.savez(out / "probe.npz", ctx_in=pctx.cpu().numpy(), logit=lg.float().cpu().numpy(), sdf=sd.float().cpu().numpy())
    done = {"updates": upd, "trunk_state_sha256_before": trunk_before, "trunk_state_sha256_after": trunk_after, "trunk_unchanged": trunk_before == trunk_after, "epochs_completed": stream.epoch,
            "aux_drv_sha256": sha256_file(p), "seconds": time.time() - t0, "token": tok, "probe": probe}
    (out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print(f"ZZVDT_TRAIN_DONE updates {upd} trunk_unchanged {done['trunk_unchanged']}", flush=True)
    return 0 if done["trunk_unchanged"] else 3


def main(argv=None) -> int:
    return run(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
