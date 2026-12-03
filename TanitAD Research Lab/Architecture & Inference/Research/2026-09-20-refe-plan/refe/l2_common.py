#!/usr/bin/env python3
"""LEVEL 2 (PREREG_LEVEL2.md, sha fb33a40a): shared pieces.  Parent machinery is IMPORTED, never edited or re-implemented:
  safehead_data (D)   cache contract, agg32 / select (float32), cv_folds, leak_problems, sha256_file
  safehead_cvm  (CVM) the cv5m rule: build_table / decide / recheck (p5c_read.Boot, 10,000 draws, seed 20260927)
  safehead_train      qfocal_terms (DATA-SCALE's quality focal loss, gamma flag)
  model (REFe)        C1's own score_trajectories modules (score_q_mlp, score_dec, score_head)

WHERE THE PARENT LIVES.  `L2_PARENT` (env) = a directory with  refe/{model,ckpt_io,safehead_*}.py  and  eval/p5c_read.py.  Default = ./_parent next to this file, which holds READ-ONLY
exports of the parent files from tip 8700f52c (git cat-file, not edited).  The MM may point L2_PARENT at a tip export instead; the files are the same blobs.
Nothing here touches CUDA unless a caller moves tensors there.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = Path(os.environ.get("L2_PARENT", str(HERE / "_parent"))).resolve()
_PATHS = (HERE,) if (HERE / "safehead_data.py").is_file() else (PARENT / "refe", PARENT / "eval", HERE)     # landed beside safehead_data.py (refe/): nothing else is needed
for _p in _PATHS:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import safehead_data as D  # noqa: E402  (the cache contract + agg32 / select / cv_folds)

# p5c_read (Boot) is imported by safehead_cvm from <refe>/../eval/p5c/p5c_read.py : the export keeps that relative layout.

PREREG_SHA_PREFIX = "fb33a40a"
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
N_PROP, N_OUT = D.N_PROP, D.N_OUT
LABEL_OF_ROW = D.ROW_LABEL_ALL                      # {0: tr_nc, 1: tr_dac, 2: tr_ep, 3: tr_ttc, 4: tr_c, 5: tr_ddc}  (the six output rows of C1's score_head)
ROW_LABELS = tuple(LABEL_OF_ROW[r] for r in range(N_OUT))
N_FOLDS = 5
SAVE_STEPS = (0, 250, 500, 1000, 2000)
RED_SEED = 20261127
SCORER_MODULES = ("score_q_mlp", "score_dec", "score_head")
ARMS = {"s0": {"seed": 0, "red": False}, "s1": {"seed": 1, "red": False}, "red": {"seed": 0, "red": True}}   # PREREG §3 Arms


def sha256_file(p, chunk: int = 1 << 22) -> str:
    return D.sha256_file(p)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def clear_model_caches(model) -> int:
    """AMENDMENT 3: empty every dict cache on every module; -> the number of entries dropped.
    model.py keys _pos3d_cache on the INPUT dtype and the rig, not on the autocast state (model.py:621/639): a frustum built under bf16 autocast
    (its `cam_pts @ R.T`, model.py:672, runs in bf16) is reused by every later fp32 forward of the same instance.  MEASURED on the tiny real REFe
    (level2/diag_route/POS3D_CPU_MECH.json): fp32-after-bf16 != fresh fp32, and clearing restores bit-exactness."""
    n = 0
    for m in model.modules():
        for k, v in vars(m).items():
            if "cache" in k.lower() and isinstance(v, dict):
                n += len(v)
                v.clear()
    return n


def spread_rows(pool, n: int = 16, n_folds: int = N_FOLDS):
    """AMENDMENT 3: the CTRL-PASS fixture spanning EVERY fold (the first rows of each fold in pool order; 16 over 5 folds = 4,3,3,3,3), so every fold
    model trains on its own subset.  The built fixture (the first 16 sorted rows) is ALL fold 0: its f0 models never update."""
    per = [n // n_folds + (1 if f < n % n_folds else 0) for f in range(n_folds)]
    out = []
    for f in range(n_folds):
        out += [i for i in range(pool.n) if int(pool.fold[i]) == f][:per[f]]
    if len(out) != n:
        raise ValueError(f"spread_rows: {len(out)} rows, want {n} (a fold has too few rows)")
    return np.asarray(out, dtype=np.int64)


def state_sha256(module) -> str:
    """sha256 over a module's state_dict in sorted-key order (tensor bytes, shape and dtype named): the CTRL-FROZEN 'trunk state before == after'."""
    import torch
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ Sattolo derangement (CTRL-RED)
def sattolo(n: int, seed: int) -> np.ndarray:
    """A uniformly random n-CYCLE permutation (Sattolo 1986): no fixed point for n >= 2.  perm[i] = the token whose label set token i receives."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2")
    rng = np.random.default_rng(seed)
    a = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))                  # 0 <= j < i  (NOT j <= i: that would be Fisher-Yates and permit fixed points)
        a[i], a[j] = a[j], a[i]
    return a


# ------------------------------------------------------------------------------------------ the scorer copy (what trains)
class ScorerCopy:
    """A trainable copy of C1's three scorer modules.  forward == REFe.score_trajectories, line for line (model.py:699-709): score_q_mlp(trajs.flatten(2)) -> score_dec blocks (cross-attending
    the visual context) -> score_head.  Holds ONLY these three modules, so no trunk parameter can enter an optimiser through it (CTRL-FROZEN)."""

    def __init__(self, model):
        import torch
        self.torch = torch
        self.mods = torch.nn.ModuleDict({k: copy.deepcopy(getattr(model, k)) for k in SCORER_MODULES})
        for p in self.mods.parameters():
            p.requires_grad_(True)

    def parameters(self):
        return self.mods.parameters()

    def named_parameters(self):
        return self.mods.named_parameters()

    def train(self):
        self.mods.train()
        return self

    def eval(self):
        self.mods.eval()
        return self

    def __call__(self, trajs, sctx):
        s = self.mods["score_q_mlp"](trajs.flatten(2))
        for blk in self.mods["score_dec"]:
            s = blk(s, sctx)
        return self.mods["score_head"](s)

    def state_dict(self):
        return {k: v.detach().clone() for k, v in self.mods.state_dict().items()}

    def load_state_dict(self, sd):
        self.mods.load_state_dict(sd)


def trunk_visual_ctx(model, img, calib=None):
    """REFe.forward's `visual_ctx` (model.py:741-759) without the decoders: scene_proj(backbone(img) + pos3d).  img [B, N_cam, 3, H, W].  Same arithmetic as
    vdt_train.visual_ctx (vdactrk) / vagt_train, which the VAGT run used.  Under no_grad by the CALLER (frozen trunk, detached input)."""
    if img.dim() == 4:
        img = img.unsqueeze(1)
    B, N = img.shape[0], img.shape[1]
    if N != model.cfg.n_cameras:
        raise ValueError(f"the model is configured for {model.cfg.n_cameras} cameras, got {N}")
    tok = model.backbone(img.reshape(B * N, *img.shape[2:]))
    visual = tok.reshape(B, N * tok.shape[1], tok.shape[2])
    visual = visual + model._pos3d(img, N, calib)
    return model.scene_proj(visual)


def freeze_trunk(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ------------------------------------------------------------------------------------------ the sealed pool
class Pool:
    """The sealed index_l2 plus ONLY the arrays Level 2 needs (props, logits, the six tracked labels, pick).  `s` is never loaded (Level 2 recomputes it).  Memory: ~20 KB / token."""

    def __init__(self, index_csv, *, verify_sha: bool = True, limit=None):
        import csv
        rows = list(csv.DictReader(open(index_csv, newline="", encoding="utf-8")))
        if not rows:
            raise D.ContractError(f"{index_csv}: empty")
        need = {"token", "log", "split", "file", "sha256", "fold", "oos", "frames", "src"}
        if need - set(rows[0]):
            raise D.ContractError(f"{index_csv} is not an index_l2 (lacks {sorted(need - set(rows[0]))})")
        if len({r["token"] for r in rows}) != len(rows):
            raise D.ContractError("duplicate tokens in index_l2")
        rows.sort(key=lambda r: (r["log"], r["token"]))                         # canonical pool order: sorted by (log, token); CTRL-REPRO's 'first 300 sorted tokens'
        if limit:
            rows = rows[:int(limit)]
        self.rows = rows
        self.n = len(rows)
        self.token = np.array([r["token"] for r in rows])
        self.log = np.array([r["log"] for r in rows])
        self.fold = np.array([int(r["fold"]) for r in rows], np.int64)
        self.oos = np.array([int(r["oos"]) for r in rows], np.int64)
        self.frames = [r["frames"].split("|") for r in rows]
        self.props = np.zeros((self.n, N_PROP, 20, 3), np.float32)
        self.logits = np.zeros((self.n, N_PROP, N_OUT), np.float32)
        self.pick = np.zeros(self.n, np.int64)
        self.lab = {k: np.zeros((self.n, N_PROP), np.float32) for k in ROW_LABELS + ("tr_pdms",)}
        by_file: dict = {}
        for i, r in enumerate(rows):
            by_file.setdefault(r["file"], []).append(i)
        for f, idxs in by_file.items():
            if verify_sha and sha256_file(f) != rows[idxs[0]]["sha256"]:
                raise D.ContractError(f"{f}: sha256 differs from the sealed index_l2 (the cache changed after sealing)")
            z = np.load(f, allow_pickle=False)
            tk = {str(t): j for j, t in enumerate(z["token"].astype(str))}
            for i in idxs:
                if self.token[i] not in tk:
                    raise D.ContractError(f"token {self.token[i]} is not in {f}")
            sel = np.array([tk[self.token[i]] for i in idxs])
            ii = np.array(idxs)
            self.props[ii] = z["props"][sel]
            self.logits[ii] = z["logits"][sel]
            self.pick[ii] = z["pick"][sel]
            for k in self.lab:
                self.lab[k][ii] = z[k][sel]
        if not (D.select(self.logits) == self.pick).all():
            raise D.ContractError("CTRL-S: argmax agg32(cached logits) != cached pick (the cache is not C1's planner rule)")

    def label_array(self) -> np.ndarray:
        """[N, 64, 6] in C1's score_head row order (nc, dac, ep, ttc, c, ddc)."""
        return np.stack([self.lab[k] for k in ROW_LABELS], -1).astype(np.float32)


# ------------------------------------------------------------------------------------------ frames + calibration (real run)
class FrameLoader:
    """frames of one token -> float32 [4, 3, H, W] in C1's camera order, EXACTLY vdt_train.FrameReader.load: cv2.imread, cv2.resize((W, H)), BGR->RGB, /255.
    `paths` is the index_l2 `frames` column (absolute paths, one per camera in `cams` order)."""

    def __init__(self, img_h: int, img_w: int, cams=CAMS):
        self.h, self.w, self.cams = int(img_h), int(img_w), tuple(cams)

    def load(self, paths):
        import cv2
        out = []
        for p in paths:
            im = cv2.imread(p)
            if im is None:
                raise FileNotFoundError(f"frame missing or unreadable: {p}")
            im = cv2.resize(im, (self.w, self.h))[:, :, ::-1]
            out.append(np.ascontiguousarray(im.astype(np.float32).transpose(2, 0, 1)) / 255.0)
        return np.stack(out, 0)


class CalibTable:
    """per-log rig, [n_cam, 16] in calib_table.FIELDS order (vdt_train.CalibTable)."""

    def __init__(self, path, cams=CAMS):
        d = json.load(open(path, encoding="utf-8"))
        self.logs, self.cams = d["logs"], tuple(cams)

    def get(self, log):
        r = self.logs[log]
        return np.asarray([r[c] for c in self.cams], dtype=np.float64)


def load_c1(ckpt: str, ckpt_sha256: str, device: str = "cpu", test_cfg: str | None = None):
    """C1 exactly as vdt_train.load_trunk builds it (sha256 pinned; config_for_checkpoint; ckpt_io.load_for_inference).  `test_cfg` (JSON of REFeConfig fields) is for tests only."""
    import torch  # noqa: F401
    from model import REFe, REFeConfig
    import ckpt_io
    got = sha256_file(ckpt)
    if got != ckpt_sha256:
        raise SystemExit(f"REFUSED: {ckpt} sha256 {got} is not the declared --ckpt-sha256 {ckpt_sha256}")
    base = REFeConfig.for_backbone("vitl16")
    mcfg = ckpt_io.config_for_checkpoint(base, ckpt)
    model = REFe(mcfg).to(device)
    meta: dict = {}
    ckpt_io.load_for_inference(model, ckpt, map_location=device, backbone="vitl16", meta_out=meta)
    return freeze_trunk(model), meta


# ---- TF32 (PREREG_LEVEL2 AMENDMENT 2): the numeric mode of the frozen trunk's convolutions / matmuls, REQUIRED by every entry point that runs the trunk (no default decides it)
TF32_MODES = ("on", "off")


def read_tf32() -> dict:
    """The flags AS TORCH HOLDS THEM now (read back, never echoed from argv)."""
    import torch
    return {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32), "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)}


def expected_tf32(mode: str) -> dict:
    """What `--tf32 <mode>` means.  off = BOTH torch flags False.  on = the torch defaults made EXPLICIT: cudnn True (the ViT patch-embedding conv runs in TF32), matmul False (MEASURED in the VAGT dump process,
    PK/raw/2026-11-29-vagt/dump/diag/ctx_diag_cuda.json)."""
    if mode not in TF32_MODES:
        raise SystemExit(f"REFUSED: --tf32 {mode!r} is not one of {TF32_MODES}")
    return {"cudnn_allow_tf32": mode == "on", "matmul_allow_tf32": False}


def apply_tf32(mode: str) -> dict:
    """Set both flags for `mode`, read them back, and REFUSE if torch does not hold what was asked.  Call it at process start, BEFORE the model is built and before any forward.  -> the read-back flags."""
    import torch
    want = expected_tf32(mode)
    torch.backends.cudnn.allow_tf32 = want["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = want["matmul_allow_tf32"]
    got = read_tf32()
    if got != want:
        raise SystemExit(f"REFUSED: --tf32 {mode} asked for {want}, torch holds {got}")
    return got
