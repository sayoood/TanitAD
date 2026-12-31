#!/usr/bin/env python3
"""VAGT-TRK head trainer (B-stage): the agent head (agent_head.VagtHead) on C1's frozen visual_ctx.  CPU-buildable; a real run needs the GPU,
a PI go and a launch-gate token (see patches/ and vagt_gate.py) -- this file never launches anything long by itself.

REUSES vdt_train.py (imported, NOT edited): EpochStream, FrameReader / FileFrameIndex / make_frame_index, CalibTable, visual_ctx, load_trunk, freeze,
state_sha256, sha256_file, read_list, lr_at and the recipe constants.  The label source is the agent label store through vagt_labels (one read function).

Vision-only: the head's single input is `visual_ctx` (vagt_paths / agent_head).  Labels may use anything.

Every lever is a `--vagt-*` flag and NONE has a default that disables it: a recipe lever must be NAMED in the argv (the 2026-09-10/11 class).
Gate-only controls (`--vagt-smoke-*`, `--vagt-build-only`) are forbidden in a launch argv; a regression arm (TANITAD_GATE_ARM / VAGT_MUTATE_*) never runs in one.

    CUDA_VISIBLE_DEVICES=-1 python vagt_train.py <flags> --vagt-smoke-steps 20 ...     # gate smoke (CPU)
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
import vagt_paths  # noqa: E402

vagt_paths.ensure_paths()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import agent_head as AH  # noqa: E402
import vagt_labels as VL  # noqa: E402
import vdt_train as VT  # noqa: E402  (REUSED, never edited)

TOOL = "vagt_train/1"
ARM_ENV = "TANITAD_GATE_ARM"
TOKEN_ENV = "TANITAD_VAGT_GATE_TOKEN"
FORMAT = "vagt_head/1"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--vagt-ckpt", required=True, help="C1's model_final.pt (the frozen trunk)")
    a("--vagt-ckpt-sha256", required=True)
    a("--vagt-labels", required=True, help="agent label store dir (<log>.npz); the store is read ONLY through vagt_labels.read_log")
    a("--vagt-exclude-logs", required=True, help="HC40.txt: the head never sees these logs' labels in training")
    a("--vagt-exclude-sha256", required=True)
    a("--vagt-include-logs", required=True, help="POOL50_logs.txt: the logs the head trains on")
    a("--vagt-include-sha256", required=True)
    a("--vagt-frames", required=True, help="<root>/<log>/<CAM>/<hash>.jpg")
    a("--vagt-frame-index", required=True, help="a vdt_frame_index/1 JSON (build_frame_index.py)")
    a("--vagt-frame-index-sha256", required=True)
    a("--vagt-calib", default="", help="calib_table.json (needed when the checkpoint's meta says per_sample_calib)")
    a("--vagt-out", required=True)
    a("--vagt-seed", type=int, required=True)
    a("--vagt-max-updates", type=int, required=True)
    a("--vagt-batch", type=int, required=True)
    a("--vagt-accum", type=int, required=True)
    a("--vagt-epochs", type=int, required=True)
    a("--vagt-lr", type=float, required=True)
    a("--vagt-warmup", type=int, required=True)
    a("--vagt-ctx-dim", type=int, required=True, help="the head's ctx width; must equal the trunk's scene_proj output (built check)")
    a("--vagt-width", type=int, required=True)
    a("--vagt-heads", type=int, required=True)
    a("--vagt-depth", type=int, required=True)
    a("--vagt-queries", type=int, required=True)
    a("--vagt-fut-steps", type=int, required=True, help="0: box + velocity (CV forecast downstream); 8: + 8 x (dx, dy, dyaw) at 0.5 s. No default: it must be named.")
    a("--vagt-fut-source", required=True, choices=("obs", "scorer"), help="future target: GT-observed (fut/fmask) or scorer-aligned (sc_fut/sc_mask)")
    for k, d in (("exist", "existence BCE"), ("cls", "class CE"), ("box", "box L1 (x, y, l, w) metres"), ("yaw", "yaw 1-cos"), ("vel", "velocity L1"), ("fut", "future-offset L1")):
        a(f"--vagt-w-{k}", type=float, required=True, help=f"loss weight: {d}")
    a("--vagt-label-derange", type=int, required=True, help="0 = off (labels stay with their own token); k >= 1 = the SHUFFLED-LABEL control: every training token gets the labels of a DIFFERENT token through a fixed Sattolo derangement seeded k (no fixed points, same map every epoch)")
    a("--vagt-backbone", default="vitl16")
    a("--vagt-workers", type=int, default=0)
    a("--vagt-smoke-steps", type=int, default=0, help="GATE ONLY: train N updates on the smoke pool, then probe")
    a("--vagt-smoke-batch", type=int, default=0, help="GATE ONLY: the smoke's batch (0 = --vagt-batch)")
    a("--vagt-smoke-pool", default="include", choices=("include", "hc40"), help="GATE ONLY: which logs the smoke draws keys from (hc40 = the calibration logs: a wiring smoke, never training)")
    a("--vagt-smoke-synth-frames", action="store_true", help="GATE ONLY: deterministic synthetic images instead of reading frames (when no frame tree is readable)")
    a("--vagt-build-only", action="store_true", help="GATE ONLY: build everything, write built.json, stop")
    return ap


@dataclasses.dataclass(frozen=True)
class VagtTrainConfig:
    ckpt: str; ckpt_sha256: str; labels: str; exclude_logs: str; exclude_sha256: str; include_logs: str; include_sha256: str
    frames: str; frame_index: str; frame_index_sha256: str; calib: str; out: str
    seed: int; max_updates: int; batch: int; accum: int; epochs: int; lr: float; warmup: int
    ctx_dim: int; width: int; heads: int; depth: int; queries: int; fut_steps: int; fut_source: str
    w_exist: float; w_cls: float; w_box: float; w_yaw: float; w_vel: float; w_fut: float; label_derange: int
    backbone: str; workers: int; smoke_steps: int; smoke_batch: int; smoke_pool: str; smoke_synth_frames: bool; build_only: bool

    @property
    def weights(self) -> AH.VagtLossWeights:
        return AH.VagtLossWeights(exist=self.w_exist, cls=self.w_cls, box=self.w_box, yaw=self.w_yaw, vel=self.w_vel, fut=self.w_fut)

    @property
    def head_cfg(self) -> AH.VagtConfig:
        return AH.VagtConfig(ctx_dim=self.ctx_dim, width=self.width, heads=self.heads, depth=self.depth, n_queries=self.queries, fut_steps=self.fut_steps, seed=self.seed)


def build_config(a) -> VagtTrainConfig:
    """explicit `a.vagt_<x>` reads (no getattr loop): G-HYG audits the namespace reads of this function and of run() by AST."""
    return VagtTrainConfig(
        ckpt=a.vagt_ckpt,
        ckpt_sha256=a.vagt_ckpt_sha256,
        labels=a.vagt_labels,
        exclude_logs=a.vagt_exclude_logs,
        exclude_sha256=a.vagt_exclude_sha256,
        include_logs=a.vagt_include_logs,
        include_sha256=a.vagt_include_sha256,
        frames=a.vagt_frames,
        frame_index=a.vagt_frame_index,
        frame_index_sha256=a.vagt_frame_index_sha256,
        calib=a.vagt_calib,
        out=a.vagt_out,
        seed=a.vagt_seed,
        max_updates=a.vagt_max_updates,
        batch=a.vagt_batch,
        accum=a.vagt_accum,
        epochs=a.vagt_epochs,
        lr=a.vagt_lr,
        warmup=a.vagt_warmup,
        ctx_dim=a.vagt_ctx_dim,
        width=a.vagt_width,
        heads=a.vagt_heads,
        depth=a.vagt_depth,
        queries=a.vagt_queries,
        fut_steps=a.vagt_fut_steps,
        fut_source=a.vagt_fut_source,
        label_derange=a.vagt_label_derange,
        w_exist=a.vagt_w_exist,
        w_cls=a.vagt_w_cls,
        w_box=a.vagt_w_box,
        w_yaw=a.vagt_w_yaw,
        w_vel=a.vagt_w_vel,
        w_fut=a.vagt_w_fut,
        backbone=a.vagt_backbone,
        workers=a.vagt_workers,
        smoke_steps=a.vagt_smoke_steps,
        smoke_batch=a.vagt_smoke_batch,
        smoke_pool=a.vagt_smoke_pool,
        smoke_synth_frames=a.vagt_smoke_synth_frames,
        build_only=a.vagt_build_only,
    )


class _TrunkCfg:
    """the duck VdtConfig vdt_train.load_trunk / make_frame_index read"""

    def __init__(self, c: VagtTrainConfig):
        self.ckpt, self.ckpt_sha256, self.backbone = c.ckpt, c.ckpt_sha256, c.backbone
        self.frame_index, self.frame_index_sha256, self.db_root = c.frame_index, c.frame_index_sha256, ""


class SynthFrames:
    """GATE ONLY: deterministic per-key synthetic images, same interface as vdt_train.FrameReader (load / paths)."""

    def __init__(self, n_cam, h, w):
        self.n, self.h, self.w = n_cam, h, w

    def load(self, log, token):
        seed = int.from_bytes(hashlib.sha256(f"{log}/{token}".encode()).digest()[:4], "little")
        g = np.random.default_rng(seed)
        return g.random((self.n, 3, self.h, self.w), dtype=np.float32)


def label_derangement(n: int, seed: int) -> np.ndarray:
    """A fixed, seeded derangement of range(n): Sattolo's algorithm gives ONE n-cycle, so there is no fixed point for n >= 2 and every token's label set is another token's.
    It is a bijection, so the label distribution is exactly kept; it is a pure function of (n, seed), so every epoch (and every process) sees the same map."""
    if n < 2:
        raise ValueError(f"a derangement needs n >= 2 (got {n})")
    if seed < 1:
        raise ValueError(f"derangement seed must be >= 1 (0 means off), got {seed}")
    rng = np.random.default_rng(int(seed))
    p = np.arange(n, dtype=np.int64)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))                        # j in [0, i-1]: never i itself, which is what removes the fixed points
        p[i], p[j] = p[j], p[i]
    return p


def label_map_for(n: int, derange: int, arm=None):
    """None when off; else the permutation (the regression arm vagt_dvb_derange_identity returns the IDENTITY: flag set, labels not deranged)."""
    if derange <= 0:
        return None
    if arm == "vagt_dvb_derange_identity":
        return np.arange(n, dtype=np.int64)
    return label_derangement(n, derange)


def derange_facts(perm, n: int, derange: int) -> dict:
    if perm is None:
        return {"seed": int(derange), "applied": False, "n": int(n), "fixed_points": None, "perm_sha256": None}
    return {"seed": int(derange), "applied": True, "n": int(len(perm)), "fixed_points": int((perm == np.arange(len(perm))).sum()), "perm_sha256": hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()}


class VagtData(torch.utils.data.Dataset):
    def __init__(self, index, frames, calib, fut_steps, fut_source, label_map=None):
        self.index, self.frames, self.calib, self.fs, self.fsrc = index, frames, calib, fut_steps, fut_source
        self.label_map = label_map                         # None, or perm: item i keeps its IMAGE, its labels come from key perm[i]

    def __len__(self):
        return len(self.index)

    def label_key_at(self, i):
        return self.index.key_at(int(i) if self.label_map is None else int(self.label_map[int(i)]))

    def __getitem__(self, i):
        log, tok = self.index.key_at(int(i))
        img = torch.from_numpy(self.frames.load(log, tok))
        cal = torch.from_numpy(self.calib.get(log)) if self.calib is not None else torch.zeros(0, dtype=torch.float64)
        llog, ltok = self.label_key_at(i)
        return img, cal, VL.token_targets(llog, ltok, fut_steps=self.fs, fut_source=self.fsrc)


class Collate:
    """The batch collate as a module-level class, so DataLoader workers can pickle it (Windows spawns workers; a closure cannot be pickled:
    MINT s0 2026-11-30 G-LIVE "Can't pickle local object 'make_collate.<locals>.collate'" with --workers > 0).  Same arithmetic as before."""

    def __init__(self, fut_steps):
        self.fut_steps = fut_steps

    def __call__(self, items):
        img = torch.stack([x[0] for x in items])
        cal = torch.stack([x[1] for x in items]) if items[0][1].numel() else torch.zeros(len(items), 0, dtype=torch.float64)
        return img, cal, VL.collate_targets([x[2] for x in items], fut_steps=self.fut_steps)


def make_collate(fut_steps):
    return Collate(fut_steps)


class StoreKeyIndex:
    """(log, token) keys of the given logs, sorted by (log, token); tokens read through vagt_labels (the one store reader)."""

    def __init__(self, logs):
        self.logs = sorted(logs)
        self.keys = [(lg, t) for lg in self.logs for t in sorted(VL.log_tokens(lg))]
        self.total = len(self.keys)

    def __len__(self):
        return self.total

    def key_at(self, i):
        return self.keys[i]


def head_grad_probe(model, head, batch, cfg, device, *, scope="all", detach=True, weights=None, mutate_head_detach=False):
    """one forward+backward of the head loss through the head's REAL input path (vdt_train.grad_probe's contract).  Raw fields the gate re-judges.
    scope 'all': every trunk parameter armed; 'proj': only scene_proj armed (backbone under no_grad: a ViT-L graph does not fit this box).
    detach=False is the POSITIVE control: the attached ctx must give the armed trunk a non-zero gradient (proves the zero reading is a reading)."""
    img, cal, tgt = batch
    img, cal = img.to(device), cal.to(device)
    tgt = {k: v.to(device) for k, v in tgt.items()}
    cal = cal if cal.numel() else None
    armed = list(model.parameters()) if scope == "all" else list(model.scene_proj.parameters())
    for p in armed:
        p.requires_grad_(True)
        p.grad = None
    head.zero_grad(set_to_none=True)
    try:
        if scope == "all":
            ctx = VT.visual_ctx(model, img, cal)
        else:
            with torch.no_grad():
                im = img.unsqueeze(1) if img.dim() == 4 else img
                B, N = im.shape[:2]
                tok = model.backbone(im.reshape(B * N, *im.shape[2:]))
                visual = tok.reshape(B, N * tok.shape[1], tok.shape[2]) + model._pos3d(im, N, cal)
            ctx = model.scene_proj(visual)
        if detach and os.environ.get("VAGT_MUTATE_TRUNK_LEAK") != "1":
            ctx = ctx.detach()
        pred = head(ctx)
        if mutate_head_detach or os.environ.get("VAGT_MUTATE_DROP_LOSS") == "1":
            pred = {k: v.detach() for k, v in pred.items()}
        L = AH.vagt_loss(pred, tgt, weights or cfg.weights)
        if L["total"].requires_grad:
            L["total"].backward()
        named = list(head.named_parameters())
        hg = [(n, p.grad) for n, p in named if p.grad is not None]
        tg = [p.grad for p in armed if p.grad is not None]
        return {"scope": scope, "detach": bool(detach), "terms": {k: float(L[k]) for k in ("exist", "cls", "box", "yaw", "vel", "fut")}, "total": float(L["total"]), "n_counts": L["n"],
                "n_matched": L["n_matched"], "head_n": len(named), "head_n_with_grad": len(hg), "head_n_zero_grad": sum(1 for _, g in hg if float(g.abs().sum()) == 0.0),
                "head_zero_grad_names": [n for n, g in hg if float(g.abs().sum()) == 0.0] + [n for n, p in named if p.grad is None],
                "head_grad_abs": float(sum(g.abs().sum() for _, g in hg)) if hg else 0.0,
                "trunk_n_armed": len(armed), "trunk_n_with_grad": len(tg), "trunk_grad_abs_max": float(max((g.abs().max() for g in tg), default=torch.zeros(()))) if tg else 0.0}
    finally:
        for p in armed:
            p.requires_grad_(False)
            p.grad = None
        head.zero_grad(set_to_none=True)


def require_token(argv):
    """fail-closed: a launch needs a PASS token for a registered VAGT profile (vagt_gate.py, patches/launch_gate_vagt.diff).  Until that profile is
    landed and minted, a non-gate run REFUSES -- by design."""
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile refe_vagt_f0|refe_vagt_f8` first (CLAUDE.md, PI 2026-09-26)")
    try:
        import gate_token as GT
        import vagt_gate as VG
    except ImportError as e:
        raise SystemExit(f"REFUSED: the VAGT gate is not importable ({e}): fail closed")
    prof = VG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, _ = GT.verify_token(tok, list(argv), vagt_paths.refe_dir().parent, key=key, profile=prof, data_flags=VG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": VT.sha256_file(tok), "profile": prof}


def run(argv: list, _model=None) -> int:
    """`_model` is for tests only (a tiny REFe)."""
    a = build_parser().parse_args(argv)
    cfg = build_config(a)
    gate_mode = bool(cfg.smoke_steps or cfg.build_only)
    arm = os.environ.get(ARM_ENV) if gate_mode else None
    if not gate_mode:
        live = sorted(k for k in os.environ if k.startswith(("VAGT_MUTATE_", "VAGT_TEST_", "VDT_MUTATE_")))
        if live or os.environ.get(ARM_ENV):
            raise SystemExit(f"REFUSED: a deliberate-regression switch is set ({live or os.environ.get(ARM_ENV)}): a training launch never runs under one")
        for f, v in (("--vagt-batch", cfg.batch), ("--vagt-accum", cfg.accum), ("--vagt-epochs", cfg.epochs), ("--vagt-lr", cfg.lr), ("--vagt-warmup", cfg.warmup), ("--vagt-depth", cfg.depth),
                     ("--vagt-queries", cfg.queries), ("--vagt-w-exist", cfg.w_exist), ("--vagt-w-cls", cfg.w_cls), ("--vagt-w-box", cfg.w_box), ("--vagt-w-yaw", cfg.w_yaw), ("--vagt-w-vel", cfg.w_vel)):
            if not v > 0:
                raise SystemExit(f"REFUSED: {f} is {v}: a recipe lever whose value disables it must not be launched")
        if cfg.fut_steps > 0 and not cfg.w_fut > 0:
            raise SystemExit("REFUSED: --vagt-fut-steps > 0 with --vagt-w-fut 0: a future head that no loss trains (the untrained-head class)")
        if cfg.fut_steps == 0 and cfg.w_fut != 0:
            raise SystemExit("REFUSED: --vagt-fut-steps 0 with a nonzero --vagt-w-fut: a weight on a head that is not built")
        if cfg.smoke_batch or cfg.smoke_synth_frames or cfg.smoke_pool != "include":
            raise SystemExit("REFUSED: --vagt-smoke-* are gate-only controls")
        tok = require_token(argv)
    else:
        tok = None
    batch = (cfg.smoke_batch or cfg.batch) if cfg.smoke_steps else cfg.batch
    if min(batch, cfg.accum, cfg.epochs, cfg.max_updates, cfg.depth, cfg.queries) <= 0:
        raise SystemExit("REFUSED: batch / accum / epochs / max-updates / depth / queries must be positive")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"REFUSED: --vagt-out {out} is not empty (a run never writes over another)")
    device = torch.device("cuda" if torch.cuda.is_available() and not gate_mode else "cpu")
    torch.manual_seed(cfg.seed)

    # ---- the frozen trunk
    if _model is None:
        test_cfg = os.environ.get("VAGT_TEST_MODEL_CFG") if gate_mode else None
        if arm == "vagt_dvb_backbone_drift" and test_cfg:             # deliberate regression: the trunk is built as a different backbone than the argv names
            test_cfg = json.dumps({**json.loads(test_cfg), "backbone": "vitb16" if cfg.backbone != "vitb16" else "vits16"})
        model, meta, ckpt_sha = VT.load_trunk(_TrunkCfg(cfg), device, test_cfg)
    else:
        model, meta, ckpt_sha = VT.freeze(_model.to(device)), {"per_sample_calib": False}, cfg.ckpt_sha256
    trunk_before = VT.state_sha256(model)
    trunk_params = list(model.parameters())
    ctx_dim_built = int(model.scene_proj.out_features)
    if ctx_dim_built != cfg.ctx_dim:
        raise SystemExit(f"REFUSED: --vagt-ctx-dim {cfg.ctx_dim} is not the trunk's scene_proj width {ctx_dim_built}")

    # ---- keys: HC40 and every non-POOL50 log never reach the head
    excl = VT.read_list(cfg.exclude_logs, cfg.exclude_sha256)
    incl = VT.read_list(cfg.include_logs, cfg.include_sha256)
    store_logs = VL.list_logs()
    pool_logs = sorted((set(incl) - set(excl)) & set(store_logs))
    if arm == "vagt_dvb_include_ignored":                          # deliberate regression: --vagt-include-logs read but not applied
        pool_logs = sorted(set(store_logs) - set(excl))
    if os.environ.get("VAGT_MUTATE_NOEXCLUDE") == "1" and gate_mode:   # deliberate regression: the exclusion removed
        pool_logs = sorted(set(store_logs))
    smoke_logs = sorted(set(excl) & set(store_logs)) if (cfg.smoke_steps and cfg.smoke_pool == "hc40") else pool_logs
    index = StoreKeyIndex(pool_logs)
    audit = {"exclude_logs": len(excl), "exclude_logs_in_store": len(set(excl) & set(store_logs)), "include_logs": len(incl), "include_logs_in_store": len(set(incl) & set(store_logs)),
             "include_logs_in_excluded": len(set(incl) & set(excl)), "store_logs": len(store_logs), "pool_logs": len(pool_logs), "pool_keys": len(index),
             "pool_logs_in_excluded": len(set(pool_logs) & set(excl)), "pool_logs_outside_include": len(set(pool_logs) - set(incl))}
    if (audit["pool_logs_in_excluded"] or audit["pool_logs_outside_include"] or audit["include_logs_in_excluded"] or not pool_logs) and not gate_mode:
        raise SystemExit(f"REFUSED: exclusion audit failed: {audit}")
    fidx = VT.make_frame_index(_TrunkCfg(cfg), tuple(model.cfg.cameras))
    if arm == "vagt_dvb_index_key_dropped" and index.keys:         # deliberate regression: the index silently lacks one training key
        lg0, t0_ = index.keys[0]
        fidx.logs[lg0] = {t: v for t, v in fidx.logs[lg0].items() if t != t0_}
    miss = sum(1 for k in index.keys if not fidx.has_key(*k))
    audit.update({"frame_index_sha256": ("0" * 64 if arm == "vagt_dvb_index_sha_unbound" else fidx.sha256), "frame_index_keys_missing": int(miss)})
    if miss and not gate_mode:
        raise SystemExit(f"REFUSED: --vagt-frame-index lacks {miss} training keys: refused, never skipped")

    # ---- the head and its optimiser
    hcfg = cfg.head_cfg
    if arm == "vagt_dvb_fut_dropped":                              # deliberate regression: the future head is not built although the argv says so
        hcfg = dataclasses.replace(hcfg, fut_steps=0)
    head = AH.build_head(hcfg).to(device)
    weights = cfg.weights
    if arm == "vagt_dvb_weight_drift":                             # deliberate regression: the loss is built with a weight the argv did not say
        weights = dataclasses.replace(weights, vel=weights.vel * 2)
    lr_built = cfg.lr * (2.0 if arm == "vagt_dvb_lr_drift" else 1.0)
    opt = torch.optim.AdamW(list(head.parameters()), lr=lr_built, weight_decay=VT.WEIGHT_DECAY)
    epochs_built = 1 if arm == "vagt_dvb_epochs_drift" else cfg.epochs
    derange_facts_built = derange_facts(label_map_for(len(index), cfg.label_derange, arm), len(index), cfg.label_derange)
    steps_epoch = len(index) // batch
    total = min(cfg.max_updates, int(math.ceil(len(index) / batch * epochs_built / cfg.accum)))
    if cfg.smoke_steps:
        total = cfg.smoke_steps
    if not cfg.smoke_steps and cfg.max_updates * cfg.accum > steps_epoch * epochs_built and arm != "vagt_dvb_epochs_drift":
        raise SystemExit(f"REFUSED: {cfg.max_updates} updates x accum {cfg.accum} exceed {cfg.epochs} drop_last epoch(s) of {steps_epoch} batches")
    trunk_ids, opt_ids = {id(p) for p in trunk_params}, {id(p) for g in opt.param_groups for p in g["params"]}
    facts = head.built_facts()
    built = {"tool": TOOL, "seed": cfg.seed, "max_updates": cfg.max_updates, "total_updates": total, "batch": cfg.batch, "accum": cfg.accum, "epochs": epochs_built, "lr": [g["lr"] for g in opt.param_groups],
             "warmup": cfg.warmup, "optimizer": type(opt).__name__, "weight_decay": [g["weight_decay"] for g in opt.param_groups], "betas": [list(g["betas"]) for g in opt.param_groups],
             "ctx_dim": facts["ctx_dim"], "width": facts["width"], "heads": facts["heads"], "depth": facts["depth"], "queries": facts["n_queries"], "fut_steps": facts["fut_steps"], "fut_source": cfg.fut_source,
             "n_classes": facts["n_classes"], "weights": {k: v for k, v in dataclasses.asdict(weights).items()}, "head_params": facts["n_params"],
             "head_params_in_optimiser": sum(p.numel() for g in opt.param_groups for p in g["params"]), "trunk_params_in_optimiser": len(trunk_ids & opt_ids),
             "trunk_params_requiring_grad": sum(1 for p in trunk_params if p.requires_grad), "ckpt_sha256": ckpt_sha, "trunk_state_sha256": trunk_before,
             "backbone": model.cfg.backbone, "ckpt_meta_backbone": meta.get("backbone"),
             "exclude_sha256": hashlib.sha256(open(cfg.exclude_logs, "rb").read()).hexdigest(), "include_sha256": hashlib.sha256(open(cfg.include_logs, "rb").read()).hexdigest(),
             "label_derange": derange_facts_built, "audit": audit, "gate_mode": "build" if cfg.build_only else ("smoke" if cfg.smoke_steps else None), "arm": arm, "n_cameras": model.cfg.n_cameras,
             "sampler": {"kind": "DataLoader(shuffle=True, generator=manual_seed(seed), drop_last=True), re-iterated per epoch (vdt_train.EpochStream)", "n_keys": len(index), "steps_per_epoch": steps_epoch,
                         "epochs_declared": epochs_built, "updates_reachable": steps_epoch * epochs_built // cfg.accum >= cfg.max_updates}}
    (out / "built.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    if cfg.build_only:
        print("ZZVAGT_BUILD_OK", flush=True)
        return 0

    # ---- data
    cams = tuple(model.cfg.cameras)
    calib = VT.CalibTable(cfg.calib, cams) if (meta.get("per_sample_calib") and cfg.calib) else None
    if meta.get("per_sample_calib") and calib is None:
        raise SystemExit("REFUSED: the checkpoint was trained per-sample (meta.per_sample_calib) and --vagt-calib is not named")
    if cfg.smoke_synth_frames:
        fr = SynthFrames(len(cams), model.cfg.img_h, model.cfg.img_w)
        keys = StoreKeyIndex(smoke_logs)
    else:
        fr = VT.FrameReader(cfg.frames, cams, model.cfg.img_h, model.cfg.img_w, fidx)
        keys = StoreKeyIndex(smoke_logs) if cfg.smoke_steps else index
        if cfg.smoke_steps:
            keys = VT.KeyList([k for k in keys.keys if _frames_exist(fr, *k)])
    if not len(keys) >= batch:
        raise SystemExit(f"REFUSED: {len(keys)} keys with frames, batch {batch}")
    lmap = label_map_for(len(keys), cfg.label_derange, arm)
    ds = VagtData(keys, fr, calib, cfg.fut_steps, cfg.fut_source, lmap)
    ds_derange = {**derange_facts(lmap, len(keys), cfg.label_derange), "dataset_fixed_points": int(sum(1 for i in range(len(keys)) if ds.label_key_at(i) == keys.key_at(i))), "dataset_n": len(keys)}
    coll = make_collate(cfg.fut_steps)
    g = torch.Generator().manual_seed(cfg.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, generator=g, num_workers=cfg.workers, drop_last=True, collate_fn=coll)
    log_p = out / ("smoke.jsonl" if cfg.smoke_steps else "vagt.jsonl")

    def log(row):
        row["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    log({"event": "data", **{k: v for k, v in built.items() if k != "audit"}, "audit": audit, "train_keys": len(keys), "smoke_pool": cfg.smoke_pool if cfg.smoke_steps else None,
         "synthetic_frames": bool(cfg.smoke_synth_frames), "device": str(device)})
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" else contextlib.nullcontext

    def save(upd):
        p = out / "vagt_head.pt"
        sd = head.state_dict()
        if arm == "vagt_ckpt_head_dropped":
            sd = {k: (v * 0 if i == 0 else v) for i, (k, v) in enumerate(sd.items())}
        VT.ckpt_io.atomic_save({"format": FORMAT, "head": sd, "opt": opt.state_dict(), "update": upd,
                                "meta": {"head_config": dataclasses.asdict(hcfg), "weights": dataclasses.asdict(weights), "ckpt_sha256": ckpt_sha, "exclude_sha256": built["exclude_sha256"],
                                         "include_sha256": built["include_sha256"], "tool": TOOL, "seed": cfg.seed, "fut_source": cfg.fut_source, "label_derange": cfg.label_derange}}, str(p))
        return p

    probe, first = None, None
    if cfg.smoke_steps:
        first = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=coll)))
        scope = "all" if sum(p.numel() for p in trunk_params) < 50_000_000 else "proj"
        probe = {"live": head_grad_probe(model, head, first, cfg, device, scope=scope, weights=weights, mutate_head_detach=(arm == "vagt_live_head_detached")),
                 "zero_w": head_grad_probe(model, head, first, cfg, device, scope=scope, weights=AH.VagtLossWeights(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                 "positive_control": head_grad_probe(model, head, first, cfg, device, scope=scope, detach=False, weights=weights)}
        probe["ctx_parity"] = VT.ctx_parity(model, first[0][:2], first[1][:2], device)
        log({"event": "probe", **probe})

    t0 = time.time()
    model.eval()
    upd, micro = 0, 0
    acc = {k: 0.0 for k in ("total", "exist", "cls", "box", "yaw", "vel", "fut")}
    n_acc = 0
    stream = VT.EpochStream(dl)
    while upd < total:
        img, cal, tgt = stream.next()
        if first is None:
            first = (img.clone(), cal.clone(), {k: v.clone() for k, v in tgt.items()})
        img, cal = img.to(device), cal.to(device)
        tgt = {k: v.to(device) for k, v in tgt.items()}
        with torch.no_grad(), amp():
            ctx = VT.visual_ctx(model, img, cal if cal.numel() else None)
        with amp():
            pred = head(ctx)
        if arm == "vagt_live_head_detached":
            pred = {k: v.detach() for k, v in pred.items()}
        L = AH.vagt_loss({k: v.float() for k, v in pred.items()}, tgt, weights)
        (L["total"] / cfg.accum).backward() if L["total"].requires_grad else None
        for k in acc:
            acc[k] += float(L["total"] if k == "total" else L[k])
        n_acc += 1
        micro += 1
        if micro % cfg.accum:
            continue
        hg = float(sum(p.grad.abs().sum() for p in head.parameters() if p.grad is not None))
        torch.nn.utils.clip_grad_norm_(head.parameters(), VT.CLIP)
        for gr in opt.param_groups:
            gr["lr"] = VT.lr_at(upd, cfg.lr, cfg.warmup, total) * (2.0 if arm == "vagt_dvb_lr_drift" else 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        upd += 1
        row = {"event": "train", "step": upd, **{k: v / n_acc for k, v in acc.items()}, "head_grad_abs": hg, "n_matched": L["n_matched"], "n_dropped": L["n_dropped"], "epoch": stream.epoch,
               "lr": opt.param_groups[0]["lr"], "s_per_update": (time.time() - t0) / upd}
        acc, n_acc = {k: 0.0 for k in acc}, 0
        if cfg.smoke_steps or upd % 100 == 0 or upd == total:
            log(row)
        if not cfg.smoke_steps and upd % 1000 == 0:
            save(upd)
    if os.environ.get("VAGT_MUTATE_TRUNK_DRIFT") == "1" and gate_mode:
        next(model.parameters()).data.add_(1e-3)
    trunk_after = VT.state_sha256(model)
    p = save(upd)
    head.eval()
    with torch.no_grad():
        pctx = VT.visual_ctx(model, first[0][:2].to(device), first[1][:2].to(device) if first[1].numel() else None)
        po = head(pctx)
    head.train()
    np.savez(out / "probe.npz", ctx_in=pctx.cpu().numpy(), **{k: v.float().cpu().numpy() for k, v in po.items()})
    done = {"updates": upd, "trunk_state_sha256_before": trunk_before, "trunk_state_sha256_after": trunk_after, "trunk_unchanged": trunk_before == trunk_after, "epochs_completed": stream.epoch,
            "vagt_head_sha256": VT.sha256_file(p), "seconds": time.time() - t0, "token": tok, "probe": probe, "synthetic_frames": bool(cfg.smoke_synth_frames), "label_derange": ds_derange}
    (out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print(f"ZZVAGT_TRAIN_DONE updates {upd} trunk_unchanged {done['trunk_unchanged']}", flush=True)
    return 0 if done["trunk_unchanged"] else 3


def _frames_exist(fr, log, tok):
    try:
        return all(os.path.isfile(p) for p in fr.paths(log, tok))
    except (FileNotFoundError, KeyError, VT.FrameIndexMiss):
        return False


def main(argv=None) -> int:
    return run(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
