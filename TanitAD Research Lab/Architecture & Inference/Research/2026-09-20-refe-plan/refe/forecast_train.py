#!/usr/bin/env python3
"""B-F2/B-F3 trainer (PREREG_VAGT_FORECAST.md sec 3, 6, 13): the VAGT agent-head trainer extended for the forecast head (history).

The parent trainer (`vagt/build/vagt_train.py`, imported READ-ONLY, never copied into, never edited) is reused for everything that is not history: the parser (extended
with FIVE new REQUIRED flags), the config dataclass (subclassed), the label derangement, SynthFrames, the head probe contract, the token check.  `run()` is the parent's `run()`
adapted (a Python function cannot be partially overridden): every parent refusal, built fact, regression arm and output file is kept; what is NEW is marked `# FCST`.

NEW REQUIRED flags (none has a default; a lever whose default disables it must be NAMED, the 2026-09-10/11 class):
  --vagt-hist-frames {0,3}        0 = the parent single-frame head (every history flag must then be neutral: mode true, ego 0, keys ""); 3 = this card
  --vagt-hist-mode {true,repeat}  repeat = HF-REP: slots 1 and 2 are CLONES of the t0 image tensor (CTRL-REP-ID), the ego poses stay the true ones
  --vagt-hist-ego {0,1}           1 = the measured ego motion (dx, dy, dyaw) of each history frame enters the keys through W_ego (every arm of the card)
  --vagt-hist-keys PATH           HF_POOL_KEYS.txt (`<log> <token>`, sorted): the training keys.  hist-frames 3 trains on EXACTLY these keys; a key outside the list is refused
  --vagt-hist-keys-sha256 SHA     its sha256 (91903bac...): a mismatch is REFUSED

Per sample the frozen trunk runs on the 3 slots (t0, t0 - 0.5 s, t0 - 1.0 s; B-F1 `hist_frames.load_history`): ctx [B,3,T,D] + ego [B,3,3] go into `ForecastHead`.
A sample whose history is MISSING is REFUSED, never substituted (card sec 4: "A repeated or substituted frame is never fed to HF").

Gate-only controls (`--vagt-smoke-*`, `--vagt-build-only`) are forbidden in a launch argv; a regression arm (TANITAD_GATE_ARM / VAGT_MUTATE_* / FCST_MUTATE_*) never runs in one.
Output files are the parent's (built.json, smoke.jsonl / vagt.jsonl, probe.npz, done.json) and `vagt_head.pt`, whose format is `vagt_forecast_head/1` (NOT the parent's
`vagt_head/1`: a parent consumer must REFUSE it rather than load a history head as a single-frame one).

    CUDA_VISIBLE_DEVICES=-1 python forecast_train.py <flags> --vagt-smoke-steps 20 ...     # gate smoke (CPU)
"""
from __future__ import annotations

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
sys.dont_write_bytecode = True                         # never write a __pycache__ into the parent's (frozen, in-use) build dir
sys.path.insert(0, str(HERE))
import forecast_head as FH  # noqa: E402  (puts vagt/build on sys.path and imports agent_head)

import vagt_train as VTR  # noqa: E402  (parent trainer, READ-ONLY; runs vagt_paths.ensure_paths())
import hist_frames as H  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

AH, VT, VL, vagt_paths = VTR.AH, VTR.VT, VTR.VL, VTR.vagt_paths

TOOL = "forecast_train/1"
FORMAT = "vagt_forecast_head/1"
ARM_ENV, TOKEN_ENV = VTR.ARM_ENV, VTR.TOKEN_ENV
N_SLOTS = FH.N_SLOTS
FORBIDDEN_ENV_PREFIXES = ("VAGT_MUTATE_", "VAGT_TEST_", "VDT_MUTATE_", "FCST_MUTATE_", "FCST_TEST_")


class KeyOutsideList(RuntimeError):
    """a (log, token) that is not in the pinned --vagt-hist-keys list was asked of the data path"""


# ------------------------------------------------------------------------------------------------ parser and config
def build_parser():
    ap = VTR.build_parser()
    a = ap.add_argument
    a("--vagt-hist-frames", type=int, required=True, choices=(0, N_SLOTS), help="0 = the parent single-frame head; 3 = t0, t0 - 0.5 s, t0 - 1.0 s. No default.")
    a("--vagt-hist-mode", required=True, choices=("true", "repeat"), help="repeat = HF-REP: both history slots carry t0's image (CTRL-REP-ID). No default.")
    a("--vagt-hist-ego", type=int, required=True, choices=(0, 1), help="1 = the measured ego motion (dx, dy, dyaw) of each history frame enters the keys (W_ego). No default.")
    a("--vagt-hist-keys", required=True, help="HF_POOL_KEYS.txt (`<log> <token>`): the training keys when hist-frames is 3; \"\" when hist-frames is 0")
    a("--vagt-hist-keys-sha256", required=True, help="sha256 of --vagt-hist-keys (91903bac...); \"\" when hist-frames is 0")
    return ap


@dataclasses.dataclass(frozen=True)
class ForecastTrainConfig(VTR.VagtTrainConfig):
    hist_frames: int
    hist_mode: str
    hist_ego: int
    hist_keys: str
    hist_keys_sha256: str

    @property
    def head_cfg(self) -> FH.ForecastConfig:
        return FH.ForecastConfig(ctx_dim=self.ctx_dim, width=self.width, heads=self.heads, depth=self.depth, n_queries=self.queries, fut_steps=self.fut_steps, seed=self.seed,
                                 hist_frames=self.hist_frames, hist_ego=self.hist_ego)


def build_config(a) -> ForecastTrainConfig:
    """explicit `a.vagt_<x>` reads (no getattr loop): G-HYG audits the namespace reads of this function and of run() by AST."""
    return ForecastTrainConfig(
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
        hist_frames=a.vagt_hist_frames,
        hist_mode=a.vagt_hist_mode,
        hist_ego=a.vagt_hist_ego,
        hist_keys=a.vagt_hist_keys,
        hist_keys_sha256=a.vagt_hist_keys_sha256,
    )


def hist_flag_refusals(cfg) -> list:
    """coherence of the five history flags (always checked, gate mode too)."""
    out = []
    if cfg.hist_frames == 0:
        if cfg.hist_mode != "true" or cfg.hist_ego != 0 or cfg.hist_keys or cfg.hist_keys_sha256:
            out.append("--vagt-hist-frames 0 is the parent single-frame head: it needs --vagt-hist-mode true, --vagt-hist-ego 0 and empty --vagt-hist-keys / --vagt-hist-keys-sha256 "
                       "(a history lever that reaches nothing is refused, not ignored)")
    else:
        if not cfg.hist_keys or not cfg.hist_keys_sha256:
            out.append(f"--vagt-hist-frames {cfg.hist_frames} needs --vagt-hist-keys and --vagt-hist-keys-sha256 (the pinned HF_POOL_KEYS.txt)")
    return out


# ------------------------------------------------------------------------------------------------ keys
def read_hf_keys(path: str, declared_sha256: str, pool_logs, token_lookup=None) -> list:
    """HF_POOL_KEYS.txt -> [(log, token)], REFUSED unless its BYTES hash to the declared sha256; empty / repeating / malformed lists, a key whose log is not a training-pool log
    (HC40 and every non-POOL50 log never reach the head) and a key the label store does not hold are refused.  `token_lookup(log) -> iterable of tokens` (default: the label store)."""
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if got != declared_sha256:
        raise SystemExit(f"REFUSED: --vagt-hist-keys {path} sha256 {got} is not the declared {declared_sha256}")
    lookup = token_lookup or VL.log_tokens
    keys, seen, bad, cache = [], set(), [], {}
    for n, ln in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        parts = ln.split()
        if len(parts) != 2:
            raise SystemExit(f"REFUSED: --vagt-hist-keys line {n} is not `<log> <token>`: {ln[:80]!r}")
        k = (parts[0], parts[1])
        if k in seen:
            raise SystemExit(f"REFUSED: --vagt-hist-keys repeats {k}")
        seen.add(k)
        if k[0] not in pool_logs:
            bad.append(f"{k[0]}/{k[1]}: its log is not a training-pool log")
            continue
        if k[0] not in cache:
            cache[k[0]] = set(lookup(k[0]))
        if k[1] not in cache[k[0]]:
            bad.append(f"{k[0]}/{k[1]}: the label store has no such token")
        keys.append(k)
    if bad:
        raise SystemExit(f"REFUSED: --vagt-hist-keys holds {len(bad)} key(s) the head may not train on, e.g. {bad[0]}")
    if not keys:
        raise SystemExit(f"REFUSED: --vagt-hist-keys {path} is empty")
    return keys


class HfKeyIndex(VT.KeyList):
    """the pinned key list as the sampler's index; membership is a set lookup (the data path refuses any other key)."""

    def __init__(self, keys):
        super().__init__(keys)
        self.keyset = frozenset(self.keys)

    def contains(self, log, token) -> bool:
        return (log, token) in self.keyset


# ------------------------------------------------------------------------------------------------ data
class HistData(torch.utils.data.Dataset):
    """position i -> (imgs [3, n_cam, 3, H, W], ego [3, 3], calib, targets): the three slots of one key (B-F1 `load_history`), the labels of the key itself
    (or of another key through the derangement map, as the parent).  Refuses, never substitutes: a key outside the list, a MISSING history, a failed CTRL-FRAME, a failed CTRL-REP-ID."""

    def __init__(self, index, frames, calib, hist, mode, fut_steps, fut_source, label_map=None):
        self.index, self.frames, self.calib, self.hist, self.mode, self.fs, self.fsrc = index, frames, calib, hist, mode, fut_steps, fut_source
        self.label_map = label_map

    def __len__(self):
        return len(self.index)

    def label_key_at(self, i):
        return self.index.key_at(int(i) if self.label_map is None else int(self.label_map[int(i)]))

    def fetch(self, log, tok):
        if hasattr(self.index, "contains") and not self.index.contains(log, tok):
            raise KeyOutsideList(f"{log}/{tok} is not in the pinned --vagt-hist-keys list")
        rec_true = self.hist.resolve(log, tok, "true")
        if rec_true.status != "READY":
            raise H.MissingHistory(f"{log}/{tok}: history MISSING {rec_true.slots} (refused, never substituted)")
        chk = H.check_frame_record(rec_true)
        if not chk["ok"]:
            raise RuntimeError(f"CTRL-FRAME failed for {log}/{tok}: {chk['problems']}")
        rec = rec_true
        if self.mode == "repeat":
            rec = self.hist.resolve(log, tok, "repeat")
            c2 = H.check_repeat_identity(rec_true, rec)
            if not c2["ok"]:
                raise RuntimeError(f"CTRL-REP-ID failed for {log}/{tok}: {c2['problems']}")
        imgs, ego = H.load_history(rec, self.frames.load, self.mode)
        return imgs, ego

    def __getitem__(self, i):
        log, tok = self.index.key_at(int(i))
        imgs, ego = self.fetch(log, tok)
        cal = torch.from_numpy(self.calib.get(log)) if self.calib is not None else torch.zeros(0, dtype=torch.float64)
        llog, ltok = self.label_key_at(i)
        return imgs, ego, cal, VL.token_targets(llog, ltok, fut_steps=self.fs, fut_source=self.fsrc)


class HistCollate:
    """module-level (picklable for Windows DataLoader workers).  Batch = (imgs [B,3,n_cam,3,H,W], cal, ego [B,3,3], targets)."""

    def __init__(self, fut_steps):
        self.fut_steps = fut_steps

    def __call__(self, items):
        imgs = torch.stack([x[0] for x in items])
        ego = torch.stack([x[1] for x in items])
        cal = torch.stack([x[2] for x in items]) if items[0][2].numel() else torch.zeros(len(items), 0, dtype=torch.float64)
        return imgs, cal, ego, VL.collate_targets([x[3] for x in items], fut_steps=self.fut_steps)


def ctx_from_images(model, img, cal, hist_frames):
    """the head's ctx through the REAL trunk path.  hist_frames 0: the parent's [B,T,D] (img [B,n_cam,3,H,W]).  hist_frames 3: img [B,3,n_cam,3,H,W] -> [B,3,T,D]: the trunk runs
    on every slot with that sample's rig calibration (the three frames of one sample are one log, hence one rig)."""
    if hist_frames == 0:
        return VT.visual_ctx(model, img, cal if cal.numel() else None)
    B, S = img.shape[0], img.shape[1]
    flat = img.reshape(B * S, *img.shape[2:])
    calf = cal.repeat_interleave(S, dim=0) if cal.numel() else None
    ctx = VT.visual_ctx(model, flat, calf)
    return ctx.reshape(B, S, ctx.shape[1], ctx.shape[2])


def head_forward(head, ctx, ego):
    """the head's forward through its own contract: ego goes in iff the BUILT head has W_ego (hist_ego 1); hist_frames 0 takes ctx [B,T,D] only."""
    if head.cfg.hist_frames == 0:
        return head(ctx)
    return head(ctx, ego if head.cfg.hist_ego else None)


def _slot0(img, hist_frames):
    return img[:, 0] if hist_frames else img


class MutantNoEgoHead(FH.ForecastHead):
    """GATE-ONLY deliberate regression (arm fcst_live_ego_term_dropped): W_ego is built and registered but its term is dropped from the keys: its gradient is exactly 0."""

    def keys(self, ctx, ego=None):
        return (ctx + self.e_time[None, :, None, :]).reshape(ctx.shape[0], -1, ctx.shape[3])


def head_grad_probe(model, head, batch, cfg, device, *, hist_frames, scope="all", detach=True, weights=None, mutate_head_detach=False):
    """vagt_train.head_grad_probe through the history input path: one forward + backward of the head loss.  Raw fields the gate re-judges, plus the gradient of `e_time` and `W_ego` by name.
    batch = (img, cal, ego, tgt) (hist_frames 3) or (img, cal, tgt) (hist_frames 0).  scope 'proj': only scene_proj armed (the ViT-L backbone runs under no_grad)."""
    if hist_frames:
        img, cal, ego, tgt = batch
        ego = ego.to(device)
    else:
        img, cal, tgt = batch
        ego = None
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
            ctx = ctx_from_images(model, img, cal if cal is not None else torch.zeros(0), hist_frames)
        else:
            with torch.no_grad():
                if hist_frames:
                    B0, S0 = img.shape[0], img.shape[1]
                    im = img.reshape(B0 * S0, *img.shape[2:])
                    calp = cal.repeat_interleave(S0, dim=0) if cal is not None else None
                else:
                    im = img.unsqueeze(1) if img.dim() == 4 else img
                    calp = cal
                B, N = im.shape[:2]
                tok = model.backbone(im.reshape(B * N, *im.shape[2:]))
                visual = tok.reshape(B, N * tok.shape[1], tok.shape[2]) + model._pos3d(im, N, calp)
            ctx = model.scene_proj(visual)
            if hist_frames:
                ctx = ctx.reshape(B0, S0, ctx.shape[1], ctx.shape[2])
        if detach and os.environ.get("VAGT_MUTATE_TRUNK_LEAK") != "1":
            ctx = ctx.detach()
        pred = head_forward(head, ctx, ego)
        if mutate_head_detach or os.environ.get("VAGT_MUTATE_DROP_LOSS") == "1":
            pred = {k: v.detach() for k, v in pred.items()}
        L = AH.vagt_loss(pred, tgt, weights or cfg.weights)
        if L["total"].requires_grad:
            L["total"].backward()
        named = list(head.named_parameters())
        hg = [(n, p.grad) for n, p in named if p.grad is not None]
        tg = [p.grad for p in armed if p.grad is not None]
        gabs = {n: float(g.abs().sum()) for n, g in hg}
        return {"scope": scope, "detach": bool(detach), "terms": {k: float(L[k]) for k in ("exist", "cls", "box", "yaw", "vel", "fut")}, "total": float(L["total"]), "n_counts": L["n"],
                "n_matched": L["n_matched"], "head_n": len(named), "head_n_with_grad": len(hg), "head_n_zero_grad": sum(1 for _, g in hg if float(g.abs().sum()) == 0.0),
                "head_zero_grad_names": [n for n, g in hg if float(g.abs().sum()) == 0.0] + [n for n, p in named if p.grad is None],
                "head_grad_abs": float(sum(g.abs().sum() for _, g in hg)) if hg else 0.0,
                "e_time_grad_abs": gabs.get("e_time"), "w_ego_grad_abs": (sum(v for n, v in gabs.items() if n.startswith("w_ego")) if any(n.startswith("w_ego") for n, _ in named) else None),
                "trunk_n_armed": len(armed), "trunk_n_with_grad": len(tg), "trunk_grad_abs_max": float(max((g.abs().max() for g in tg), default=torch.zeros(()))) if tg else 0.0}
    finally:
        for p in armed:
            p.requires_grad_(False)
            p.grad = None
        head.zero_grad(set_to_none=True)


class SyntheticHist(H.TrainHistIndex):
    """TEST FIXTURE (B-F1 stand-in, no files): token i of a log has frame ts i * 0.5 s, slot s is token i - s of the label store's sorted tokens; the first two tokens of every log have no
    history (MISSING).  Used by the tests (`_hist=`) and, in gate mode only, by `FCST_TEST_HIST=synthetic`.  Never reachable from a launch."""

    def __init__(self):
        pass

    def _resolve_true(self, log, token):
        toks = VL.log_tokens(log)
        i = toks.index(token)
        if i < 2:
            return H.HistRecord(log, token, "train", tuple(H.Missing(s, "no predecessor") for s in (0, 1, 2)), None, "n/a")
        pose = lambda j: (5.0 * j, 0.1 * j, 0.01 * j)           # noqa: E731
        slots = [H.FrameSlot(s, log, toks[i - s], i * 500_000 - H.OFFSETS_US[s], ((i - s) * 500_000,), pose(i - s)) for s in (0, 1, 2)]
        ego = tuple(H.relative_pose(slots[0].pose, s.pose) for s in slots)
        return H.HistRecord(log, token, "train", tuple(slots), ego, "db_ego_pose")


# ------------------------------------------------------------------------------------------------ preflight
def hist_preflight(hist, keys, mode: str) -> dict:
    """resolves EVERY key's history before any GPU time is spent: a key that is not READY (or fails CTRL-FRAME / CTRL-REP-ID) is counted; a launch refuses on a non-zero count."""
    n_missing, n_chk, ex = 0, 0, None
    for log, tok in keys:
        rt = hist.resolve(log, tok, "true")
        if rt.status != "READY":
            n_missing += 1
            ex = ex or f"{log}/{tok}"
            continue
        ok = H.check_frame_record(rt)["ok"]
        if mode == "repeat":
            ok = ok and H.check_repeat_identity(rt, hist.resolve(log, tok, "repeat"))["ok"]
        if not ok:
            n_chk += 1
            ex = ex or f"{log}/{tok}"
    return {"keys": len(keys), "not_ready": n_missing, "ctrl_failed": n_chk, "example": ex}


def _hist_frames_exist(fr, hist, mode, log, tok) -> bool:
    try:
        rec = hist.resolve(log, tok, mode)
        return rec.status == "READY" and all(os.path.isfile(p) for s in rec.slots for p in fr.paths(s.log, s.key))
    except (FileNotFoundError, KeyError, VT.FrameIndexMiss):
        return False


def _hist_ready(hist, mode, log, tok) -> bool:
    return hist.resolve(log, tok, mode).status == "READY"


def _frames_exist(fr, log, tok):
    return VTR._frames_exist(fr, log, tok)


# ------------------------------------------------------------------------------------------------ the launch token
def require_token(argv):
    """fail-closed, as the parent's: a launch needs a PASS token for a registered VAGT profile (refe_vagt_hf8 / _hf8_s1 / _hf8_rep once vagt_gate.py registers them).
    The token is never hand-written."""
    tok = os.environ.get(TOKEN_ENV)
    if not tok:
        raise SystemExit(f"REFUSED: no launch-gate token ({TOKEN_ENV} unset). Run `launch_gate.py run --profile refe_vagt_hf8|refe_vagt_hf8_s1|refe_vagt_hf8_rep` first (CLAUDE.md, PI 2026-09-26)")
    try:
        import gate_token as GT
        import vagt_gate as VG
    except ImportError as e:
        raise SystemExit(f"REFUSED: the VAGT gate is not importable ({e}): fail closed")
    prof = VG.profile_name_for_argv(argv)
    key = GT.load_key(None, create=False)
    ok, reasons, _ = GT.verify_token(tok, list(argv), vagt_paths.refe_dir().parent, key=key, profile=prof, data_flags=VG.profiles()[prof]["data_flags"] if hasattr(VG, "profiles") else VG.DATA_FLAGS)
    if not ok:
        raise SystemExit("REFUSED: the launch-gate token does not verify: " + " | ".join(r[:200] for r in reasons[:4]))
    return {"token": tok, "token_sha256": VT.sha256_file(tok), "profile": prof}


# ------------------------------------------------------------------------------------------------ run
def run(argv: list, _model=None, _hist=None) -> int:
    """`_model` / `_hist` are for tests only (a tiny REFe; a synthetic history index with `resolve(log, token, mode)`)."""
    a = build_parser().parse_args(argv)
    cfg = build_config(a)
    bad = hist_flag_refusals(cfg)
    if bad:
        raise SystemExit("REFUSED: " + " | ".join(bad))
    gate_mode = bool(cfg.smoke_steps or cfg.build_only)
    arm = os.environ.get(ARM_ENV) if gate_mode else None
    if not gate_mode:
        live = sorted(k for k in os.environ if k.startswith(FORBIDDEN_ENV_PREFIXES))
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
        model, meta, ckpt_sha = VT.load_trunk(VTR._TrunkCfg(cfg), device, test_cfg)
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
    hist_keys_sha_built = None
    if cfg.hist_frames:                                            # FCST: the key index IS the pinned list (HF_POOL_KEYS)
        hf_keys = read_hf_keys(cfg.hist_keys, cfg.hist_keys_sha256, set(pool_logs))
        hist_keys_sha_built = hashlib.sha256(open(cfg.hist_keys, "rb").read()).hexdigest()
        index = HfKeyIndex(hf_keys)
        if arm == "fcst_dvb_hist_keys_ignored":                    # deliberate regression: --vagt-hist-keys read and checked but the pool's own keys are trained on
            index = VTR.StoreKeyIndex(pool_logs)
        if arm == "fcst_dvb_hist_keys_sha_unbound":                # deliberate regression: the built record does not carry the list's sha256
            hist_keys_sha_built = "0" * 64
    else:
        index = VTR.StoreKeyIndex(pool_logs)
    audit = {"exclude_logs": len(excl), "exclude_logs_in_store": len(set(excl) & set(store_logs)), "include_logs": len(incl), "include_logs_in_store": len(set(incl) & set(store_logs)),
             "include_logs_in_excluded": len(set(incl) & set(excl)), "store_logs": len(store_logs), "pool_logs": len(pool_logs), "pool_keys": len(index),
             "pool_logs_in_excluded": len(set(pool_logs) & set(excl)), "pool_logs_outside_include": len(set(pool_logs) - set(incl))}
    if cfg.hist_frames:
        audit.update({"hist_keys_logs": len({k[0] for k in index.keys}), "hist_keys_outside_pool": sum(1 for k in index.keys if k[0] not in set(pool_logs))})
    if (audit["pool_logs_in_excluded"] or audit["pool_logs_outside_include"] or audit["include_logs_in_excluded"] or not pool_logs) and not gate_mode:
        raise SystemExit(f"REFUSED: exclusion audit failed: {audit}")
    fidx = VT.make_frame_index(VTR._TrunkCfg(cfg), tuple(model.cfg.cameras))
    if arm == "vagt_dvb_index_key_dropped" and index.keys:         # deliberate regression: the index silently lacks one training key
        lg0, t0_ = index.keys[0]
        fidx.logs[lg0] = {t: v for t, v in fidx.logs[lg0].items() if t != t0_}
    miss = sum(1 for k in index.keys if not fidx.has_key(*k))
    audit.update({"frame_index_sha256": ("0" * 64 if arm == "vagt_dvb_index_sha_unbound" else fidx.sha256), "frame_index_keys_missing": int(miss)})
    if miss and not gate_mode:
        raise SystemExit(f"REFUSED: --vagt-frame-index lacks {miss} training keys: refused, never skipped")

    # ---- the history index (B-F1) and its preflight
    mode_built = cfg.hist_mode
    if arm == "fcst_dvb_hist_mode_drift":                          # deliberate regression: the data path is built in the other mode than the argv names
        mode_built = "repeat" if cfg.hist_mode == "true" else "true"
    hist = None
    if cfg.hist_frames:
        if _hist is not None:
            hist = _hist
        elif gate_mode and os.environ.get("FCST_TEST_HIST") == "synthetic":      # GATE TESTS ONLY (a launch refuses every FCST_TEST_* variable): the synthetic history of the test fixture
            hist = SyntheticHist()
        else:
            hist = H.TrainHistIndex(frame_index=cfg.frame_index, idx=fidx.logs)
        if cfg.build_only or not gate_mode:
            pf = hist_preflight(hist, index.keys, mode_built)
            audit["hist_preflight"] = pf
            if (pf["not_ready"] or pf["ctrl_failed"]) and not gate_mode:
                raise SystemExit(f"REFUSED: {pf['not_ready']} training keys have a MISSING history and {pf['ctrl_failed']} fail CTRL-FRAME / CTRL-REP-ID (e.g. {pf['example']}): refused, never substituted")

    # ---- the head and its optimiser
    hcfg = cfg.head_cfg
    if arm == "vagt_dvb_fut_dropped":                              # deliberate regression: the future head is not built although the argv says so
        hcfg = dataclasses.replace(hcfg, fut_steps=0)
    if arm == "fcst_dvb_hist_frames_drift":                        # deliberate regression: the head is built single-frame although the argv says 3 frames
        hcfg = dataclasses.replace(hcfg, hist_frames=0, hist_ego=0)
    if arm == "fcst_dvb_hist_ego_drift" and hcfg.hist_frames:      # deliberate regression: the ego input is built the other way than the argv says
        hcfg = dataclasses.replace(hcfg, hist_ego=1 - hcfg.hist_ego)
    if arm == "fcst_live_ego_term_dropped" and hcfg.hist_frames and hcfg.hist_ego:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(hcfg.seed))
            head = MutantNoEgoHead(hcfg).to(device)
    else:
        head = FH.build_forecast_head(hcfg).to(device)
    weights = cfg.weights
    if arm == "vagt_dvb_weight_drift":                             # deliberate regression: the loss is built with a weight the argv did not say
        weights = dataclasses.replace(weights, vel=weights.vel * 2)
    lr_built = cfg.lr * (2.0 if arm == "vagt_dvb_lr_drift" else 1.0)
    opt = torch.optim.AdamW(list(head.parameters()), lr=lr_built, weight_decay=VT.WEIGHT_DECAY)
    epochs_built = 1 if arm == "vagt_dvb_epochs_drift" else cfg.epochs
    derange_facts_built = VTR.derange_facts(VTR.label_map_for(len(index), cfg.label_derange, arm), len(index), cfg.label_derange)
    steps_epoch = len(index) // batch
    cap = steps_epoch * epochs_built // cfg.accum                  # FCST: the updates the declared drop_last epochs can feed; the card's epoch cap BINDS below max-updates (sec 3)
    total = min(cfg.max_updates, cap)
    if cfg.smoke_steps:
        total = cfg.smoke_steps
    if total <= 0:
        raise SystemExit(f"REFUSED: {len(index)} keys, batch {batch}, {epochs_built} epoch(s), accum {cfg.accum} feed {cap} updates")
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
             # FCST: the history levers as BUILT (head facts from the built head, mode from the data path's mode, keys from the sampler's index)
             "hist_frames": facts["hist_frames"], "hist_ego": facts["hist_ego"], "hist_mode": mode_built, "hist_keys_sha256": hist_keys_sha_built,
             "hist_keys_n": (len(index) if cfg.hist_frames else None), "e_time_built": facts["e_time_built"], "w_ego_built": facts["w_ego_built"], "n_hist_params": facts["n_hist_params"],
             "e_time_shape": facts["e_time_shape"], "n_slots": N_SLOTS if cfg.hist_frames else 1, "slot_offsets_s": list(FH.SLOT_OFFSETS_S) if cfg.hist_frames else [0.0],
             "sampler": {"kind": "DataLoader(shuffle=True, generator=manual_seed(seed), drop_last=True), re-iterated per epoch (vdt_train.EpochStream)", "n_keys": len(index), "steps_per_epoch": steps_epoch,
                         "epochs_declared": epochs_built, "updates_reachable": total <= cap, "epoch_cap_updates": cap, "epoch_cap_binds": cap < cfg.max_updates}}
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
        fr = VTR.SynthFrames(len(cams), model.cfg.img_h, model.cfg.img_w)
    else:
        fr = VT.FrameReader(cfg.frames, cams, model.cfg.img_h, model.cfg.img_w, fidx)
    if cfg.hist_frames:
        if cfg.smoke_steps and cfg.smoke_pool == "hc40":
            keys = VT.KeyList([k for k in VTR.StoreKeyIndex(smoke_logs).keys if _hist_ready(hist, mode_built, *k) and (cfg.smoke_synth_frames or _hist_frames_exist(fr, hist, mode_built, *k))])
        elif cfg.smoke_steps and not cfg.smoke_synth_frames:
            keys = VT.KeyList([k for k in index.keys if _hist_frames_exist(fr, hist, mode_built, *k)])
        else:
            keys = index
    elif cfg.smoke_synth_frames:
        keys = VTR.StoreKeyIndex(smoke_logs)
    else:
        keys = VTR.StoreKeyIndex(smoke_logs) if cfg.smoke_steps else index
        if cfg.smoke_steps:
            keys = VT.KeyList([k for k in keys.keys if _frames_exist(fr, *k)])
    if not len(keys) >= batch:
        raise SystemExit(f"REFUSED: {len(keys)} keys with frames, batch {batch}")
    lmap = VTR.label_map_for(len(keys), cfg.label_derange, arm)
    if cfg.hist_frames:
        ds = HistData(keys, fr, calib, hist, mode_built, cfg.fut_steps, cfg.fut_source, lmap)
        coll = HistCollate(cfg.fut_steps)
    else:
        ds = VTR.VagtData(keys, fr, calib, cfg.fut_steps, cfg.fut_source, lmap)
        coll = VTR.make_collate(cfg.fut_steps)
    ds_derange = {**VTR.derange_facts(lmap, len(keys), cfg.label_derange), "dataset_fixed_points": int(sum(1 for i in range(len(keys)) if ds.label_key_at(i) == keys.key_at(i))), "dataset_n": len(keys)}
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
    H3 = bool(cfg.hist_frames)

    def unpack(b):
        """(img, cal, ego|None, tgt) from either batch layout"""
        return (b[0], b[1], b[2], b[3]) if H3 else (b[0], b[1], None, b[2])

    def save(upd):
        p = out / "vagt_head.pt"
        sd = head.state_dict()
        if arm == "vagt_ckpt_head_dropped":
            sd = {k: (v * 0 if i == 0 else v) for i, (k, v) in enumerate(sd.items())}
        VT.ckpt_io.atomic_save({"format": FORMAT, "head": sd, "opt": opt.state_dict(), "update": upd,
                                "meta": {"head_config": dataclasses.asdict(hcfg), "weights": dataclasses.asdict(weights), "ckpt_sha256": ckpt_sha, "exclude_sha256": built["exclude_sha256"],
                                         "include_sha256": built["include_sha256"], "tool": TOOL, "seed": cfg.seed, "fut_source": cfg.fut_source, "label_derange": cfg.label_derange,
                                         "hist": {"frames": cfg.hist_frames, "mode": mode_built, "ego": cfg.hist_ego, "keys_sha256": hist_keys_sha_built, "keys_n": built["hist_keys_n"]}}}, str(p))
        return p

    probe, first = None, None
    if cfg.smoke_steps:
        first = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=coll)))
        fimg, fcal, fego, ftgt = unpack(first)
        fb = (fimg, fcal, fego, ftgt) if H3 else (fimg, fcal, ftgt)
        scope = "all" if sum(p.numel() for p in trunk_params) < 50_000_000 else "proj"
        probe = {"live": head_grad_probe(model, head, fb, cfg, device, hist_frames=cfg.hist_frames, scope=scope, weights=weights, mutate_head_detach=(arm == "vagt_live_head_detached")),
                 "zero_w": head_grad_probe(model, head, fb, cfg, device, hist_frames=cfg.hist_frames, scope=scope, weights=AH.VagtLossWeights(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                 "positive_control": head_grad_probe(model, head, fb, cfg, device, hist_frames=cfg.hist_frames, scope=scope, detach=False, weights=weights)}
        probe["ctx_parity"] = VT.ctx_parity(model, _slot0(fimg, cfg.hist_frames)[:2], fcal[:2], device)
        log({"event": "probe", **probe})

    t0 = time.time()
    model.eval()
    upd, micro = 0, 0
    acc = {k: 0.0 for k in ("total", "exist", "cls", "box", "yaw", "vel", "fut")}
    n_acc = 0
    stream = VT.EpochStream(dl)
    while upd < total:
        img, cal, ego, tgt = unpack(stream.next())
        if first is None:
            first = (img.clone(), cal.clone(), ego.clone(), {k: v.clone() for k, v in tgt.items()}) if H3 else (img.clone(), cal.clone(), {k: v.clone() for k, v in tgt.items()})
        img, cal = img.to(device), cal.to(device)
        tgt = {k: v.to(device) for k, v in tgt.items()}
        if H3:
            ego = ego.to(device)
        with torch.no_grad(), amp():
            ctx = ctx_from_images(model, img, cal, cfg.hist_frames)
        with amp():
            pred = head_forward(head, ctx, ego)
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
        fi, fc = (first[0][:2], first[1][:2])
        pctx = ctx_from_images(model, fi.to(device), fc.to(device), cfg.hist_frames)
        pego = first[2][:2].to(device) if H3 else None
        po = head_forward(head, pctx, pego)
    head.train()
    np.savez(out / "probe.npz", ctx_in=pctx.cpu().numpy(), **({"ego_in": pego.cpu().numpy()} if H3 else {}), **{k: v.float().cpu().numpy() for k, v in po.items()})
    done = {"updates": upd, "trunk_state_sha256_before": trunk_before, "trunk_state_sha256_after": trunk_after, "trunk_unchanged": trunk_before == trunk_after, "epochs_completed": stream.epoch,
            "vagt_head_sha256": VT.sha256_file(p), "seconds": time.time() - t0, "token": tok, "probe": probe, "synthetic_frames": bool(cfg.smoke_synth_frames), "label_derange": ds_derange}
    (out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print(f"ZZVAGT_TRAIN_DONE updates {upd} trunk_unchanged {done['trunk_unchanged']}", flush=True)
    return 0 if done["trunk_unchanged"] else 3


def main(argv=None) -> int:
    return run(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
