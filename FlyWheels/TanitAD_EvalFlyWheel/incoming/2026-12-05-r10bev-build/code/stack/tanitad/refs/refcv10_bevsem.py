"""refcv10 L3 / R10-BEV -- a BEV semantic head on the planner's own pooled BEV, trained on NAVSIM BEV-semantic labels
(REFCV10_PLAN sec. 3 L3 + sec. 4.2 branch F; the flag's contract with the trainer, in the shape `box_depth_aux_flag.py` set).

What it is (and the ONE thing it changes)
-----------------------------------------
* `BevSemHead`: conv3x3(96 -> 64) + ReLU + conv1x1(64 -> 7) + bilinear x2 upsample (TransFuser's own head recipe: 3x3, ReLU, 1x1,
  Upsample) on `out["perception"]["bev_feats"]` -- the pooled `[B, 96, 120, 64]` planner BEV (`bev_source = map_hires_pool`) that
  `bev_wp` samples at the candidates' waypoints. NOT detached: the CE reaches the BEV projection, the 0.25 m BEV encoder, the lift and
  the trunk (R3 of the 2026-09-17 ruling, the tactical decoder's own precedent). Output `[B, 7, 240, 128]`: x forward 0..60 m, y +-16 m at 0.25 m.
* labels: NAVSIM BEV-semantic classes (`refcv10_bevsem_labels.py`: TransFuser's builder, same frame as the planner BEV), one uint8 map per
  NAVSIM token at t0, joined to the window by (clip_id, raw row) in `V3Dataset.__getitem__`.
* loss: plain mean cross-entropy over the labelled windows (TransFuser: `F.cross_entropy`, no class weights), `ignore_index = 255`.
  TRAINING ONLY: the head is called by `loss_term` and nowhere else, so every eval forward is the OFF forward, bit for bit.

REACHABILITY (CLAUDE.md "built, tested, unreachable"), one hop per line, each pinned in tests/test_r10_bevsem.py:
  argv `--r10-bev-sem` / `--w-r10-bev-sem` / `--r10-bev-labels` / `--r10-bev-labels-md5` (defaults off / 0.0 / None / None; ALL FOUR named in the arm's argv)
  -> `pin_args` (both directions) -> `attach(model, args)` (train(), right after `_bda.attach`: `model._perception.r10_bev_sem` + `model._w_r10_bev_sem`)
  -> `attach_dataset(ds, args, sid2clip)` (train(), before the DataLoader: `ds._r10_bev`, a join of EVERY window, refusing a gap)
  -> V3Dataset.__getitem__ -> `item_fields` (`r10_bev_sem` uint8 [240, 128], `r10_bev_label` bool) -> default collate
  -> `compute_losses_v3` -> `loss_term(model, out, batch, device, extra)` (reads `out["perception"]["bev_feats"]`) -> `loss = loss + term` -> `.backward()`.

Inference inputs: vision + nav + measured ego motion ONLY. The labels use the map and the annotations (privileged), at label time only; the head is
not called at inference. No goal input and no situation-classifier output is added.
"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tanitad.refs import refcv10_bevsem_labels as L

Tensor = torch.Tensor

FLAG, DEST = "--r10-bev-sem", "r10_bev_sem"
W_FLAG, W_DEST = "--w-r10-bev-sem", "w_r10_bev_sem"
LABELS_FLAG, LABELS_DEST = "--r10-bev-labels", "r10_bev_labels"
MD5_FLAG, MD5_DEST = "--r10-bev-labels-md5", "r10_bev_labels_md5"
HEAD_ATTR = "r10_bev_sem"
#: the head hangs on the perception branch, so its state_dict keys sit under the rig's allowed root `_perception` (as C3's depth head)
KEY_PREFIX = "_perception." + HEAD_ATTR + "."
WEIGHT_ATTR = "_w_r10_bev_sem"
BATCH_KEYS = ("r10_bev_sem", "r10_bev_label")
SCHEMA = "tanitad.refcv10_bevsem/1"
#: TransFuser `bev_features_channels` = 64; `bev_upsample_factor` = 2 (planner 0.5 m -> label 0.25 m)
D_HIDDEN = 64
UPSAMPLE = 2
#: a launch whose label store covers fewer than this fraction of the run's windows is REFUSED (a masked window is a counted, silent subset)
MIN_COVERAGE = 0.999
SEED_OFFSET = 1_010_020


@dataclasses.dataclass(frozen=True, slots=True)
class R10BevConfig:
    """Declared configuration. FROZEN + slots: an undeclared attribute raises (G-HYG). Stamped in config.json[r10_bev_sem], read back by G-DVB."""
    enabled: bool = False
    w: float = 0.0
    d_hidden: int = D_HIDDEN
    upsample: int = UPSAMPLE
    n_classes: int = L.N_CLASSES
    seed: int = 0


class BevSemHead(nn.Module):
    """[B, d_in, X, Y] (the pooled planner BEV, X = x forward) -> [B, 7, X*up, Y*up] logits. Default (non-zero) init on BOTH convs: a
    zero-init last layer would make step 0's gradient into the BEV exactly zero -- the zero-grad trap this programme has paid for five times."""

    def __init__(self, d_in: int, d_hidden: int = D_HIDDEN, n_classes: int = L.N_CLASSES, upsample: int = UPSAMPLE):
        super().__init__()
        self.d_in, self.d_hidden, self.n_classes, self.upsample = int(d_in), int(d_hidden), int(n_classes), int(upsample)
        self.conv = nn.Conv2d(self.d_in, self.d_hidden, kernel_size=3, stride=1, padding=1, bias=True)
        self.cls = nn.Conv2d(self.d_hidden, self.n_classes, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, bev: Tensor) -> Tensor:
        x = self.cls(F.relu(self.conv(bev.to(self.conv.weight.dtype))))
        return F.interpolate(x, scale_factor=float(self.upsample), mode="bilinear", align_corners=False)


# ------------------------------------------------------------------------------------------------------------------ #
# argv contract                                                                                                       #
# ------------------------------------------------------------------------------------------------------------------ #
def is_on(args) -> bool:
    return bool(getattr(args, DEST, False))


def config_from_args(args) -> R10BevConfig:
    return R10BevConfig(enabled=is_on(args), w=float(getattr(args, W_DEST, 0.0) or 0.0), seed=int(getattr(args, "seed", 0) or 0))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, action="store_true",
                   help="R10-BEV: a BEV semantic head (7 NAVSIM/TransFuser classes) on the planner's pooled BEV (`--bev-source map_hires_pool`), trained on "
                        "NAVSIM BEV-semantic labels (--r10-bev-labels). Training-only; not called at inference. Needs --w-r10-bev-sem > 0.")
    g.add_argument(W_FLAG, dest=W_DEST, type=float, default=0.0,
                   help="R10-BEV cross-entropy weight; REQUIRED > 0 with --r10-bev-sem. Default 0.0 = the zero-default invariant")
    g.add_argument(LABELS_FLAG, dest=LABELS_DEST, type=str, default=None,
                   help="R10-BEV: the label store (`tanitad.r10_bev_sem/1` npz built by scripts/build_r10_bev_labels.py) covering every train token")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None, help="R10-BEV: the label store's md5 (the launch binds the exact labels)")


def pin_args(args) -> None:
    """The lever's refusals, BOTH directions (the `tac_goal_tok_head` / `--w-tac-goal` default-0.0 class). OFF + no orphan: a no-op."""
    on, w = is_on(args), float(getattr(args, W_DEST, 0.0) or 0.0)
    labels, md5 = getattr(args, LABELS_DEST, None), getattr(args, MD5_DEST, None)
    if not on:
        if w != 0.0 or labels or md5:
            raise SystemExit(f"[r10-bev] {W_FLAG} {w:g} / {LABELS_FLAG} / {MD5_FLAG} without {FLAG}: they would reach nothing (a dead flag)")
        return
    bad = []
    if not w > 0.0:
        bad.append(f"{W_FLAG} is {w:g}: the head would be built and never trained; name a positive weight in the argv")
    if not labels:
        bad.append(f"{LABELS_FLAG} is not set: no labels, nothing to train on")
    if not md5:
        bad.append(f"{MD5_FLAG} is not set: the launch must bind the exact label file")
    if str(getattr(args, "map_hires", "off") or "off") != "on":
        bad.append("--map-hires is not `on`: the 0.25 m BEV the planner's pooled BEV reads exists only with the 10 cm branch")
    if str(getattr(args, "bev_source", "") or "") != "map_hires_pool":
        bad.append("--bev-source is not `map_hires_pool`: the head's input is the pooled planner BEV (`out['perception']['bev_feats']`)")
    if not getattr(args, "v2_cache", None):
        bad.append("--v2-cache is not set: the labels join on the run's clips")
    from tanitad.train import map_only_ft as _mof
    if _mof.is_on(args):
        bad.append("a --r8-train-only-map / --r9-train-only freeze is declared: the NEW head would stay at its random init")
    if bad:
        raise SystemExit(f"[r10-bev] {FLAG} refused:\n  - " + "\n  - ".join(bad))


def _head(model):
    br = getattr(model, "_perception", None)
    return None if br is None else getattr(br, HEAD_ATTR, None)


def attach(model, args) -> R10BevConfig:
    """Build the head on `model._perception` iff `--r10-bev-sem`. MUST run BEFORE `build_optimizer` (its parameters have to be in the
    optimiser) and before any resume. OFF: nothing is built, nothing is touched -- the state_dict, the optimiser and every forward are
    bit-identical to the A1X-C build. The init draws run in a forked RNG with a dedicated seed, so no other parameter's draw moves."""
    cfg = config_from_args(args)
    if not cfg.enabled:
        return cfg
    br = getattr(model, "_perception", None)
    pool = getattr(getattr(br, "bev_pool", None), "d_out", None)
    if br is None or pool is None:
        raise SystemExit("[r10-bev] no pooled planner BEV is built (`--bev-source map_hires_pool` builds `model._perception.bev_pool`): the head has nowhere to hang")
    if getattr(br, HEAD_ATTR, None) is not None:
        raise SystemExit("[r10-bev] the BEV semantic head is already attached")
    dev = next(br.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(cfg.seed) + SEED_OFFSET)     # the CPU generator ONLY: `torch.manual_seed` would also reseed (and not restore) every CUDA generator
        head = BevSemHead(int(pool), cfg.d_hidden, cfg.n_classes, cfg.upsample)
    setattr(br, HEAD_ATTR, head.to(dev))
    setattr(model, WEIGHT_ATTR, float(cfg.w))
    return cfg


# ------------------------------------------------------------------------------------------------------------------ #
# the dataset side: join EVERY window at launch, emit fixed keys                                                       #
# ------------------------------------------------------------------------------------------------------------------ #
class LabelSource:
    """What `V3Dataset.__getitem__` needs: the store and the sid -> clip table. Read-only, picklable, fork-safe."""

    def __init__(self, store: L.BevSemStore, sid2clip: dict):
        self.store, self.sid2clip = store, dict(sid2clip)
        self.shape = tuple(store.spec.shape)

    def empty(self) -> dict:
        return {"r10_bev_sem": torch.full(self.shape, L.IGNORE, dtype=torch.uint8), "r10_bev_label": torch.tensor(False)}


def item_fields(src: LabelSource, sid: int, raw_row: int) -> dict:
    """ALWAYS both keys, for every window, labelled or not (the `nav_args` convention: a batch that sometimes carries the key would make the
    loss-time refusal fire at random). A window with no record is all-255 + label False: zero supervised cells, counted -- never a zero map."""
    cid = src.sid2clip.get(int(sid))
    a = None if cid is None else src.store.get(cid, int(raw_row))
    if a is None:
        return src.empty()
    return {"r10_bev_sem": torch.from_numpy(a), "r10_bev_label": torch.tensor(True)}


def attach_dataset(ds, args, sid2clip: dict) -> dict:
    """Train-time wiring (`train()`, BEFORE the DataLoader). OFF: touches nothing. Loads the store (md5 bound), joins EVERY window of the
    run through the store's own lookup at k = t + w - 1 + raw_offset, REFUSES a store whose `now_row` is not that k, and REFUSES a
    coverage below `MIN_COVERAGE`. Returns the census config.json stamps."""
    if not is_on(args):
        return {}
    store = L.BevSemStore(args.r10_bev_labels, expect_md5=args.r10_bev_labels_md5)
    src = LabelSource(store, sid2clip)
    w = int(ds.window)
    n, hit, bad_row, no_clip = 0, 0, 0, 0
    for e_i, t in ds.index:
        ep = ds.episodes[e_i]
        k = int(t) + w - 1 + int(ds._raw_offset(ep))
        n += 1
        if k != store.now_row:
            bad_row += 1
            continue
        cid = src.sid2clip.get(int(ep.episode_id))
        if cid is None:
            no_clip += 1
        elif store.has(cid, k):
            hit += 1
    if bad_row:
        raise SystemExit(f"[r10-bev] ⛔ {bad_row} of {n} windows are not at the label's instant (raw row {store.now_row}): the labels are the t0 frame of "
                         f"a NAVSIM token; run with --window-starts first so every token-episode contributes exactly its t0 window")
    frac = hit / max(n, 1)
    if frac < MIN_COVERAGE:
        raise SystemExit(f"[r10-bev] ⛔ the label store covers {hit} of {n} windows ({frac:.4f} < {MIN_COVERAGE}; {no_clip} windows have no clip in the "
                         f"manifest): the head would train on a masked subset. Rebuild the labels for every train token")
    ds._r10_bev = src
    return {"path": store.path, "md5": store.md5, "n_windows": n, "n_labelled": hit, "frac": frac, "frame": dict(store.meta["frame"]),
            "shape": list(store.spec.shape), "now_row": store.now_row, "source": store.meta.get("source"), "builder": store.meta.get("builder")}


# ------------------------------------------------------------------------------------------------------------------ #
# the loss                                                                                                             #
# ------------------------------------------------------------------------------------------------------------------ #
def bev_ce(logits: Tensor, target: Tensor, label: Tensor) -> tuple:
    """logits [B, 7, H, W]; target uint8 [B, H, W] (255 = ignore); label [B] bool. Returns (loss, n_cells). A batch with no labelled cell
    returns an EXACT 0.0 still attached to the logits (`logits.sum() * 0`): the backward is defined and the gradient is exactly zero --
    the labeller-OFF control."""
    sel = label.to(torch.bool).nonzero(as_tuple=False).flatten()
    if int(sel.numel()) == 0:
        return logits.sum() * 0.0, 0
    tg = target.index_select(0, sel.to(target.device)).long()
    n = int((tg != L.IGNORE).sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits.float().index_select(0, sel.to(logits.device)), tg.to(logits.device), ignore_index=L.IGNORE), n


def class_signal(logits: Tensor, target: Tensor, label: Tensor) -> dict:
    """no_grad telemetry on the labelled windows: pixel accuracy, mean IoU over the classes present, and per-class IoU (a LOG row, not a loss)."""
    with torch.no_grad():
        sel = label.to(torch.bool).nonzero(as_tuple=False).flatten().to(logits.device)
        if int(sel.numel()) == 0:
            return {}
        pr = logits.index_select(0, sel).argmax(1)
        tg = target.index_select(0, sel.to(target.device)).long().to(pr.device)
        ok = tg != L.IGNORE
        out = {"r10_bev_sem_acc": float(((pr == tg) & ok).sum()) / max(int(ok.sum()), 1)}
        ious = []
        for c, nm in enumerate(L.CLASS_NAMES):
            p, g = (pr == c) & ok, (tg == c) & ok
            u = int((p | g).sum())
            if u > 0:
                v = float((p & g).sum()) / u
                out[f"r10_bev_sem_iou_{nm}"] = v
                ious.append(v)
        out["r10_bev_sem_miou"] = float(sum(ious) / len(ious)) if ious else 0.0
        return out


def loss_term(model, out: dict, batch: dict, device, extra: dict):
    """The weighted term, or `None` (head not built, or an EVAL forward: training-only). Writes `extra["r10_bev_sem"]` (the unweighted CE)
    and its census. Called by `compute_losses_v3`; the head is called HERE and nowhere else. Every missing input REFUSES (never skips)."""
    head = _head(model)
    if head is None or not model.training:
        return None
    bev = (out.get("perception") or {}).get("bev_feats")
    if bev is None:
        raise SystemExit("[r10-bev] the head is built but the forward's perception output carries no `bev_feats` (the pooled planner BEV): nothing to read")
    miss = [k for k in BATCH_KEYS if k not in batch]
    if miss:
        raise SystemExit(f"[r10-bev] the batch carries no {miss}: the head is built but the dataset hook is not (attach_dataset / V3Dataset.__getitem__). "
                         f"Refuse: the term is neither skipped nor rebuilt on the step")
    logits = head(bev)
    tg, lab = batch["r10_bev_sem"].to(device), batch["r10_bev_label"].to(device)
    if tuple(tg.shape[-2:]) != tuple(logits.shape[-2:]) or int(tg.shape[0]) != int(logits.shape[0]):
        raise SystemExit(f"[r10-bev] logits {tuple(logits.shape)} and labels {tuple(tg.shape)} disagree: the head's grid is not the label frame "
                         f"(a silent resize would be a different target)")
    loss, n = bev_ce(logits, tg, lab)
    extra["r10_bev_sem"] = loss
    extra["r10_bev_n_windows"] = float(lab.shape[0])
    extra["r10_bev_n_labelled"] = float(int(lab.sum()))
    extra["r10_bev_n_cells"] = float(n)
    for k, v in class_signal(logits.detach(), tg, lab).items():
        extra[k] = v
    return float(getattr(model, WEIGHT_ATTR)) * loss


def stamp(model, args) -> dict | None:
    """config.json[r10_bev_sem]: what the launch declares AND what was built (G-DVB compares). None when OFF (a default config is unchanged)."""
    head = _head(model)
    if head is None:
        return None
    return {"schema": SCHEMA, "declared": dataclasses.asdict(config_from_args(args)), "built": True,
            "n_params": int(sum(p.numel() for p in head.parameters())), "d_in": head.d_in, "d_hidden": head.d_hidden, "n_classes": head.n_classes,
            "upsample": head.upsample, "key_prefix": KEY_PREFIX, "classes": list(L.CLASS_NAMES), "frame": dataclasses.asdict(L.PLANNER_FRAME),
            "input": "out['perception']['bev_feats'] (the pooled planner BEV, NOT detached)", "loss": "mean CE over labelled windows, ignore_index 255, no class weights (TransFuser)",
            "training_only": "called by loss_term only; never by RefCV3Model.forward", "labels": getattr(args, LABELS_DEST, None), "labels_md5": getattr(args, MD5_DEST, None),
            "dose": "--w-r10-bev-sem is the weight (fixed), or the INITIAL weight when --r10-bev-share-target is set: then tanitad/train/bev_dose_ctl.py (the K2DC design on this term) holds the term's trunk-gradient share (PREREG_R10BEV sec. 7 item 5)"}


# ------------------------------------------------------------------------------------------------------------------ #
# G-DVB                                                                                                                #
# ------------------------------------------------------------------------------------------------------------------ #
def dvb_check(model, args) -> list:
    """`built` lever: declared <=> the head is built on `model._perception`, with the pooled BEV's width, 7 classes and the x2 upsample."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, head = is_on(args), _head(model)
    out = []
    if declared != (head is not None):
        out.append(Mismatch(DEST, declared, head is not None, "model._perception." + HEAD_ATTR, "argv and the build disagree"))
    if head is not None:
        pool = int(model._perception.bev_pool.d_out)
        for what, want, got, where in (("BEV input width", pool, int(head.conv.in_channels), KEY_PREFIX + "conv.in_channels"),
                                       ("classes", L.N_CLASSES, int(head.cls.out_channels), KEY_PREFIX + "cls.out_channels"),
                                       ("upsample", UPSAMPLE, int(head.upsample), KEY_PREFIX + "upsample"),
                                       ("hidden", D_HIDDEN, int(head.conv.out_channels), KEY_PREFIX + "conv.out_channels")):
            if want != got:
                out.append(Mismatch(DEST, f"{what} {want}", got, "model._perception." + HEAD_ATTR, "the head is not the one the BEV / label frame need"))
    return out


def dvb_check_weight(model, args) -> list:
    """`loss` lever: the argv's weight equals the attribute the loss multiplies by, and a weight needs the head."""
    from tanitad.train.declared_vs_built import Mismatch
    declared = float(getattr(args, W_DEST, 0.0) or 0.0)
    built = float(getattr(model, WEIGHT_ATTR, 0.0) or 0.0)
    out = []
    if abs(declared - built) > 1e-12:
        out.append(Mismatch(W_DEST, declared, built, "model." + WEIGHT_ATTR, "argv and the weight the LOSS multiplies by disagree"))
    if declared > 0.0 and _head(model) is None:
        out.append(Mismatch(W_DEST, declared, "no head", "model._perception." + HEAD_ATTR, "a weight with no head multiplies nothing"))
    return out


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(W_DEST, "loss", dvb_check_weight)
    register(LABELS_DEST, "elsewhere", reason="the label store path: `pin_args` refuses it unset; `attach_dataset` loads it, joins EVERY window and refuses a gap; "
                                              "G-LIVE shows r10_bev_n_labelled == the batch on every row")
    register(MD5_DEST, "elsewhere", reason="the label store's md5, checked at load (`BevSemStore`): a different file is a different experiment")
