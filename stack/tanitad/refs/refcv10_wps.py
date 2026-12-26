"""refcv10 P1 / R10-WPS -- waypoint scene supervision on the `bev_wp` samples (PERCEPTION_REFCV10 row P1; the flag's contract with the trainer, in the shape
`refcv10_bevsem.py` set).

The ONE thing it changes
------------------------
A1's planner reads the scene through `BEVWaypointSampler` (`refc_bev_coupling.py`): at each decoder layer the pooled planner BEV is projected (`value_proj`, 1x1) and
bilinearly sampled at the candidate's OWN waypoints -> `sampled` [B, d_model, N, S]. Knocking those gates out costs A1 23.37 PDMS, yet no loss ever told that tensor what a
waypoint IS. R10-WPS adds, per decoder layer, a small head on `sampled` (the very tensor the plan reads, not detached) that predicts, for each (candidate, waypoint):
(1) drivable yes/no, (2) agent-occupied at that waypoint's own time yes/no, (3) the clipped distance to the nearest agent at that time -- against labels from NAVSIM's map
and future agent boxes (`refcv10_wps_labels.py`, evaluated ONLINE at the sampled address in the t0 ego frame).

* loss: per layer `BCE(drivable) + BCE(occupied) + L1(sigmoid(dist), min(d, 10 m) / 10 m)`, each a mean over the VALID waypoint cells (inside the BEV grid, <= 4 s, a labelled
  window); the mean over the layers; times `--w-r10-wps`. No class weights: the probabilities stay calibrated (a later veto / scorer reads them).
* the head sits on `model._perception.r10_wps` (an allowed state_dict root), one `WpsHead` per decoder layer that has a sampler; it is TRAINING ONLY: it is called by
  `loss_term` and nowhere else, so every eval forward is the OFF forward bit for bit.
* the tap: `BEVWaypointSampler.forward` appends `(layer, sampled, pos)` to `self._wps_tap` iff the tap is set AND the module is in training mode (the sampler's `pos` is the
  address it actually sampled: the noised path in training). `loss_term` takes and clears the list. With the tap unset the sampler is the tip's, line for line.

Admissibility (PI rulings 2026-08-03): labels may use the map and FUTURE agents (privileged, label time only); inference is vision-only and gets no new input. Nothing here is
a goal input, nothing reads the situation classifier, and `sampled` is the only tensor the head sees.

REACHABILITY, one hop per line, each pinned in tests/test_r10_wps.py
  argv `--r10-wps` / `--w-r10-wps` / `--r10-wps-labels` / `--r10-wps-labels-md5` (off / 0.0 / None / None; ALL FOUR named in the arm's argv)
  -> `pin_args` (both directions; needs `--bev-coupling`) -> `attach(model, args)` (train(), right after `_r10b.attach`: heads on `model._perception.r10_wps`, the tap on every
  sampler, `model._w_r10_wps`) -> `attach_dataset(ds, args, sid2clip)` (before the DataLoader: `ds._r10_wps`, a join of EVERY window) -> V3Dataset.__getitem__ -> `item_fields`
  -> default collate -> `begin(model)` (before the forward) -> the sampler's tap -> `compute_losses_v3` -> `loss_term` -> `loss = loss + term` -> `.backward()`.
"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tanitad.refs import refc_v3 as v3
from tanitad.refs import refcv10_wps_labels as L

Tensor = torch.Tensor

FLAG, DEST = "--r10-wps", "r10_wps"
W_FLAG, W_DEST = "--w-r10-wps", "w_r10_wps"
LABELS_FLAG, LABELS_DEST = "--r10-wps-labels", "r10_wps_labels"
MD5_FLAG, MD5_DEST = "--r10-wps-labels-md5", "r10_wps_labels_md5"
HEAD_ATTR = "r10_wps"
KEY_PREFIX = "_perception." + HEAD_ATTR + "."
WEIGHT_ATTR = "_w_r10_wps"
TAP_ATTR = "_r10_wps_tap"
BATCH_KEYS = ("r10_wps_drv", "r10_wps_boxes", "r10_wps_bvalid", "r10_wps_label")
SCHEMA = "tanitad.refcv10_wps/1"
D_HIDDEN = 64
N_OUT = 3                                                  # drivable logit, occupied logit, distance (pre-sigmoid)
MIN_COVERAGE = 0.999
SEED_OFFSET = 1_010_030
#: waypoint slot s is at V3_HORIZONS[s] / 10 s. DERIVED from the model's own horizon table, never typed (a derived constant that silently changes the experiment).
WP_TIMES_S = tuple(h * 0.1 for h in v3.V3_HORIZONS)
N_SLOTS = len(WP_TIMES_S)
LABEL_SLOTS = tuple(s for s, t in enumerate(WP_TIMES_S) if t <= L.LABEL_HORIZON_S + 1e-9)
N_LAB = len(LABEL_SLOTS)
#: the OpenScene frame k = t / 0.5 s of each labelled slot
SLOT_FRAMES = tuple(int(round(WP_TIMES_S[s] / L.DT_FRAME_S)) for s in LABEL_SLOTS)
assert LABEL_SLOTS == tuple(range(N_LAB)) and all(abs(WP_TIMES_S[s] / L.DT_FRAME_S - f) < 1e-9 for s, f in zip(LABEL_SLOTS, SLOT_FRAMES)) and max(SLOT_FRAMES) <= L.N_FRAMES, \
    "the labelled slots must be a prefix of the model's horizons, each on an OpenScene frame, within the stored frames"


@dataclasses.dataclass(frozen=True, slots=True)
class R10WpsConfig:
    """Declared configuration. FROZEN + slots: an undeclared attribute raises (G-HYG). Stamped in config.json[r10_wps], read back by G-DVB."""
    enabled: bool = False
    w: float = 0.0
    d_hidden: int = D_HIDDEN
    w_drv: float = 1.0
    w_occ: float = 1.0
    w_dist: float = 1.0
    d_clip_m: float = L.D_CLIP_M
    ego_half_width_m: float = L.EGO_HALF_WIDTH_M
    label_horizon_s: float = L.LABEL_HORIZON_S
    seed: int = 0


class WpsHead(nn.Module):
    """[B, N, S, d_in] -> [B, N, S, 3]: Linear + step embedding + ReLU + Linear. DEFAULT (non-zero) init on both linears: a zero-init last layer would make step 0's gradient into
    the BEV exactly zero (the zero-grad trap this programme has paid for five times)."""

    def __init__(self, d_in: int, d_hidden: int = D_HIDDEN, n_steps: int = N_SLOTS):
        super().__init__()
        self.d_in, self.d_hidden, self.n_steps = int(d_in), int(d_hidden), int(n_steps)
        self.inp = nn.Linear(self.d_in, self.d_hidden)
        self.step = nn.Parameter(0.1 * torch.randn(self.n_steps, self.d_hidden))
        self.out = nn.Linear(self.d_hidden, N_OUT)

    def forward(self, feat: Tensor) -> Tensor:
        return self.out(F.relu(self.inp(feat.to(self.inp.weight.dtype)) + self.step[: feat.shape[2]]))


class Tap:
    """What the samplers append to. Not part of any state_dict. Capped, so a forward that never reaches `loss_term` cannot leak graphs unboundedly."""
    __slots__ = ("items", "cap")

    def __init__(self, cap: int = 512):
        self.items, self.cap = [], int(cap)

    def add(self, layer: int, sampled: Tensor, pos: Tensor) -> None:
        if len(self.items) >= self.cap:
            raise RuntimeError(f"[r10-wps] the sampler tap holds {self.cap} entries: forwards are reaching the samplers without `loss_term` taking them (a leak of autograd graphs)")
        self.items.append((int(layer), sampled, pos))

    def take(self) -> list:
        items, self.items = self.items, []
        return items


# ------------------------------------------------------------------------------------------------------------------------------ argv contract
def is_on(args) -> bool:
    return bool(getattr(args, DEST, False))


def config_from_args(args) -> R10WpsConfig:
    return R10WpsConfig(enabled=is_on(args), w=float(getattr(args, W_DEST, 0.0) or 0.0), seed=int(getattr(args, "seed", 0) or 0))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, action="store_true",
                   help="R10-WPS: waypoint scene supervision on the `bev_wp` samples (drivable / agent-occupied-at-its-own-time / distance-to-agent per waypoint of every candidate), "
                        "NAVSIM labels (--r10-wps-labels). Training-only; not called at inference. Needs --bev-coupling and --w-r10-wps > 0.")
    g.add_argument(W_FLAG, dest=W_DEST, type=float, default=0.0, help="R10-WPS loss weight; REQUIRED > 0 with --r10-wps. Default 0.0 = the zero-default invariant")
    g.add_argument(LABELS_FLAG, dest=LABELS_DEST, type=str, default=None, help="R10-WPS: the label store (`tanitad.r10_wps/1` zip built by scripts/build_r10_wps_labels.py) covering every train token")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None, help="R10-WPS: the label store's md5 (the launch binds the exact labels)")


def pin_args(args) -> None:
    """The lever's refusals, BOTH directions (the `tac_goal_tok_head` / `--w-tac-goal` default-0.0 class). OFF + no orphan: a no-op."""
    on, w = is_on(args), float(getattr(args, W_DEST, 0.0) or 0.0)
    labels, md5 = getattr(args, LABELS_DEST, None), getattr(args, MD5_DEST, None)
    if not on:
        if w != 0.0 or labels or md5:
            raise SystemExit(f"[r10-wps] {W_FLAG} {w:g} / {LABELS_FLAG} / {MD5_FLAG} without {FLAG}: they would reach nothing (a dead flag)")
        return
    bad = []
    if not w > 0.0:
        bad.append(f"{W_FLAG} is {w:g}: the heads would be built and never trained; name a positive weight in the argv")
    if not labels:
        bad.append(f"{LABELS_FLAG} is not set: no labels, nothing to train on")
    if not md5:
        bad.append(f"{MD5_FLAG} is not set: the launch must bind the exact label file")
    if not bool(getattr(args, "bev_coupling", False)):
        bad.append("--bev-coupling is not set: there is no `bev_wp` sampler, so there is no waypoint feature to supervise")
    if not getattr(args, "v2_cache", None):
        bad.append("--v2-cache is not set: the labels join on the run's clips")
    if bool(getattr(args, "r10_bev_sem", False)) or bool(getattr(args, "online_pdm_scorer", False)):
        bad.append("--r10-bev-sem / --online-pdm-scorer are on: the R10 levers are separate arms (the warm restart admits ONE head set)")
    from tanitad.train import map_only_ft as _mof
    if _mof.is_on(args):
        bad.append("a --r8-train-only-map / --r9-train-only freeze is declared: the NEW heads would stay at their random init")
    if bad:
        raise SystemExit(f"[r10-wps] {FLAG} refused:\n  - " + "\n  - ".join(bad))


# ------------------------------------------------------------------------------------------------------------------------------ build
def samplers(model) -> list:
    """[(decoder layer index, BEVWaypointSampler)] of the built model, in layer order."""
    dec = getattr(getattr(model, "core", None), "decoder", None)
    return [(i, ly.bev_wp) for i, ly in enumerate(getattr(dec, "layers", [])) if getattr(ly, "bev_wp", None) is not None]


def _heads(model):
    br = getattr(model, "_perception", None)
    return None if br is None else getattr(br, HEAD_ATTR, None)


def attach(model, args) -> R10WpsConfig:
    """Build the heads on `model._perception` and set the tap on every sampler iff `--r10-wps`. MUST run BEFORE `build_optimizer` and any resume. OFF: nothing is built, nothing is
    touched. The init draws run in a forked RNG with a dedicated seed, so no other parameter's draw moves."""
    cfg = config_from_args(args)
    if not cfg.enabled:
        return cfg
    br = getattr(model, "_perception", None)
    sm = samplers(model)
    if br is None or not sm:
        raise SystemExit("[r10-wps] the model has no `bev_wp` sampler (`--bev-coupling` builds one per decoder layer) or no perception branch: the heads have nothing to read")
    if getattr(br, HEAD_ATTR, None) is not None:
        raise SystemExit("[r10-wps] the waypoint scene heads are already attached")
    for i, s in sm:
        if int(s.cfg.n_points) != N_SLOTS:
            raise SystemExit(f"[r10-wps] layer {i}'s sampler has {s.cfg.n_points} waypoints, the model's horizons are {N_SLOTS}: the slot -> time map would be wrong")
    dev = next(br.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(cfg.seed) + SEED_OFFSET)
        heads = nn.ModuleList([WpsHead(int(s.cfg.d_model), cfg.d_hidden, N_SLOTS) for _, s in sm])
    setattr(br, HEAD_ATTR, heads.to(dev))
    setattr(model, WEIGHT_ATTR, float(cfg.w))
    model._r10_wps_cfg = cfg
    tap = Tap()
    setattr(model, TAP_ATTR, tap)
    for i, s in sm:
        s._wps_tap, s._wps_layer = tap, int(i)
    return cfg


def begin(model) -> None:
    """Clear the tap before a training forward (a no-op when OFF). Called by `compute_losses_v3` right before the model forward."""
    tap = getattr(model, TAP_ATTR, None)
    if tap is not None:
        tap.items = []


# ------------------------------------------------------------------------------------------------------------------------------ dataset side
class LabelSource:
    def __init__(self, store: L.WpsStore, sid2clip: dict):
        self.store, self.sid2clip = store, dict(sid2clip)
        self.k_max = int(store.k_max)

    def empty(self) -> dict:
        return {"r10_wps_drv": torch.zeros(L.FRAME.shape, dtype=torch.uint8), "r10_wps_boxes": torch.zeros(N_LAB, self.k_max, 5, dtype=torch.float32),
                "r10_wps_bvalid": torch.zeros(N_LAB, self.k_max, dtype=torch.bool), "r10_wps_label": torch.tensor(False)}


def item_fields(src: LabelSource, sid: int, raw_row: int) -> dict:
    """ALWAYS all four keys, for every window, labelled or not. A window with no record is an empty scene + label False: zero valid cells, counted -- never a drivable-everywhere map."""
    cid = src.sid2clip.get(int(sid))
    if cid is None or int(raw_row) != src.store.now_row or not src.store.has(cid):
        return src.empty()
    boxes = torch.zeros(N_LAB, src.k_max, 5, dtype=torch.float32)
    valid = torch.zeros(N_LAB, src.k_max, dtype=torch.bool)
    for s, k in enumerate(SLOT_FRAMES):
        b = torch.from_numpy(src.store.boxes(cid, k))
        boxes[s, : len(b)] = b
        valid[s, : len(b)] = True
    return {"r10_wps_drv": torch.from_numpy(src.store.drivable(cid)), "r10_wps_boxes": boxes, "r10_wps_bvalid": valid, "r10_wps_label": torch.tensor(True)}


def attach_dataset(ds, args, sid2clip: dict) -> dict:
    """Train-time wiring (`train()`, BEFORE the DataLoader). OFF: touches nothing. Loads the store (md5 bound), joins EVERY window at k = t + w - 1 + raw_offset, REFUSES a window not at the
    label's instant and a coverage below `MIN_COVERAGE`. Returns the census config.json stamps."""
    if not is_on(args):
        return {}
    store = L.WpsStore(args.r10_wps_labels, expect_md5=args.r10_wps_labels_md5)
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
        elif store.has(cid):
            hit += 1
    if bad_row:
        raise SystemExit(f"[r10-wps] {bad_row} of {n} windows are not at the label's instant (raw row {store.now_row}): the labels are the t0 frame of a NAVSIM token; "
                         f"run with --window-starts so every token-episode contributes exactly its t0 window")
    frac = hit / max(n, 1)
    if frac < MIN_COVERAGE:
        raise SystemExit(f"[r10-wps] the label store covers {hit} of {n} windows ({frac:.4f} < {MIN_COVERAGE}; {no_clip} windows have no clip in the manifest): the heads would "
                         f"train on a masked subset. Rebuild the labels for every train token")
    ds._r10_wps = src
    return {"path": store.path, "md5": store.md5, "n_windows": n, "n_labelled": hit, "frac": frac, "now_row": store.now_row, "k_max": store.k_max, "meta": {k: store.meta[k] for k in
            ("schema", "n_tokens", "n_boxes", "drv_cells", "d_clip_m", "ego_half_width_m", "label_horizon_s", "builder", "source") if k in store.meta}}


# ------------------------------------------------------------------------------------------------------------------------------ labels (torch)
def waypoint_labels(drv: Tensor, boxes: Tensor, bvalid: Tensor, pos: Tensor, d_clip: float = L.D_CLIP_M, half_w: float = L.EGO_HALF_WIDTH_M) -> dict:
    """The label definitions of `refcv10_wps_labels` at the sampled address. drv uint8 [B, 240, 128]; boxes [B, N_LAB, K, 5]; bvalid [B, N_LAB, K]; pos [B, N, S, 2] (t0 ego frame,
    x fwd, y left; only the first N_LAB slots are labelled). -> {"inside" [B,N,N_LAB] bool, "drivable" float, "distance" float (clipped), "occupied" float}. no_grad."""
    with torch.no_grad():
        p = pos[:, :, :N_LAB].float()
        nx, ny = L.FRAME.shape
        cell, yh, xf = float(L.FRAME.cell_m), float(L.FRAME.y_half_m), float(L.FRAME.x_fwd_m)
        x, y = p[..., 0], p[..., 1]
        inside = (x >= 0.0) & (x < xf) & (y >= -yh) & (y < yh)
        ix = torch.floor(x / cell).long().clamp(0, nx - 1)
        iy = torch.floor((y + yh) / cell).long().clamp(0, ny - 1)
        b = p.shape[0]
        flat = drv.reshape(b, -1).to(p.device)
        drivable = flat.gather(1, (ix * ny + iy).reshape(b, -1)).reshape(x.shape).float()
        bx = boxes.to(p.device).float()
        cx, cy, yaw, ln, wd = (bx[..., i].unsqueeze(1) for i in range(5))               # [B, 1, N_LAB, K]
        dx, dy = x.unsqueeze(-1) - cx, y.unsqueeze(-1) - cy                              # [B, N, N_LAB, K]
        c, s = torch.cos(yaw), torch.sin(yaw)
        u, v = c * dx + s * dy, -s * dx + c * dy
        d = torch.hypot((u.abs() - 0.5 * ln).clamp_min(0.0), (v.abs() - 0.5 * wd).clamp_min(0.0))
        d = torch.where(bvalid.to(p.device).unsqueeze(1), d, torch.full_like(d, float("inf")))
        dist = d.min(dim=-1).values.clamp(max=float(d_clip))
        return {"inside": inside, "drivable": drivable, "distance": dist, "occupied": (dist <= float(half_w)).float()}


def _auroc(score: Tensor, y: Tensor) -> float:
    y = y.bool()
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    rank = torch.argsort(torch.argsort(score)).float() + 1.0
    return float((rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def loss_term(model, out: dict, batch: dict, device, extra: dict):
    """The weighted term, or `None` (heads not built, or an EVAL forward: training-only). Called by `compute_losses_v3`; the heads are called HERE and nowhere else. Every missing input
    REFUSES (never skips): no tapped sample, no batch key, a label grid that is not the sampler's."""
    heads = _heads(model)
    if heads is None or not model.training:
        return None
    tap = getattr(model, TAP_ATTR, None)
    items = [] if tap is None else tap.take()
    if not items:
        raise SystemExit("[r10-wps] the heads are built but the training forward tapped no `bev_wp` sample: the sampler never ran (no BEV reached the decoder?) -- nothing to supervise")
    miss = [k for k in BATCH_KEYS if k not in batch]
    if miss:
        raise SystemExit(f"[r10-wps] the batch carries no {miss}: the heads are built but the dataset hook is not (attach_dataset / V3Dataset.__getitem__). Refuse: the term is neither "
                         f"skipped nor rebuilt on the step")
    drv, boxes, bvalid, lab = (batch[k].to(device) for k in BATCH_KEYS)
    if tuple(drv.shape[-2:]) != tuple(L.FRAME.shape) or tuple(boxes.shape[1:2]) != (N_LAB,):
        raise SystemExit(f"[r10-wps] labels {tuple(drv.shape)} / {tuple(boxes.shape)} are not the frame {L.FRAME.shape} x {N_LAB} slots the sampler reads")
    cfg = getattr(model, "_r10_wps_cfg", None) or R10WpsConfig()
    nL = len(heads)
    acc = [dict(drv=0.0, occ=0.0, dist=0.0, n=0.0, anchor=None) for _ in range(nL)]
    tele = None
    for li, sampled, pos in items:
        if li >= nL:
            raise SystemExit(f"[r10-wps] tapped layer {li} but only {nL} heads are built")
        if sampled.shape[0] != drv.shape[0] or tuple(pos.shape[:2]) != (sampled.shape[0], sampled.shape[2]) or pos.shape[2] != N_SLOTS:
            raise SystemExit(f"[r10-wps] tapped sample {tuple(sampled.shape)} / positions {tuple(pos.shape)} disagree with the batch {tuple(drv.shape)}")
        lb = waypoint_labels(drv, boxes, bvalid, pos.detach(), cfg.d_clip_m, cfg.ego_half_width_m)
        valid = lb["inside"] & lab.to(torch.bool).view(-1, 1, 1)
        logits = heads[li](sampled.permute(0, 2, 3, 1).float())[:, :, :N_LAB]                 # [B, N, N_LAB, 3]
        m = valid.float()
        bce = F.binary_cross_entropy_with_logits
        a = acc[li]
        a["drv"] = a["drv"] + (bce(logits[..., 0], lb["drivable"], reduction="none") * m).sum()
        a["occ"] = a["occ"] + (bce(logits[..., 1], lb["occupied"], reduction="none") * m).sum()
        a["dist"] = a["dist"] + ((torch.sigmoid(logits[..., 2]) - lb["distance"] / float(cfg.d_clip_m)).abs() * m).sum()
        a["n"] = a["n"] + float(m.sum())
        a["anchor"] = logits.sum() if a["anchor"] is None else a["anchor"] + logits.sum()
        if li == nL - 1:                                                                        # telemetry on the LAST layer's tapped samples (no_grad)
            with torch.no_grad():
                vs = valid.reshape(-1)
                t = tele or {"sd": [], "yd": [], "so": [], "yo": [], "inside": 0.0, "cells": 0.0}
                t["sd"].append(logits[..., 0].reshape(-1)[vs].detach()); t["yd"].append(lb["drivable"].reshape(-1)[vs])
                t["so"].append(logits[..., 1].reshape(-1)[vs].detach()); t["yo"].append(lb["occupied"].reshape(-1)[vs])
                t["inside"] += float((lb["inside"] & lab.to(torch.bool).view(-1, 1, 1)).float().sum()); t["cells"] += float(lab.to(torch.bool).float().sum() * pos.shape[1] * N_LAB)
                tele = t
    total, parts, n_valid = 0.0, dict(drv=0.0, occ=0.0, dist=0.0), 0.0
    for a in acc:
        if a["anchor"] is None:
            raise SystemExit("[r10-wps] a head received no tapped sample: the decoder layer's sampler did not fire (every layer's head must be reached)")
        n = a["n"]
        n_valid = max(n_valid, n)
        if n == 0.0:
            total = total + a["anchor"] * 0.0                                                   # exact zero, still attached: the backward is defined and the gradient is exactly zero
            continue
        l_d, l_o, l_x = a["drv"] / n, a["occ"] / n, a["dist"] / n
        total = total + (cfg.w_drv * l_d + cfg.w_occ * l_o + cfg.w_dist * l_x)
        for k, v in (("drv", l_d), ("occ", l_o), ("dist", l_x)):
            parts[k] = parts[k] + v.detach() / nL
    loss = total / nL
    extra["r10_wps"] = loss
    for k in ("drv", "occ", "dist"):
        extra["r10_wps_" + k] = parts[k]
    extra["r10_wps_n_windows"] = float(lab.shape[0])
    extra["r10_wps_n_labelled"] = float(int(lab.sum()))
    extra["r10_wps_n_wp"] = float(n_valid)
    if tele is not None:
        sd, yd, so, yo = (torch.cat(tele[k]) for k in ("sd", "yd", "so", "yo"))
        extra["r10_wps_n_drv_pos"] = float(yd.sum())
        extra["r10_wps_n_occ_pos"] = float(yo.sum())
        extra["r10_wps_drv_auroc"] = _auroc(sd, yd)
        extra["r10_wps_occ_auroc"] = _auroc(so, yo)
        extra["r10_wps_inside_frac"] = tele["inside"] / max(tele["cells"], 1.0)
    else:
        for k in ("n_drv_pos", "n_occ_pos"):
            extra["r10_wps_" + k] = 0.0
        extra["r10_wps_drv_auroc"] = extra["r10_wps_occ_auroc"] = 0.5
        extra["r10_wps_inside_frac"] = 0.0
    return float(getattr(model, WEIGHT_ATTR)) * loss


def stamp(model, args) -> dict | None:
    """config.json[r10_wps]: what the launch declares AND what was built (G-DVB compares). None when OFF (a default config is unchanged)."""
    heads = _heads(model)
    if heads is None:
        return None
    return {"schema": SCHEMA, "declared": dataclasses.asdict(config_from_args(args)), "built": True, "n_heads": len(heads), "n_params": int(sum(p.numel() for p in heads.parameters())),
            "layers": [i for i, _ in samplers(model)], "d_in": [h.d_in for h in heads], "d_hidden": int(heads[0].d_hidden), "key_prefix": KEY_PREFIX,
            "wp_times_s": list(WP_TIMES_S), "label_slots": list(LABEL_SLOTS), "slot_frames": list(SLOT_FRAMES), "frame": dataclasses.asdict(L.FRAME),
            "input": "the sampler's `sampled` [B, d_model, N, S] (value_proj of the pooled planner BEV at the candidate's own waypoints; NOT detached)",
            "loss": "per layer: BCE(drivable) + BCE(occupied) + L1(sigmoid(dist), min(d, d_clip)/d_clip), means over valid cells; mean over layers; no class weights",
            "training_only": "called by loss_term only; never by RefCV3Model.forward", "labels": getattr(args, LABELS_DEST, None), "labels_md5": getattr(args, MD5_DEST, None)}


# ------------------------------------------------------------------------------------------------------------------------------ G-DVB
def dvb_check(model, args) -> list:
    """`built` lever: declared <=> one head per sampler layer, each as wide as its sampler's `sampled`, 3 outputs, the tap set on every sampler."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, heads = is_on(args), _heads(model)
    out = []
    if declared != (heads is not None):
        out.append(Mismatch(DEST, declared, heads is not None, "model._perception." + HEAD_ATTR, "argv and the build disagree"))
    if heads is not None:
        sm = samplers(model)
        if len(heads) != len(sm):
            out.append(Mismatch(DEST, f"{len(sm)} heads (one per sampler)", len(heads), "model._perception." + HEAD_ATTR, "a decoder layer's sampler has no head"))
        for (i, s), h in zip(sm, heads):
            for what, want, got in (("sampled width", int(s.cfg.d_model), int(h.inp.in_features)), ("outputs", N_OUT, int(h.out.out_features)), ("slots", N_SLOTS, int(h.n_steps))):
                if want != got:
                    out.append(Mismatch(DEST, f"layer {i} {what} {want}", got, KEY_PREFIX + str(i), "the head is not the one the sampler's tensor needs"))
            if getattr(s, "_wps_tap", None) is None or getattr(s, "_wps_tap", None) is not getattr(model, TAP_ATTR, None):
                out.append(Mismatch(DEST, f"layer {i} tapped", "no tap", f"decoder.layers[{i}].bev_wp._wps_tap", "the head is built but its sampler does not feed it"))
    return out


def dvb_check_weight(model, args) -> list:
    """`loss` lever: the argv's weight equals the attribute the loss multiplies by, and a weight needs the heads."""
    from tanitad.train.declared_vs_built import Mismatch
    declared = float(getattr(args, W_DEST, 0.0) or 0.0)
    built = float(getattr(model, WEIGHT_ATTR, 0.0) or 0.0)
    out = []
    if abs(declared - built) > 1e-12:
        out.append(Mismatch(W_DEST, declared, built, "model." + WEIGHT_ATTR, "argv and the weight the LOSS multiplies by disagree"))
    if declared > 0.0 and _heads(model) is None:
        out.append(Mismatch(W_DEST, declared, "no heads", "model._perception." + HEAD_ATTR, "a weight with no heads multiplies nothing"))
    return out


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(W_DEST, "loss", dvb_check_weight)
    register(LABELS_DEST, "elsewhere", reason="the label store path: `pin_args` refuses it unset; `attach_dataset` loads it, joins EVERY window and refuses a gap; G-LIVE shows r10_wps_n_labelled == the batch on every row")
    register(MD5_DEST, "elsewhere", reason="the label store's md5, checked at load (`WpsStore`): a different file is a different experiment")
