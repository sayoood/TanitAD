"""refcv9 FAM-1 lateral levers FL1 and FL2 (``PREREG_FAM1_LATERAL_LEVER_2026-11-30.md``, register row ``H-R9-FAM1-LEVER-1``).

Both are TRAINING-TIME levers for a decayed branch from E3's checkpoint; OFF (the defaults) builds nothing, adds no op, no loss key and no
parameter, so the tip's graph, RNG draws, loss and every gradient are untouched bit for bit.

FL1  ``--r9-map-hires-detach-trunk`` (store_true)
     The banded map-hires head reads the trunk features DETACHED: the map loss trains the map head and gives the trunk EXACTLY zero gradient.
     It is the endpoint of the measured dose-response (share 0.10 -> 0.02 -> 0). IMPLEMENTATION: it is the ALREADY-BUILT, already-tested
     stop-gradient ``--map-hires-trunk-grad-scale 0.0`` (``map_trunk_gs.py``: forward identity, backward EXACT zeros, applied only where the trunk
     features enter the banded head), reached through its own flag. ``map_trunk_gs.scale_for`` returns 0.0 when this flag is on, so every consumer
     of the scale (the attach in train() and the two replays, its G-DVB entry, the gate's stop-gradient SHARE-ALARM row) sees one value. No new
     autograd op exists; the op is the one K2SG measured.
     REFUSED here: detach together with ``--map-hires-share-target`` (the share controller would read share 0 and drive ``--w-map-hires`` to its upper
     bound -- the FL1 argv carries a FIXED ``--w-map-hires`` instead), and detach together with a ``--map-hires-trunk-grad-scale`` other than 0.0 / 1.0.

FL2  ``--w-trunk-l2sp LAMBDA`` + ``--r9-trunk-l2sp-ref CKPT``
     A loss term ``LAMBDA * sum ||theta - theta_0||^2`` over the TRAINABLE ``core.encoder`` parameters, theta_0 a FROZEN copy of the same tensors read from
     ``CKPT`` (the refcv8 EMA-48,852 model-only file: ``{"model": state_dict}``). theta_0 lives in a plain Python object on the model
     (``model._trunk_l2sp_anchor``): it is NOT a Module, Parameter or buffer, so it is not in ``state_dict``, not in the optimiser and not saved as
     trainable. ``--w-trunk-l2sp`` defaults to 0.0 = the term is ABSENT (not computed, no loss key). A positive weight without a ref (or a ref without
     a weight) is refused. The term is logged as its own loss key ``trunk_l2sp`` (the unweighted squared distance) and ``trunk_l2sp_w`` (its weighted
     contribution). Only a TRAINING forward adds it (eval losses are unchanged).
     Every trainable ``core.encoder`` parameter must exist in the ref with the same shape: a missing or mis-shaped key REFUSES (an anchor that silently
     covers part of the trunk is a lever declared and half built).

THREE ATTACH HOPS (the K2DC replay lesson: G-DVB reads the built model, so a replay that lacks the hop refuses the argv)
  * ``attach_weight`` -- parameter-free, reads no file: sets ``model._w_trunk_l2sp`` / ``model._trunk_l2sp_ref_path``. Called by train(), the eval loader
    and the box-overfit replay, exactly where ``map_trunk_gs.attach`` is.
  * ``attach_anchor`` -- reads the ref checkpoint. train() ONLY (a loss needs it; eval and the replays never compute the term).
  * ``loss_term`` -- called from ``compute_losses_v3`` once, after every other term.

PLACEHOLDERS: a branch argv generated before E3 ends carries ``@@FILL:<name>@@`` tokens. ``pin_args`` refuses any path flag that still holds one; a numeric
flag holding one fails argparse's float parse and the launch gate's own number checks.
"""
from __future__ import annotations

import math
import os

FLAG_DETACH, DEST_DETACH = "--r9-map-hires-detach-trunk", "r9_map_hires_detach_trunk"
FLAG_L2SP, DEST_L2SP = "--w-trunk-l2sp", "w_trunk_l2sp"
FLAG_REF, DEST_REF = "--r9-trunk-l2sp-ref", "r9_trunk_l2sp_ref"
MODEL_ATTR_W = "_w_trunk_l2sp"                  # the weight the loss reads (G-DVB checks it against argv)
MODEL_ATTR_REF = "_trunk_l2sp_ref_path"         # the ref path attach_weight recorded (G-DVB checks it against argv)
MODEL_ATTR_ANCHOR = "_trunk_l2sp_anchor"        # the frozen theta_0 (train() only)
LOSS_KEY, LOSS_KEY_W = "trunk_l2sp", "trunk_l2sp_w"
ENCODER_PREFIX = "core.encoder."                # = grad_share.GROUP_PREFIXES["trunk"]
PLACEHOLDER = "@@FILL"                          # a generated argv's unfilled token: ``@@FILL:<name>@@``
#: path-valued flags (argparse dests) that must not still hold a placeholder when the trainer starts
PATH_DESTS_NO_PLACEHOLDER = ("wsd_branch_from", DEST_REF, "init_from")


# --------------------------------------------------------------------------------------------------------------------------------------- argv
def add_arguments(g) -> None:
    g.add_argument(FLAG_DETACH, action="store_true", dest=DEST_DETACH,
                   help="FAM-1 FL1: the banded map-hires head reads the trunk features DETACHED (the map loss gives the trunk EXACTLY zero gradient; the map "
                        "head keeps training). Implemented as --map-hires-trunk-grad-scale 0.0. Needs --r9-map-banded, --map-hires on, --w-map-hires > 0; "
                        "REFUSED with --map-hires-share-target (the controller would read share 0 and drive the weight to its bound: use a fixed --w-map-hires).")
    g.add_argument(FLAG_L2SP, type=float, default=0.0, dest=DEST_L2SP,
                   help="FAM-1 FL2: weight of the trunk L2-SP anchor, lambda * sum ||theta - theta_0||^2 over the trainable core.encoder parameters. 0.0 (the "
                        "default) = the term is absent. > 0 needs --r9-trunk-l2sp-ref. Fix lambda by r9_l2sp_calibrate.py (never from a FAM-1 number).")
    g.add_argument(FLAG_REF, type=str, default=None, dest=DEST_REF,
                   help="FAM-1 FL2: the checkpoint theta_0 is read from (a model-only file {'model': state_dict}, the refcv8 EMA-48,852 weights). Needs --w-trunk-l2sp > 0.")


def detach_on(args) -> bool:
    return bool(getattr(args, DEST_DETACH, False))


def l2sp_weight(args) -> float:
    v = getattr(args, DEST_L2SP, 0.0)
    return 0.0 if v is None else float(v)


def l2sp_ref(args):
    v = getattr(args, DEST_REF, None)
    return None if v in (None, "") else str(v)


def l2sp_on(args) -> bool:
    return l2sp_weight(args) > 0.0


#: the share-controller dests FL1 drops (the argv's --map-hires-share-target / -every / -group / --map-hires-w-bounds); pinned to launch_gate._FAM1_SHARE_FLAGS by the tests
SHARE_DESTS = ("map_hires_share_target", "map_hires_share_every", "map_hires_share_group", "map_hires_w_bounds")


def branch_exempt(args) -> frozenset:
    """The argparse dests a WSD branch may differ from its source in BECAUSE a FAM-1 lever is on -- computed from the PARSED args, so a lever that is OFF
    exempts nothing (``lr_schedule.branch_preflight(..., extra_exempt=)``). FL1 (detach on): the flag, ``w_map_hires`` (a fixed weight replaces the controller's) and the
    share-controller keys it drops. FL2 (weight > 0): the weight and the ref. Every other key must still equal the source's."""
    out = set()
    if detach_on(args):
        out |= {DEST_DETACH, "w_map_hires", *SHARE_DESTS}
    if l2sp_on(args):
        out |= {DEST_L2SP, DEST_REF}
    return frozenset(out)


def drop_dose_state(state: dict, args) -> bool:
    """Called on the loaded resume ``state`` just BEFORE ``map_dose_ctl.resume_guard``. FL1 DROPS the share controller on purpose (a fixed ``--w-map-hires``), but its branch source (E3's ``ckpt.pt``)
    was written by a controller-ON run and carries the controller's state, and ``resume_guard`` REFUSES "controller OFF + a checkpoint carrying it" -- so FL1 could not start. Only when the detach is
    on AND the argv has no controller is the key popped from the in-memory dict (nothing else reads it; every later checkpoint is written from the model, which has no controller). Every other
    launch leaves ``state`` as it is, so the guard's refusals are untouched. Returns whether the key was dropped."""
    if detach_on(args) and getattr(args, "map_hires_share_target", None) is None:
        from tanitad.train import map_dose_ctl as _mdc
        return state.pop(_mdc.STATE_KEY, None) is not None
    return False


def pin_args(args) -> None:
    """Argv refusals, each naming its flag. Every flag OFF: nothing is checked."""
    bad = []
    for d in PATH_DESTS_NO_PLACEHOLDER:                                   # an unfilled generated argv: refuse, whatever else is on
        v = getattr(args, d, None)
        if isinstance(v, str) and PLACEHOLDER in v:
            bad.append(f"--{d.replace('_', '-')} still holds the unfilled placeholder {v!r}: the MM fills it before launch")
    if detach_on(args):
        if getattr(args, "map_hires_share_target", None) is not None:
            bad.append(f"{FLAG_DETACH} together with --map-hires-share-target: with the trunk share held at exactly 0 the controller would read 0 and drive "
                       f"--w-map-hires to its upper bound; pass a FIXED --w-map-hires and drop the --map-hires-share-* flags")
        s = getattr(args, "map_hires_trunk_grad_scale", 1.0)
        s = 1.0 if s is None else float(s)
        if s not in (0.0, 1.0):
            bad.append(f"{FLAG_DETACH} together with --map-hires-trunk-grad-scale {s:g}: one stop-gradient, two values")
    w, ref = l2sp_weight(args), l2sp_ref(args)
    if not (w == w and 0.0 <= w < math.inf):
        bad.append(f"{FLAG_L2SP} {w!r} must be a finite number >= 0")
    elif w > 0.0 and ref is None:
        bad.append(f"{FLAG_L2SP} {w:g} without {FLAG_REF}: no theta_0 to anchor to")
    if ref is not None and not w > 0.0:
        bad.append(f"{FLAG_REF} without {FLAG_L2SP} > 0: a ref that nothing reads (declared and never built)")
    if l2sp_on(args) and bool(getattr(args, "r9_perc_rig", False)):
        bad.append(f"{FLAG_L2SP} with --r9-perc-rig: the rig's loss (compute_losses_perc_rig) has no L2-SP term, the weight would be declared and never read")
    if bad:
        raise SystemExit("[fam1] REFUSED:\n  - " + "\n  - ".join(bad))


# ---------------------------------------------------------------------------------------------------------------------------------- the anchor
class Anchor:
    """The frozen theta_0 of the trainable ``core.encoder`` parameters. A plain object: no Module, no Parameter, no buffer, so not in ``state_dict``."""

    def __init__(self, params: dict, refs: dict, path: str):
        self.params, self.refs, self.path = params, refs, path          # name -> live Parameter / frozen detached tensor (the param's device and dtype)
        self.n_tensors = len(params)
        self.n_elements = int(sum(int(p.numel()) for p in params.values()))

    def sq_dist(self):
        """sum over every anchored parameter of ||theta - theta_0||^2, in float32 (attached to the graph through the live parameters)."""
        import torch
        tot = None
        for n, p in self.params.items():
            d = p.float() - self.refs[n].float()
            s = (d * d).sum()
            tot = s if tot is None else tot + s
        return tot if tot is not None else torch.zeros(())


def trainable_encoder_params(model) -> dict:
    return {n: p for n, p in model.named_parameters() if n.startswith(ENCODER_PREFIX) and p.requires_grad}


def build_anchor(model, state_dict: dict, path: str = "<memory>") -> Anchor:
    """Freeze theta_0 for every trainable ``core.encoder`` parameter of ``model`` from ``state_dict``; REFUSES a missing key or a shape mismatch."""
    params = trainable_encoder_params(model)
    if not params:
        raise SystemExit(f"[fam1] {FLAG_L2SP}: the model has no trainable {ENCODER_PREFIX}* parameter to anchor (a frozen trunk): the lever would be declared and never built")
    missing = sorted(n for n in params if n not in state_dict)
    if missing:
        raise SystemExit(f"[fam1] {FLAG_REF} {path}: {len(missing)} trainable {ENCODER_PREFIX}* parameter(s) absent from the ref, e.g. {missing[:3]}: an anchor "
                         f"that covers part of the trunk is not the lever the pre-registration names")
    refs = {}
    for n, p in params.items():
        r = state_dict[n]
        if tuple(r.shape) != tuple(p.shape):
            raise SystemExit(f"[fam1] {FLAG_REF} {path}: {n} has shape {tuple(r.shape)} in the ref and {tuple(p.shape)} in the model")
        refs[n] = r.detach().to(device=p.device, dtype=p.dtype, copy=True)
        refs[n].requires_grad_(False)
    return Anchor(params, refs, path)


def attach_weight(model, args) -> None:
    """Parameter-free, reads no file. OFF: nothing is set (no attribute). Called by train(), the eval loader and the box-overfit replay."""
    if not l2sp_on(args) and l2sp_ref(args) is None:
        return
    setattr(model, MODEL_ATTR_W, l2sp_weight(args))
    setattr(model, MODEL_ATTR_REF, l2sp_ref(args))


def attach_anchor(model, args) -> None:
    """train() ONLY: read the ref and freeze theta_0. OFF: nothing."""
    if not l2sp_on(args):
        return
    import torch
    path = l2sp_ref(args)
    if not os.path.isfile(path):
        raise SystemExit(f"[fam1] {FLAG_REF} {path}: no such file")
    state = torch.load(path, map_location="cpu", weights_only=False)
    sd = state.get("model", state) if isinstance(state, dict) else None
    if not isinstance(sd, dict) or not sd:
        raise SystemExit(f"[fam1] {FLAG_REF} {path}: no model state_dict in the file")
    anchor = build_anchor(model, sd, path)
    setattr(model, MODEL_ATTR_ANCHOR, anchor)
    print(f"[fam1] FL2 trunk L2-SP: lambda {l2sp_weight(args):.6g} over {anchor.n_tensors} trainable {ENCODER_PREFIX}* tensors "
          f"({anchor.n_elements} elements), theta_0 from {path}", flush=True)


def loss_term(model, extra: dict):
    """The weighted L2-SP term for ``compute_losses_v3`` (None = absent: weight 0 / attribute unset / an eval forward). Writes its two log keys into ``extra``."""
    w = getattr(model, MODEL_ATTR_W, None)
    if not w or not model.training:
        return None
    anchor = getattr(model, MODEL_ATTR_ANCHOR, None)
    if anchor is None:
        raise SystemExit(f"[fam1] {FLAG_L2SP} {w:g} is declared but no anchor was built (attach_anchor never ran): the term would be declared and never computed")
    sq = anchor.sq_dist()
    extra[LOSS_KEY] = sq.detach()
    extra[LOSS_KEY_W] = (float(w) * sq).detach()
    return float(w) * sq


# ------------------------------------------------------------------------------------------------------------------------------------ G-DVB
def dvb_check_detach(model, args) -> list:
    """``--r9-map-hires-detach-trunk``: declared => the branch the forward reads AND the model attribute hold the scale 0.0 (the stop-gradient)."""
    from tanitad.train import map_trunk_gs as _gs
    from tanitad.train.declared_vs_built import Mismatch
    if not detach_on(args):
        return []
    br = getattr(model, "_map_hires", None)
    got_br = None if br is None else float(getattr(br, "trunk_grad_scale", 1.0))
    got_m = float(getattr(model, _gs.MODEL_ATTR, 1.0))
    out = []
    if got_br != 0.0:
        out.append(Mismatch(DEST_DETACH, True, got_br, "model._map_hires.trunk_grad_scale", "the detach was declared but the banded head's forward does not read scale 0.0"))
    if got_m != 0.0:
        out.append(Mismatch(DEST_DETACH, True, got_m, f"model.{_gs.MODEL_ATTR}", "the detach was declared but the model attribute is not 0.0"))
    return out


def dvb_check_w(model, args) -> list:
    """``--w-trunk-l2sp`` (a loss weight): the weight the loss reads equals argv; no attribute at all at the default 0."""
    from tanitad.train.declared_vs_built import Mismatch
    w = l2sp_weight(args)
    got = getattr(model, MODEL_ATTR_W, None)
    if w > 0.0:
        try:
            ok = abs(float(got) - w) <= 1e-12
        except (TypeError, ValueError):
            ok = False
        return [] if ok else [Mismatch(DEST_L2SP, w, got, f"model.{MODEL_ATTR_W} (read by the loss)", "argv and the weight the loss reads disagree")]
    return [] if got is None else [Mismatch(DEST_L2SP, w, got, f"model.{MODEL_ATTR_W}", "a weight is built but argv declares none")]


def dvb_check_ref(model, args) -> list:
    """``--r9-trunk-l2sp-ref``: the ref path the build recorded equals argv's; unset in argv => no attribute."""
    from tanitad.train.declared_vs_built import Mismatch
    want = l2sp_ref(args)
    got = getattr(model, MODEL_ATTR_REF, None)
    if want is None:
        return [] if got is None else [Mismatch(DEST_REF, None, got, f"model.{MODEL_ATTR_REF}", "a ref is built but argv declares none")]
    return [] if got == want else [Mismatch(DEST_REF, want, got, f"model.{MODEL_ATTR_REF}", "argv and the ref the build recorded disagree")]


def anchor_check(model, args) -> None:
    """train() ONLY, after ``attach_anchor``: the frozen theta_0 covers EXACTLY the trainable ``core.encoder`` parameters, is detached and is not in the state dict.
    SystemExit on any disagreement; OFF: nothing."""
    if not l2sp_on(args):
        return
    a = getattr(model, MODEL_ATTR_ANCHOR, None)
    if a is None:
        raise SystemExit(f"[fam1] {FLAG_L2SP} {l2sp_weight(args):g} declared but model.{MODEL_ATTR_ANCHOR} is None: the anchor was never built")
    want = set(trainable_encoder_params(model))
    if set(a.params) != want or set(a.refs) != want:
        raise SystemExit(f"[fam1] the anchor covers {len(a.params)} tensors, the model has {len(want)} trainable {ENCODER_PREFIX}* tensors")
    if any(r.requires_grad for r in a.refs.values()):
        raise SystemExit("[fam1] a theta_0 tensor requires grad: the anchor must be frozen")
    if any(k.startswith("_trunk_l2sp") for k in model.state_dict()):
        raise SystemExit("[fam1] the anchor leaked into the state_dict: it must not be saved as a trainable")


def register_dvb_levers(register) -> None:
    register(DEST_DETACH, "built", dvb_check_detach)
    register(DEST_L2SP, "loss", dvb_check_w)
    register(DEST_REF, "built", dvb_check_ref)
