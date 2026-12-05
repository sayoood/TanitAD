"""refcv9 F1 -- ``--r9-map-fpn`` / ``--r9-map-pv-aux`` / ``--w-map-pv-aux`` (``PREREG_F1_MAP_LEVER_2026-11-30.md``, arm F1N20 = M1N20 + these flags):
argv refusals, G-DVB, the stamp, the warm-start prefixes and the aux loss the trainer adds. The modules live in ``tanitad/models/map_fpn.py``; the branch
wiring is ``MapHiresBranch`` (``MapHiresConfig.fpn`` / ``pv_aux``), in the shape ``map_own_enc_lift64_flag.py`` set.

WHAT EACH FLAG BUILDS (OFF builds nothing and is bit-identical to the tip)
  ``--r9-map-fpn``       ``_map_hires.fpn``: layer2 + up(layer3) + up(layer4), each through a ZERO-initialised 1x1, added residually to ``fmap_s8``; the fused map is
                         what the 0.25 m lift AND the 0.1 m near lift sample. Step 0 == the tip's forward (identity test).
  ``--r9-map-pv-aux``    ``_map_hires.pv_aux``: a small image-plane class head on the fused map; its logits leave the branch on ``perception["map_pv_aux"]``.
  ``--w-map-pv-aux W``   the aux loss' weight. ⛔ DEFAULT 0.0 = the loss is NOT in the total, so an arm that declares ``--r9-map-pv-aux`` must NAME a weight > 0:
                         ``pin_args`` refuses the flag with W = 0 (a lever that is declared and does nothing) and W > 0 without the flag.

THE CAMERA MODEL: the aux target is the GT raster re-projected through the lift's OWN ground-plane ``grid`` / ``valid`` (the cylindrical rig camera of
``bev_lift.build_lift_geometry``); no pinhole is re-derived.
"""
from __future__ import annotations

FLAG_FPN, DEST_FPN = "--r9-map-fpn", "r9_map_fpn"
FLAG_PV, DEST_PV = "--r9-map-pv-aux", "r9_map_pv_aux"
FLAG_W, DEST_W = "--w-map-pv-aux", "w_map_pv_aux"
MODEL_ATTR_W = "_w_map_pv_aux"                  # the weight the LOSS reads (G-DVB checks it against argv)
NEW_PREFIXES = ("_map_hires.fpn.", "_map_hires.pv_aux.")
#: modules a declared freeze must TRAIN under the flags (else the new modules would stay at their init)
REQUIRED_TRAINABLE_FPN = ("_map_hires.fpn",)
REQUIRED_TRAINABLE_PV = ("_map_hires.pv_aux",)
LOSS_KEY, COUNT_KEY = "map_pv_aux", "n_map_pv_aux_px"


def fpn_on(args) -> bool:
    return bool(getattr(args, DEST_FPN, False))


def pv_on(args) -> bool:
    return bool(getattr(args, DEST_PV, False))


def weight(args) -> float:
    return float(getattr(args, DEST_W, 0.0) or 0.0)


def any_on(args) -> bool:
    return fpn_on(args) or pv_on(args) or weight(args) != 0.0


def pin_args(args) -> None:
    """The flags' refusals, at argv time. All OFF: nothing is checked."""
    if not any_on(args):
        return
    bad = []
    w = weight(args)
    if not w >= 0.0 or w != w:
        bad.append(f"{FLAG_W} {w!r} must be a finite number >= 0")
    if pv_on(args) and not fpn_on(args):
        bad.append(f"{FLAG_PV} without {FLAG_FPN}: the aux head reads the FPN-fused map")
    if pv_on(args) and not w > 0.0:
        bad.append(f"{FLAG_PV} with {FLAG_W} {w:g}: the weight defaults to 0, which keeps the loss OUT of the total -- the head would be built, stamped and "
                   f"trained on nothing. Name a weight > 0 in the arm's argv")
    if w > 0.0 and not pv_on(args):
        bad.append(f"{FLAG_W} {w:g} without {FLAG_PV}: no head is built to carry it")
    if (fpn_on(args) or pv_on(args)) and not bool(getattr(args, "r9_map_banded", False)):
        bad.append("--r9-map-banded is absent: F1 is the banded map head's lever (arm F1N20 = M1N20 + F1)")
    if (fpn_on(args) or pv_on(args)) and str(getattr(args, "map_hires", "off")) != "on":
        bad.append("--map-hires on is absent: the FPN feeds the 10 cm lift")
    from tanitad.train import map_only_ft as _mof
    if _mof.is_on(args):
        try:
            mods = _mof.trainable_modules(args)
        except SystemExit:
            mods = None                                        # a malformed --r9-train-only is refused by its own pin

        def covered(req):
            return any(req == m or req.startswith(str(m) + ".") for m in mods)
        if mods is not None:
            need = (REQUIRED_TRAINABLE_FPN if fpn_on(args) else ()) + (REQUIRED_TRAINABLE_PV if pv_on(args) else ())
            lacking = [r for r in need if not covered(r)]
            if lacking:
                bad.append(f"the declared freeze trains {list(mods)}, not {lacking}: the new F1 modules would stay at their init")
    if bad:
        raise SystemExit("[map-f1] F1 flags refused:\n  - " + "\n  - ".join(bad))


def attach(model, args) -> None:
    """Called by the trainer right after the branch is built: the weight the loss reads (0.0 when the flags are OFF; nothing else is set)."""
    if any_on(args):
        setattr(model, MODEL_ATTR_W, weight(args))


def warm_start_prefixes(model) -> tuple:
    """NEW key prefixes the refcv8 source cannot carry (``refcv9_perc_rig.f1_exemptions``): each NAMED by its module path, ``()`` unless built."""
    br = getattr(model, "_map_hires", None)
    if br is None:
        return ()
    out = []
    if getattr(br, "fpn", None) is not None:
        out.append(NEW_PREFIXES[0])
    if getattr(br, "pv_aux", None) is not None:
        out.append(NEW_PREFIXES[1])
    return tuple(out)


def stamp(branch) -> dict:
    """The ``config.json["map_hires"]["f1"]`` block (read OFF the built branch)."""
    pb = branch.param_breakdown()
    out = {"flags": [FLAG_FPN] + ([FLAG_PV] if branch.pv_aux is not None else []),
           "fpn": {"d8": int(branch.fpn.d8), "d16": int(branch.fpn.d16), "d32": int(branch.fpn.d32), "params": int(pb["fpn"]),
                   "init": "every projection weight AND bias zero: step 0 == fmap_s8 exactly",
                   "feeds": "the 0.25 m lift and the 0.1 m near lift (and, through the shared lift, the planner BEV at a non-zero projection)"},
           "branch_params": pb}
    if branch.pv_aux is not None:
        out["pv_aux"] = {"d_hid": int(branch.cfg.pv_aux_d_hid), "params": int(pb["pv_aux"]), "init": "last layer N(0, 0.01), zero bias; first layer torch default",
                         "target": "GT 10 cm raster re-projected through the lift's ground-plane grid / valid; pixel = majority code of the labelled cells landing on it",
                         "loss": "class-weighted CE over labelled pixels (model._map_hires_class_weight), x --w-map-pv-aux"}
    return out


def add_pv_aux(model, out: dict, batch: dict, device, extra: dict, term):
    """The trainer's seam: ``term`` (the banded map loss) + ``w * aux`` when ``--r9-map-pv-aux`` is built AND ``w > 0``; otherwise ``term`` ITSELF
    (OFF: nothing is read, logged or added -- bit-identical). Every input is REFUSED rather than skipped."""
    br = getattr(model, "_map_hires", None)
    if br is None or getattr(br, "pv_aux", None) is None:
        return term
    w = float(getattr(model, MODEL_ATTR_W, 0.0) or 0.0)
    pv = (out.get("perception") or {}).get("map_pv_aux")
    if pv is None:
        raise SystemExit("[v3] ⛔ --r9-map-pv-aux is built but the forward's perception output carries no `map_pv_aux`: the aux head did not run (or the BEV "
                         "hook did not pass it through). Refusing rather than training a head on nothing (the D-REFCV6-F3-WHITELIST class).")
    if w <= 0.0:                                        # a declared-and-built head with no live weight: the pin refuses it at argv; here it is simply not in the total
        return term
    if "map_fine" not in batch or "map_fine_label" not in batch:
        raise SystemExit("[v3] ⛔ --r9-map-pv-aux but the batch carries no `map_fine` (ds.enable_map_hires was never called).")
    from tanitad.models import map_fpn as _fpn
    lab = batch["map_fine_label"].to(device)
    sel = lab.nonzero(as_tuple=False).flatten()
    logits = pv["logits"]
    if not int(lab.sum()):
        aux = logits.sum() * 0.0                        # a COUNTED zero on the graph
        extra[LOSS_KEY], extra[COUNT_KEY] = aux, 0.0
        return term + w * aux
    tgt = _fpn.reproject_codes_to_pixels(batch["map_fine"].to(device).index_select(0, sel), pv["grid"].index_select(0, sel),
                                         pv["valid"].index_select(0, sel), tuple(logits.shape[-2:]), lift_cell_m=float(br.cfg.lift_cell_m))
    row = _fpn.pv_aux_loss(logits.index_select(0, sel), tgt, getattr(model, "_map_hires_class_weight", None))
    extra[LOSS_KEY], extra[COUNT_KEY] = row["loss"], float(row["n_px"])
    return term + w * row["loss"]                       # <- THE LINE THE MUTATION TEST DELETES


# --------------------------------------------------------------------------- #
# G-DVB                                                                       #
# --------------------------------------------------------------------------- #
def dvb_check_fpn(model, args) -> list:
    """``--r9-map-fpn``: declared <=> the BUILT branch holds the FPN (module AND config), with the widths the BUILT trunk reports."""
    from tanitad.train.declared_vs_built import Mismatch
    declared = fpn_on(args)
    br = getattr(model, "_map_hires", None)
    fpn = None if br is None else getattr(br, "fpn", None)
    cfg_on = bool(getattr(getattr(br, "cfg", None), "fpn", False)) if br is not None else False
    built = fpn is not None
    out = []
    if declared != built:
        out.append(Mismatch(DEST_FPN, declared, built, "model._map_hires.fpn", "argv and the build disagree"))
    if declared != cfg_on:
        out.append(Mismatch(DEST_FPN, declared, cfg_on, "model._map_hires.cfg.fpn", "argv and the declared branch config disagree"))
    if built:
        enc = model.core.encoder
        for what, want, got, where in (("fpn d8", int(enc.s8_dim), int(fpn.d8), "model._map_hires.fpn.d8"),
                                       ("fpn d16", int(enc.s16_dim), int(fpn.d16), "model._map_hires.fpn.d16"),
                                       ("fpn d32", int(enc.s32_dim), int(fpn.d32), "model._map_hires.fpn.d32")):
            if want != got:
                out.append(Mismatch(DEST_FPN, f"{what} {want} (the built trunk's)", got, where, "the FPN was built for another trunk"))
        if getattr(br, "banded", None) is None:
            out.append(Mismatch(DEST_FPN, "banded head", "absent", "model._map_hires.banded", "F1 is the banded head's lever"))
    return out


def dvb_check_pv(model, args) -> list:
    """``--r9-map-pv-aux``: declared <=> the BUILT branch holds the aux head (module AND config), reading the fused map's width."""
    from tanitad.train.declared_vs_built import Mismatch
    declared = pv_on(args)
    br = getattr(model, "_map_hires", None)
    pv = None if br is None else getattr(br, "pv_aux", None)
    cfg_on = bool(getattr(getattr(br, "cfg", None), "pv_aux", False)) if br is not None else False
    out = []
    if declared != (pv is not None):
        out.append(Mismatch(DEST_PV, declared, pv is not None, "model._map_hires.pv_aux", "argv and the build disagree"))
    if declared != cfg_on:
        out.append(Mismatch(DEST_PV, declared, cfg_on, "model._map_hires.cfg.pv_aux", "argv and the declared branch config disagree"))
    if pv is not None and int(pv.conv1.in_channels) != int(br.d_image):
        out.append(Mismatch(DEST_PV, f"aux input {int(br.d_image)}", int(pv.conv1.in_channels), "model._map_hires.pv_aux.conv1.in_channels",
                            "the aux head must read the fused map's width"))
    return out


def dvb_check_w(model, args) -> list:
    """``--w-map-pv-aux`` (a loss weight): the weight the LOSS reads, and the head built iff it is > 0."""
    from tanitad.train.declared_vs_built import Mismatch
    w = weight(args)
    br = getattr(model, "_map_hires", None)
    got = getattr(model, MODEL_ATTR_W, None)
    out = []
    if w > 0.0 or got is not None:
        try:
            ok = abs(float(got) - w) <= 1e-12
        except (TypeError, ValueError):
            ok = False
        if not ok:
            out.append(Mismatch(DEST_W, w, got, f"model.{MODEL_ATTR_W} (read by the loss)", "argv and the weight the loss reads disagree"))
    built = br is not None and getattr(br, "pv_aux", None) is not None
    if (w > 0.0) != built:
        out.append(Mismatch(DEST_W, w > 0.0, built, "model._map_hires.pv_aux is not None",
                            "a built aux head with no live weight gets NO gradient, and a live weight with no head supervises nothing"))
    return out


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST_FPN, "built", dvb_check_fpn)
    register(DEST_PV, "built", dvb_check_pv)
    register(DEST_W, "loss", dvb_check_w)
