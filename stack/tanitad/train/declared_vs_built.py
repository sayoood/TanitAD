"""G-DVB — every argv lever equals the BUILT model's value, or the run refuses (SPEC_REFCV7 §2).

⛔⛔ WHY A THIRD GUARD. The trainer already had two, and both passed on refcv6-r101-s0:

* the ARGV guards in ``_pin_trainer_cfg`` read argv — they cannot see a value lost AFTER them;
* ``assert_seams_are_built`` compares the seam STAMP with the model — but the stamp is built
  from the CONFIG, so a lever lost between argv and the config is lost from the stamp too, and
  the two agree about the wrong value. A check that shares the defect it checks for is green
  forever.

MEASURED on refcv6-r101-s0, three levers were declared and not built: ``--equalize-bottom-rows 43``
(the trunk built 0: D-REFCV6-EQUALIZE-DROPPED), F3's per-stage outputs (never passed through:
D-REFCV6-F3-WHITELIST), and three of the refcv6 selection mechanisms its ``config.json`` declared
(D-REFCV6-CONFIG-BUILD). Each was found by hand, weeks late. This module compares ARGV with the
BUILT MODULES directly, skipping the config in between.

THE API (stable — the launch gate imports it)::

    from tanitad.train import declared_vs_built as dvb
    mismatches = dvb.check(model, args, parser=None)   # -> list[dvb.Mismatch]; [] == clean
    dvb.refuse_on_mismatch(model, args, parser=None, where="train",
                           forbid_kinds=())   # SystemExit on any; a refcv7 launch
                                              # passes forbid_kinds=("drivort",)
    dvb.coverage(parser)      # -> dests of `parser` that have NO registry entry
    dvb.register(dest, kind, check=None, reason="")   # a NEW lever's entry (see below)

* ``model`` — the BUILT ``RefCV3Model`` (perception branch attached, withheld bank applied), i.e.
  the object the first step will run. ``args`` — the parsed Namespace AFTER the trainer's pins.
* ``parser`` — the trainer's ``build_parser()``. When given, every ``dest`` must have an entry:
  ⭐ **a trainer flag without a G-DVB entry is refused** (SPEC_REFCV7 §2), so a new lever cannot
  land without saying how its built counterpart is read.

Each entry has a ``kind``:

* ``built``  — a reader on the built modules and a LITERAL expectation from argv;
* ``loss``   — a loss weight: the head it supervises must be built iff the weight is > 0, and
  the model must carry the weight the loss actually reads;
* ``elsewhere`` — verified on a built object by a NAMED existing guard (the reason names it);
* ``data`` / ``runtime`` / ``record`` — not a model lever (paths, schedules, logging, stamps).
* ``drivort`` — a DrivoR-T flag (SPEC_REFCV7 §6.1: NOT refcv7, pending a rename): no internals
  are read; ``forbid_kinds=("drivort",)`` refuses any set away from its literal default.

⛔ EXPECTATIONS ARE LITERALS. Every expected value is written here from ``args`` by a rule stated
in this file — never by calling ``_pin_trainer_cfg``, ``refcv6_flags_from_args`` or any other
function under test, and never by reading the config object that built the model. A cross-check
derived from the code it checks measures determinism, not correctness.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any, Callable

from tanitad.train.config_hygiene import undeclared_attributes

__all__ = ["Mismatch", "Lever", "REGISTRY", "check", "refuse_on_mismatch", "coverage",
           "register", "KINDS", "DRIVORT_DEFAULTS", "drivort_levers_set",
           "REFCV7_REQUIRED_ON", "REFCV7_RESIDUAL_PRIOR", "check_refcv7_required",
           "check_logged_rows", "GRAD_UNREACHABLE_RULES", "expected_grad_unreachable",
           "declared_grad_unreachable", "check_grad_unreachable", "probe_grad_unreachable",
           "GRAD_UNREACHABLE_BYPASS_RULES", "expected_bypass_unreachable"]

KINDS = ("built", "loss", "elsewhere", "data", "runtime", "record", "drivort")


@dataclass(frozen=True)
class Mismatch:
    """One declared-vs-built disagreement. ``declared`` is what argv says, ``built`` what the
    model holds, ``read_from`` the attribute path the built value was read from."""
    lever: str
    declared: Any
    built: Any
    read_from: str
    why: str = ""

    def __str__(self) -> str:
        return (f"{self.lever}: declared {self.declared!r} but BUILT {self.built!r} "
                f"(read from {self.read_from})" + (f" -- {self.why}" if self.why else ""))


@dataclass(frozen=True)
class Lever:
    dest: str
    kind: str
    check: Callable[[Any, Any], list] | None = None
    reason: str = ""
    #: ``drivort`` entries only: the argparse default, written as a LITERAL -- the value the
    #: flag must hold on a refcv7 launch (SPEC_REFCV7 §6.1).
    default: Any = None


REGISTRY: dict[str, Lever] = {}


def register(dest: str, kind: str, check: Callable | None = None, reason: str = "") -> None:
    """Add (or replace) the entry for one argparse ``dest``.

    ⛔ ``built`` / ``loss`` entries need a ``check(model, args) -> list[Mismatch]``; the other
    kinds need a ``reason`` a reader can verify. A future arm (e.g. refcv7's residual prior)
    registers its levers here, in its own module, before the trainer calls :func:`check`.
    """
    if kind not in KINDS:
        raise ValueError(f"G-DVB kind {kind!r} not in {KINDS}")
    if kind == "drivort":
        raise ValueError("`drivort` entries are fixed by DRIVORT_DEFAULTS, not registered")
    if kind in ("built", "loss") and check is None:
        raise ValueError(f"G-DVB `{dest}` is a {kind} lever and has no check")
    if kind not in ("built", "loss") and not reason:
        raise ValueError(f"G-DVB `{dest}` ({kind}) needs a reason a reader can verify")
    REGISTRY[dest] = Lever(dest, kind, check, reason)


# ============================================================================
# readers — the BUILT side. Each reads a module attribute, never a config input.
# ============================================================================

def _core(m):
    return getattr(m, "core", m)


def _dec(m):
    return _core(m).decoder


def _enc(m):
    return _core(m).encoder


def _is_timm(m) -> bool:
    return type(_enc(m)).__name__ == "TimmResNetTrunk"


def _a(args, name, default=None):
    return getattr(args, name, default)


def _flag(o) -> str:
    return "--" + o.replace("_", "-")


def _eq(dest, declared, built, where, why="") -> list:
    return [] if declared == built else [Mismatch(_flag(dest), declared, built, where, why)]


def _near(dest, declared, built, where, why="", tol=1e-9) -> list:
    try:
        ok = abs(float(declared) - float(built)) <= tol
    except (TypeError, ValueError):
        ok = False
    return [] if ok else [Mismatch(_flag(dest), declared, built, where, why)]


# ============================================================================
# the TRUNK (FIX-3 lives here)
# ============================================================================

_TRUNK_CLASS = {"timm": "TimmResNetTrunk", "refc": "ResNetEncoder"}


def _c_trunk(m, a):
    want = _TRUNK_CLASS[str(_a(a, "trunk", "refc"))]
    return _eq("trunk", want, type(_enc(m)).__name__, "core.encoder (class)",
               "the record would claim a trunk the weights do not have")


def _timm_cfg(dest, attr, want_fn, why=""):
    def chk(m, a):
        if not _is_timm(m):
            return []
        return _eq(dest, want_fn(a), getattr(_enc(m).cfg, attr, "<absent>"),
                   f"core.encoder.cfg.{attr}", why)
    return chk


def _c_equalize(m, a):
    """FIX-3 (D-REFCV6-EQUALIZE-DROPPED): the rows the TRUNK zeroes and the rows the LIFT marks
    unobserved are BOTH the argv value — the lever is one decision with two consumers."""
    n = int(_a(a, "equalize_bottom_rows", 0) or 0)
    out = []
    if _is_timm(m):
        out += _eq("equalize_bottom_rows", n,
                   int(getattr(_enc(m).cfg, "equalize_bottom_rows", -1)),
                   "core.encoder.cfg.equalize_bottom_rows",
                   "the trunk does not zero the rows argv names (D-REFCV6-EQUALIZE-DROPPED)")
    elif n > 0:
        out.append(Mismatch("--equalize-bottom-rows", n, 0, f"core.encoder ({type(_enc(m)).__name__})",
                            "the in-repo `refc` trunk implements no equalisation"))
    bank = getattr(m, "_lift_bank", None)
    if bank is not None:
        out += _eq("equalize_bottom_rows", n, int(getattr(bank, "equalize_bottom_rows", -1)),
                   "model._lift_bank.equalize_bottom_rows", "the BEV lift mask disagrees")
    return out


def _c_image_hw(m, a):
    hw = _a(a, "image_hw")
    if not hw:
        return []
    want = (int(hw[0]), int(hw[1]))
    if _is_timm(m):
        return _eq("image_hw", want, tuple(int(v) for v in _enc(m).cfg.image_hw),
                   "core.encoder.cfg.image_hw")
    got = tuple(int(v) for v in _core(m).cfg.encoder.image_hw())
    return _eq("image_hw", want, got, "core.cfg.encoder.image_hw() (the model-held config)")


def _c_trunk_in_channels(m, a):
    n = int(_a(a, "trunk_in_channels", 0) or 0)
    if n <= 0:
        return []
    if _is_timm(m):
        return _eq("trunk_in_channels", n, int(_enc(m).cfg.in_channels),
                   "core.encoder.cfg.in_channels")
    import torch.nn as nn
    stem = next((x for x in _enc(m).modules() if isinstance(x, nn.Conv2d)), None)
    return _eq("trunk_in_channels", n, None if stem is None else int(stem.in_channels),
               "core.encoder first Conv2d .in_channels")


def _levers(m) -> dict:
    return dict(getattr(_enc(m), "memory_levers", {}) or {})


def _c_trunk_lever(dest, key, want_fn, is_count=False):
    def chk(m, a):
        want = want_fn(a)
        if not _is_timm(m):
            return ([] if not want else
                    [Mismatch(_flag(dest), want, None, "core.encoder.memory_levers",
                              "the in-repo `refc` trunk has no such lever")])
        got = _levers(m).get(key, 0 if is_count else False)
        if is_count:                                  # a COUNT > 0 is the fact that it happened
            got = bool(int(got or 0) > 0)
        return _eq(dest, want, got, f"core.encoder.memory_levers[{key!r}]")
    return chk


def _c_trunk_compile(m, a):
    want = bool(_a(a, "trunk_compile", False))
    if not _is_timm(m):
        return [] if not want else [Mismatch("--trunk-compile", True, None, "core.encoder",
                                             "the in-repo `refc` trunk cannot be compiled")]
    return _eq("trunk_compile", want, getattr(_enc(m), "_net_fn", None) is not None,
               "core.encoder._net_fn is not None")


def _c_trunk_bn_recalib(m, a):
    # recalibration itself runs after config.json (`_bn_recalib_start`); what must be BUILT is
    # its precondition -- the BN frozen, or the recalibrated statistics are overwritten.
    if int(_a(a, "trunk_bn_recalib", 0) or 0) <= 0:
        return []
    return _eq("trunk_bn_recalib", True, bool(_levers(m).get("frozen_bn", False)),
               "core.encoder.memory_levers['frozen_bn']",
               "recalibration without frozen BN is overwritten by BN momentum")


# ============================================================================
# the DECODER — sampler, refcv6 F1..F9, anchors, selection
# ============================================================================

def _c_sampler(m, a):
    d = _dec(m)
    want = str(_a(a, "sampler", "none"))
    built = {k: getattr(d, k, None) is not None for k in ("control_head", "time_mlp", "sched")}
    out = _eq("sampler", want, str(getattr(d.cfg, "sampler", "none")), "core.decoder.cfg.sampler")
    live = want != "none"
    for k, on in built.items():
        if on != live:
            out.append(Mismatch("--sampler", want, f"decoder.{k} {'BUILT' if on else 'None'}",
                                f"core.decoder.{k}", "a denoiser the record does not describe"))
    return out


def _dec_cfg(dest, attr, want_fn):
    def chk(m, a):
        return _eq(dest, want_fn(a), getattr(_dec(m).cfg, attr, "<absent>"),
                   f"core.decoder.cfg.{attr}")
    return chk


#: argparse dest -> DiffusionFlags field. ⛔ Written out, NOT read from
#: `refcv6_flags_from_args`: that function is the thing under test.
_RV6_FIELD = {
    "f1_random_t": "f1_random_t", "f1_t_max": "f1_t_max", "f2_dd_step": "f2_dd_step",
    "f3_per_layer": "f3_per_layer", "f4_adaln": "f4_adaln", "f4_zero_init": "f4_zero_init",
    "f5_emitting_conf": "f5_emitting_conf", "f5_refuse_blind_rank": "f5_refuse_blind_rank",
    "f5_focal": "f5_focal", "f6_w_u0_zero": "f6_w_u0_zero",
    "f7_samples_per_anchor": "f7_samples_per_anchor", "f7_ack_eval_join": "f7_ack_eval_join",
    "f8_flat_noise": "f8_flat_waypoint_noise", "f9_assert_vocab": "f9_assert_vocab",
}
#: the argv DEFAULT of each F-dest (argparse's), literal
_RV6_DEFAULT = {"f1_t_max": 50, "f7_samples_per_anchor": 1}


def _c_rv6(dest):
    field = _RV6_FIELD[dest]

    def chk(m, a):
        want = _a(a, dest, _RV6_DEFAULT.get(dest, False))
        want = type(_RV6_DEFAULT.get(dest, False))(want)
        rv6 = getattr(_dec(m), "rv6", None)
        return _eq(dest, want, getattr(rv6, field, "<no rv6>"), f"core.decoder.rv6.{field}")
    return chk


def _c_f3_structure(m, a):
    """F3's per-stage outputs PRESENT: the cascade built with one head per layer, AND the model's
    forward passes `layer_u0_hat` / `layer_logits` through (D-REFCV6-F3-WHITELIST)."""
    if not bool(_a(a, "f3_per_layer", False)):
        return _eq("f3_per_layer", False, getattr(_dec(m), "cascade", None) is not None,
                   "core.decoder.cascade is not None")
    d = _dec(m)
    out = []
    casc = getattr(d, "cascade", None)
    if casc is None:
        return [Mismatch("--f3-per-layer", True, None, "core.decoder.cascade",
                         "the per-layer heads were never built")]
    n_layers = len(getattr(d, "layers", []))
    heads = getattr(casc, "control_heads", None)
    if heads is not None:
        out += _eq("f3_per_layer", n_layers, len(heads),
                   "len(core.decoder.cascade.control_heads) vs len(core.decoder.layers)",
                   "one cascade stage per decoder layer")
    passthrough = tuple(getattr(type(_core(m)), "DECODER_PASSTHROUGH", ()))
    for key in ("layer_u0_hat", "layer_logits"):          # literal: the loss reads these two
        if key not in passthrough:
            out.append(Mismatch("--f3-per-layer", f"{key} in the forward output", "absent",
                                f"{type(_core(m)).__name__}.DECODER_PASSTHROUGH",
                                "the per-stage loss would be skipped (D-REFCV6-F3-WHITELIST)"))
    return out


def _c_f4_structure(m, a):
    want = bool(_a(a, "f4_adaln", False))
    d = _dec(m)
    ad = getattr(d, "adaln", None)
    out = _eq("f4_adaln", want, ad is not None, "core.decoder.adaln is not None")
    if want and ad is not None:
        out += _eq("f4_adaln", len(getattr(d, "layers", [])), len(ad),
                   "len(core.decoder.adaln) vs len(core.decoder.layers)")
    return out


def _c_n_anchors(m, a):
    n = _a(a, "n_anchors")
    if not n:
        return []
    return _eq("n_anchors", int(n), int(_dec(m).anchors.shape[0]), "core.decoder.anchors.shape[0]")


def _c_anchor_v0(m, a):
    d = _dec(m)
    want = bool(_a(a, "anchor_v0_conditioned", False))
    out = _eq("anchor_v0_conditioned", want, bool(getattr(d, "anchor_v0_cond", False)),
              "core.decoder.anchor_v0_cond")
    if want:
        out += _near("anchor_ref_speed", float(_a(a, "anchor_ref_speed", 10.0)),
                     getattr(d, "anchor_ref_speed", None), "core.decoder.anchor_ref_speed")
        units = _a(a, "anchor_control_units") or "kappa"
        out += _eq("anchor_control_units", str(units), getattr(d, "anchor_control_units", None),
                   "core.decoder.anchor_control_units")
    return out


def _c_sel(dest, attr, want_fn):
    def chk(m, a):
        want = want_fn(a)
        if want is None:
            return []
        got = getattr(getattr(_dec(m), "sel", None), attr, "<absent>")
        if isinstance(want, float):
            return _near(dest, want, got, f"core.decoder.sel.{attr}")
        return _eq(dest, want, got, f"core.decoder.sel.{attr}")
    return chk


def _c_sel_emitted_t(m, a):
    if not bool(_a(a, "sel_score_emitted", False)):
        return []
    return _eq("sel_score_emitted_t", int(_a(a, "sel_score_emitted_t", -1)),
               getattr(getattr(_dec(m), "sel", None), "score_emitted_t", "<absent>"),
               "core.decoder.sel.score_emitted_t")


# ---- FIX-4: the refcv6 SELECTION mechanisms ------------------------------------------------ #
#: the keys `RefCV3Model.provenance_roles()["selection_mechanisms_built"]` must carry, and the
#: argv flag that asks for each (literal). `None` = no flag: present whenever v6 is on.
SELECTION_KEYS = {"tac8_prior": "graft_tac8_prior", "behaviour_set": "graft_behaviour_sel",
                  "nav_compliance": "graft_nav_compliance", "speed_ceiling": "speed_ceiling_filter"}


def _sel_built(m) -> dict:
    """G-DVB's OWN reading of the decoder — independent of `refc_v3.refcv6_selection_built`."""
    d = _dec(m)
    return {
        "tac8_prior": getattr(d, "tac8_lat_to_anchor", None) is not None,
        "behaviour_set": (bool(getattr(d, "graft_behaviour_sel", False))
                          and getattr(m, "tac_behaviour_gate_v6", None) is not None),
        "nav_compliance": getattr(d, "navc_gate", None) is not None,
        "speed_ceiling": (bool(getattr(d, "speed_ceiling_filter", False))
                          and getattr(m, "max_speed_1h_v6", None) is not None),
    }


def _c_selection(dest):
    key = {v: k for k, v in SELECTION_KEYS.items()}[dest]

    def chk(m, a):
        want = bool(_a(a, dest, False))
        out = _eq(dest, want, _sel_built(m)[key], f"selection mechanism `{key}` (built)",
                  "a selection mechanism the ranked score does not have (D-REFCV6-CONFIG-BUILD)"
                  if want else "a live selection mechanism no flag asked for")
        if dest == "speed_ceiling_filter":
            # PI 2026-09-26 A2: INFERENCE-ONLY. The class switch that restores the pre-ruling
            # in-training mask exists for the regression test alone; a built decoder carrying it
            # is refused.
            out += _eq(dest, False, bool(getattr(_dec(m), "speed_ceiling_in_training", False)),
                       "core.decoder.speed_ceiling_in_training",
                       "the ceiling would mask the TRAINING selection (the LAW input)")
        return out
    return chk


def _c_navc_tau_file(m, a):
    """SPEC_REFCV7 §7: the BUILT tolerance against the BANKED file's τ -- a literal read from the
    file, never from the argv float the file exists to verify."""
    p = _a(a, "nav_compliance_tau_file", None)
    if not p:
        return []
    import json as _json
    try:
        with open(p, encoding="utf-8") as fh:
            want = float(_json.load(fh)["tau"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [Mismatch(_flag("nav_compliance_tau_file"), p, None, "the banked tau file",
                         f"unreadable ({type(exc).__name__})")]
    return _near("nav_compliance_tau_file", want, getattr(_dec(m), "navc_tau_rad", None),
                 "core.decoder.navc_tau_rad", "the BUILT tolerance must be the banked one",
                 tol=1e-12)


def _c_navc_tau(m, a):
    if not bool(_a(a, "graft_nav_compliance", False)):
        return []
    return _near("nav_compliance_tau_rad", float(_a(a, "nav_compliance_tau_rad", 0.0) or 0.0),
                 getattr(_dec(m), "navc_tau_rad", None), "core.decoder.navc_tau_rad")


def _c_selection_declaration(m, a) -> list:
    """The DECLARATION (`provenance_roles`, written to config.json) must name exactly the
    mechanisms that are built — the static-list defect (D-REFCV6-CONFIG-BUILD)."""
    if getattr(m, "tac_decoder_v6", None) is None or not hasattr(m, "provenance_roles"):
        return []
    roles = m.provenance_roles()
    declared = roles.get("selection_mechanisms_built")
    if not isinstance(declared, dict):
        return [Mismatch("provenance_roles", "selection_mechanisms_built {key: bool}",
                         type(declared).__name__, "model.provenance_roles()",
                         "config.json cannot say which selection mechanisms were built")]
    out = []
    for key, built in _sel_built(m).items():
        if bool(declared.get(key, not built)) != built:
            out.append(Mismatch(f"provenance_roles[{key}]", declared.get(key), built,
                                "model.provenance_roles()['selection_mechanisms_built']",
                                "config.json would declare a selection mechanism the decoder "
                                "does not have (or hide one it has)"))
    return out


# ============================================================================
# the hierarchy / v3 model levers
# ============================================================================

def _c_arm(m, a):
    return _eq("arm", str(_a(a, "arm")) == "hier", bool(getattr(m.cfg, "hier", None)),
               "model.cfg.hier")


def _c_mod(dest, attr, want_fn, owner=lambda m: m, where=None):
    """``want_fn(args)`` -> is the module ``owner(model).attr`` expected to be BUILT?"""
    def chk(m, a):
        want = bool(want_fn(a))
        return _eq(dest, want, getattr(owner(m), attr, None) is not None,
                   where or f"model.{attr} is not None")
    return chk


def _c_attr(dest, attr, want_fn, owner=lambda m: m, where=None, tol=None):
    def chk(m, a):
        want = want_fn(a)
        if want is None:
            return []
        got = getattr(owner(m), attr, "<absent>")
        if tol is not None:
            return _near(dest, want, got, where or f"model.{attr}", tol=tol)
        return _eq(dest, want, got, where or f"model.{attr}")
    return chk


def _c_ego_history(m, a):
    want = bool(_a(a, "ego_history", False))
    eh = getattr(_core(m), "ego_hist", None)
    out = _eq("ego_history", want, eh is not None, "core.ego_hist is not None")
    if want and eh is not None:
        c = getattr(eh, "cfg", None)
        out += _eq("ego_history_kind", str(_a(a, "ego_history_kind", "gru")),
                   getattr(c, "kind", None), "core.ego_hist.cfg.kind")
        out += _eq("ego_history_hidden", int(_a(a, "ego_history_hidden", 64)),
                   getattr(c, "hidden", None), "core.ego_hist.cfg.hidden")
        out += _eq("ego_history_out", int(_a(a, "ego_history_out", 32)),
                   getattr(c, "out_dim", None), "core.ego_hist.cfg.out_dim")
    return out


def _c_ego_valid_channel(m, a):
    want = bool(_a(a, "ego_valid_channel", False) or _a(a, "ego_state_inject", False))
    if not want:
        return []                           # a size config may carry it on by itself
    return _eq("ego_valid_channel", True, bool(getattr(_core(m).cfg, "ego_valid_channel", False)),
               "core.cfg.ego_valid_channel")


def _c_tac_v6(m, a):
    want = bool(_a(a, "tac_decoder_v6", False))
    td = getattr(m, "tac_decoder_v6", None)
    out = _eq("tac_decoder_v6", want, td is not None, "model.tac_decoder_v6 is not None")
    if want and td is not None:
        out += _eq("tac_decoder_d_bev", int(_a(a, "tac_decoder_d_bev", 0) or 0),
                   int(getattr(td.cfg, "d_bev", -1)), "model.tac_decoder_v6.cfg.d_bev")
        out += _eq("tac_decoder_bev_detach", bool(_a(a, "tac_decoder_bev_detach", False)),
                   bool(getattr(m.cfg, "tac_decoder_bev_detach", None)),
                   "model.cfg.tac_decoder_bev_detach (read by the forward)")
        out += _near("tac_decoder_valid_threshold",
                     float(_a(a, "tac_decoder_valid_threshold", 0.5)),
                     getattr(m.cfg, "tac_decoder_valid_threshold", None),
                     "model.cfg.tac_decoder_valid_threshold (read by the forward)")
    return out


def _c_goal_point(m, a):
    inj = bool(_a(a, "goal_point_inject", False))
    out = _eq("goal_point_inject", inj, getattr(m, "gp_head", None) is not None,
              "model.gp_head is not None")
    geo = inj and bool(_a(a, "goal_point_geo_prior", False))
    out += _eq("goal_point_geo_prior", geo, getattr(_dec(m), "gp_point_gate", None) is not None,
               "core.decoder.gp_point_gate is not None")
    if inj:
        out += _near("goal_point_t", float(_a(a, "goal_point_t", 4.0)),
                     getattr(getattr(m.cfg, "goal_point_cfg", None), "t_goal_s", None),
                     "model.cfg.goal_point_cfg.t_goal_s")
    return out


def _c_perception(m, a):
    w_map = float(_a(a, "w_map", 0.0) or 0.0)
    w_b3d = float(_a(a, "w_box3d", 0.0) or 0.0)
    br = getattr(m, "_perception", None)
    # refcv7 A6 (SPEC_REFCV7 §11.1): under `--bev-source map_hires_pool` the branch is
    # the BEV consumers' side (the planner pool + tokens) and is built for them even at
    # w_box3d 0; the trainer's pin guarantees a consumer exists. Its own lever is
    # `bev_source` (map_head_hires.dvb_check_bev_source).
    pool = str(_a(a, "bev_source", "s16_lift") or "s16_lift") == "map_hires_pool"
    out = _eq("w_map", (w_map > 0.0 or w_b3d > 0.0 or pool), br is not None,
              "model._perception is not None", "a perception head with no live weight, or a "
              "live weight with no head")
    out += _near("w_map", w_map, getattr(m, "_w_map", None), "model._w_map (read by the loss)")
    out += _near("w_box3d", w_b3d, getattr(m, "_w_box3d", None),
                 "model._w_box3d (read by the loss)")
    out += _eq("w_map", w_map > 0.0, getattr(m, "_lift_bank", None) is not None,
               "model._lift_bank is not None", "the BEV map is lifted only behind a live map weight")
    return out


def _c_agents(m, a):
    mode = str(_a(a, "agents", "off"))
    core = _core(m)
    out = []
    for attr in ("agent_head", "agent_embed"):
        out += _eq("agents", mode != "off", getattr(core, attr, None) is not None,
                   f"core.{attr} is not None")
    lay = [getattr(ly, "cross_agent", None) is not None for ly in getattr(_dec(m), "layers", [])]
    if lay:
        out += _eq("agents", mode != "off", all(lay),
                   "every core.decoder.layers[i].cross_agent is not None",
                   "agent tokens reach no decoder layer" if mode != "off" else
                   "agent cross-attention no flag asked for")
    return out


def _c_loss_weight(dest, model_attr, head_fn=None, head_where=""):
    """heads <-> loss weights: the weight the LOSS reads, and the head it supervises."""
    def chk(m, a):
        w = float(_a(a, dest, 0.0) or 0.0)
        out = _near(dest, w, getattr(m, model_attr, None), f"model.{model_attr} (read by the loss)")
        if head_fn is not None:
            out += _eq(dest, w > 0.0, bool(head_fn(m)), head_where,
                       "a built head with no live weight gets NO gradient (the tac_goal_tok_head "
                       "defect), and a live weight with no head supervises nothing")
        return out
    return chk


def _c_w_u0(m, a):
    w = float(_a(a, "w_u0", 0.0) or 0.0)
    if w <= 0.0:
        return []
    return _eq("w_u0", True, getattr(_dec(m), "control_head", None) is not None,
               "core.decoder.control_head is not None",
               "an x0 loss with no control head to supervise")


def _c_withheld(m, a):
    d = _dec(m)
    # ⚠️ Before step 1 the bank is FIXED whenever a warm-up is set: `_apply_withheld_bank`
    # writes "fixed" and the loop switches the mode on at the warm-up step.
    mode = str(_a(a, "withheld_bank", "fixed"))
    want = "fixed" if int(_a(a, "withheld_bank_warmup", 0) or 0) > 0 else mode
    out = _eq("withheld_bank", want,
              str(getattr(d, "anchor_withheld_bank", None)), "core.decoder.anchor_withheld_bank")
    out += _near("withheld_speed_max", float(_a(a, "withheld_speed_max", 35.0)),
                 getattr(d, "anchor_withheld_speed_max", None),
                 "core.decoder.anchor_withheld_speed_max")
    return out


def _c_wp_index(m, a):
    on = str(_a(a, "wp_index", "off")) != "off"
    mods = [getattr(ly, "wp_index", None) for ly in getattr(_dec(m), "layers", [])]
    built = [x is not None for x in mods]
    out = _eq("wp_index", on, bool(built) and all(built), "core.decoder.layers[i].wp_index")
    if on and all(built) and mods:
        c = getattr(mods[0], "cfg", None)
        out += _eq("wp_index_mode", str(_a(a, "wp_index_mode", "geom")), getattr(c, "mode", None),
                   "core.decoder.layers[0].wp_index.cfg.mode")
        out += _eq("wp_index_detach", bool(_a(a, "wp_index_detach", False)),
                   getattr(c, "detach", None), "core.decoder.layers[0].wp_index.cfg.detach")
        out += _near("wp_index_radius_m", float(_a(a, "wp_index_radius_m", 0.0)),
                     getattr(c, "radius_m", None), "core.decoder.layers[0].wp_index.cfg.radius_m")
        out += _eq("wp_index_hidden", int(_a(a, "wp_index_hidden", 32)),
                   getattr(c, "hidden", None), "core.decoder.layers[0].wp_index.cfg.hidden")
        out += _near("wp_index_scale_m", float(_a(a, "wp_index_scale_m", 10.0)),
                     getattr(c, "scale_m", None), "core.decoder.layers[0].wp_index.cfg.scale_m")
    return out


def _c_bev_coupling(m, a):
    on = bool(_a(a, "bev_coupling", False))
    fn = getattr(_dec(m), "bev_coupling_provenance", None)
    prov = fn() if callable(fn) else {"enabled": False}
    out = _eq("bev_coupling", on, bool(prov.get("enabled", False)),
              "core.decoder.bev_coupling_provenance()['enabled']")
    if on and prov.get("enabled"):
        out += _eq("bev_coupling_learned_offsets", bool(_a(a, "bev_coupling_learned_offsets", False)),
                   prov.get("learned_offsets"), "bev_coupling_provenance()['learned_offsets']")
        out += _near("bev_coupling_offset_max_m", float(_a(a, "bev_coupling_offset_max_m", 2.0)),
                     prov.get("offset_max_m"), "bev_coupling_provenance()['offset_max_m']")
    return out


def _c_bev_aux(m, a):
    on = str(_a(a, "bev_aux", "off")) != "off"
    return _eq("bev_aux", on, getattr(_core(m), "bev_aux_head", None) is not None,
               "core.bev_aux_head is not None")


def _c_graft_lan(m, a):
    on = bool(_a(a, "graft_lan", False))
    return _eq("graft_lan", on, getattr(_dec(m), "lan_gate", None) is not None,
               "core.decoder.lan_gate is not None")


def _c_residual_prior(m, a):
    """refcv7 NEW-1 (SPEC_REFCV7 section 1). The mode is read from the BUILT decoder
    (``AnchoredDiffusionDecoder.residual_prior``, set at construction and the attribute every
    forward branches on) AND from its config; a residual build must also carry the three
    mechanisms the prior composes with. Expectation: the LITERAL argv value."""
    want = str(_a(a, "residual_prior", "off"))
    d = _dec(m)
    out = _eq("residual_prior", want, str(getattr(d, "residual_prior", "<absent>")),
              "core.decoder.residual_prior")
    out += _eq("residual_prior", want, str(getattr(d.cfg, "residual_prior", "<absent>")),
               "core.decoder.cfg.residual_prior")
    if want != "off":
        for ok, where, why in (
                (bool(getattr(d, "anchor_v0_cond", False)), "core.decoder.anchor_v0_cond",
                 "the residual vocabulary is rolled per window from v0"),
                (getattr(d, "time_mlp", None) is not None, "core.decoder.time_mlp",
                 "the residual IS the DDIM sampler's state"),
                (getattr(_core(m), "ego_hist", None) is not None, "core.ego_hist",
                 "the prior reads the observed pose window")):
            if not ok:
                out.append(Mismatch("--residual-prior", want, f"{where} missing", where, why))
        passthrough = tuple(getattr(type(_core(m)), "DECODER_PASSTHROUGH", ()))
        # literal: the cascade re-roll reads the first two, G-LIVE the third
        for key in ("residual_prior_ctrl", "residual_prior_v", "residual_prior_path"):
            if key not in passthrough:
                out.append(Mismatch("--residual-prior", f"{key} in the forward output",
                                    "absent", f"{type(_core(m)).__name__}.DECODER_PASSTHROUGH",
                                    "the F3 re-roll could not compose on P (the A16 class)"))
    return out


def _c_p10_prior(m, a):
    """v8F alpha-1: the frozen P10, DECLARED (``--p10-prior`` + ``--p10-prior-sha256``) against BUILT
    (``core.decoder.p10``). Every clause reads a different fact, so a defect in one cannot hide behind another:

    * the mode and the module agree (``p10`` / ``p10_pose`` mode <-> a ``FrozenP10`` is attached; any other mode <->
      none) AND the module's VARIANT is the one the mode reads (``p10_pose`` <-> ``pose``, ``p10`` <-> ``steer``), both
      on the built module and on the artifact's own declared feature unit (an independent load);
    * the config carries the argv's path and sha256 (``_pin_trainer_cfg`` pinned them);
    * the FILE named by argv hashes to the argv's sha256 NOW (a file swapped after launch is a different P10);
    * the BUILT module loaded exactly those bytes (``file_sha``) and its live buffers still carry what the file
      holds, re-derived by an INDEPENDENT second load of the file (``content_sha256``) -- zeroed or perturbed weights
      after the load cannot pass;
    * FROZEN: the module has no Parameter, every P10 tensor is a buffer with ``requires_grad`` False, and none is in
      ``state_dict`` (the warm start and the strict load stay as they were).
    """
    d = _dec(m)
    mode = str(_a(a, "residual_prior", "off"))
    want_path = _a(a, "p10_prior", None)
    want_sha = _a(a, "p10_prior_sha256", None)
    p10 = getattr(d, "p10", None)
    from tanitad.models import kinematic_prior as _kp
    is_p10 = mode in _kp.P10_MODES
    out = _eq("p10_prior", is_p10, p10 is not None, "core.decoder.p10 is not None (mode <-> module)")
    if not is_p10:
        for dest, v in (("p10_prior", want_path), ("p10_prior_sha256", want_sha)):
            if v:
                out.append(Mismatch(_flag(dest), "absent (the mode reads no P10)", str(v)[:60], "argv",
                                    "a P10 the build does not read is false provenance"))
        return out
    if p10 is None:
        return out
    cfg = getattr(d, "cfg", None)
    out += _eq("p10_prior", str(want_path or ""), str(getattr(cfg, "p10_prior_path", "<absent>")),
               "core.decoder.cfg.p10_prior_path")
    out += _eq("p10_prior_sha256", str(want_sha or "").lower(), str(getattr(cfg, "p10_prior_sha256", "<absent>")),
               "core.decoder.cfg.p10_prior_sha256")
    from tanitad.models import p10_prior as _P
    want_variant = "pose" if mode == _kp.P10_POSE_MODE else "steer"
    out += _eq("p10_prior", want_variant, str(getattr(p10, "variant", "<absent>")),
               "core.decoder.p10.variant (the mode <-> the input channel the P10 was fit on)")
    out += _eq("p10_prior_sha256", str(want_sha or "").lower(), str(p10.file_sha), "core.decoder.p10.file_sha "
               "(the bytes the build loaded)")
    try:
        now = _P.file_sha256(want_path)
    except OSError as e:
        out.append(Mismatch("--p10-prior", "a readable file", repr(e)[:80], "argv", "the named P10 file"))
        return out
    out += _eq("p10_prior_sha256", str(want_sha or "").lower(), now, "sha256 of the file --p10-prior names, NOW")
    try:
        import torch as _t
        _o = _t.load(want_path, map_location="cpu", weights_only=True)
        st = _o["state"]
        fresh = _P.content_sha256({k: st[k] for k in _P.P10_STATE_KEYS})
        out += _eq("p10_prior", want_variant,
                   str(_P.P10_UNITS_TO_VARIANT.get((_o.get("meta") or {}).get("units"), "<undeclared>")),
                   "the artifact file's own declared feature unit (meta['units']) -> variant, an independent load")
    except Exception as e:                                                  # noqa: BLE001 -- recorded, judged
        out.append(Mismatch("--p10-prior", "a loadable P10 artifact", repr(e)[:80], "argv", "an independent load"))
        return out
    out += _eq("p10_prior", fresh, p10.content_sha(), "core.decoder.p10 live buffers (content) vs an independent "
               "load of the file")
    params = list(p10.parameters())
    out += _eq("p10_prior", 0, len(params), "core.decoder.p10 Parameter count (FROZEN: buffers only)")
    out += _eq("p10_prior", 0, sum(1 for t in p10.buffers() if t.requires_grad), "P10 tensors with requires_grad")
    in_sd = [k for k in m.state_dict() if ".p10." in k or k.startswith("p10.")]
    out += _eq("p10_prior", 0, len(in_sd), "P10 keys in state_dict (non-persistent: the warm start is untouched)")
    return out


# ============================================================================
# THE REGISTRY — every trainer dest, one entry each (coverage is tested)
# ============================================================================

def _b(dest, fn):
    register(dest, "built", fn)


def _c_r10_rl_split(m, a):
    """R10-RL WP-A1: ``--r10-rl-split`` equals what the decoder BUILT -- the config field, the `rl_rank` module and its stamp."""
    d = _dec(m)
    want = bool(_a(a, "r10_rl_split", False))
    out = _eq("r10_rl_split", want, bool(getattr(d.cfg, "r10_rl_split", False)), "core.decoder.cfg.r10_rl_split")
    out += _eq("r10_rl_split", want, getattr(d, "rl_rank", None) is not None, "core.decoder.rl_rank is not None (the rank copy was built)")
    return out


register("r10_rl_split", "built", _c_r10_rl_split)


# -- R10-RL WP-B2 part 1: the trainer-mode flags (WPB_TRAINER_PLAN sec. 3 row F / sec. 4). Built side = `model._r10rl_cfg` (the frozen RlTrainConfig `refcv10_rl_train.attach` builds
# from the argv and the micro-step / loss read), the LEGAL stamp, and the requires_grad set. `model._r10rl_eval_build` (the eval loader builds the split model only) skips them. --
def _rl_eval(m) -> bool:
    return bool(getattr(m, "_r10rl_eval_build", False))


def _c_r10_rl(m, a):
    """``--r10-rl`` equals what was built: a config iff on; on: LEGAL row stamped, the trainable set == the literal gen list, the rank copy built, seed / batch carried."""
    if _rl_eval(m):
        return []
    want = bool(_a(a, "r10_rl", False))
    cfg = getattr(m, "_r10rl_cfg", None)
    out = _eq("r10_rl", want, cfg is not None, "model._r10rl_cfg is not None")
    if want and cfg is not None:
        from tanitad.refs import refcv10_rl as RL
        out += _eq("r10_rl", True, getattr(m, "_r8_legal_row", False) is True, "model._r8_legal_row is True (the deployed nav arguments, not the known v9 ones)")
        out += _eq("r10_rl", True, RL.is_split(m), "core.decoder.rl_rank is not None")
        try:
            bad = RL.check_trainable(RL.trainable_names(m), m)
        except Exception as e:                                              # noqa: BLE001 -- recorded, judged
            bad = [repr(e)[:80]]
        out += _eq("r10_rl", [], bad[:3], "requires_grad names vs the literal gen list (refcv10_rl.check_trainable)")
        out += _eq("r10_rl", int(_a(a, "seed", 0)), int(cfg.seed), "model._r10rl_cfg.seed")
        out += _eq("r10_rl", int(_a(a, "batch", 0)), int(cfg.batch), "model._r10rl_cfg.batch")
    return out


def _c_w_r10_rl(m, a):
    if _rl_eval(m):
        return []
    cfg = getattr(m, "_r10rl_cfg", None)
    w = float(_a(a, "w_r10_rl", 0.0) or 0.0)
    if not bool(_a(a, "r10_rl", False)):
        return _eq("w_r10_rl", 0.0, w, "the weight is 0.0 without --r10-rl")
    return _near("w_r10_rl", w, float("nan") if cfg is None else cfg.w_rl, "model._r10rl_cfg.w_rl (the weight the micro-step multiplies)")


def _rl_lit(dest, field, kind):
    def chk(m, a):
        if _rl_eval(m):
            return []
        cfg = getattr(m, "_r10rl_cfg", None)
        v = _a(a, dest, None)
        if not bool(_a(a, "r10_rl", False)):
            return _eq(dest, None, v, "named without --r10-rl (a lever of a mode that is off)")
        b = None if cfg is None else getattr(cfg, field)
        if v is None or b is None:
            return _eq(dest, v, b, "model._r10rl_cfg." + field)
        return _eq(dest, kind(v), kind(b), "model._r10rl_cfg." + field)
    return chk


for _d, _f, _k in (("r10_rl_kl_beta", "kl_beta", float), ("r10_rl_gamma", "gamma", float), ("r10_rl_dose", "dose", str), ("r10_rl_groups", "groups", int),
                   ("r10_rl_k_top", "k_top", int), ("r10_rl_k_rand", "k_rand", int), ("r10_rl_accum", "accum", int), ("r10_rl_grad_clip", "grad_clip", float),
                   ("halt_k1", "halt_k1", float), ("halt_k2", "halt_k2", float)):
    register(_d, "built", _rl_lit(_d, _f, _k))
def _c_r10_rl_veto_only(m, a):
    """``--r10-rl-veto-only``: the built config carries it (the loss reads it from there); without --r10-rl it must be off."""
    if _rl_eval(m):
        return []
    v = bool(_a(a, "r10_rl_veto_only", False))
    if not bool(_a(a, "r10_rl", False)):
        return _eq("r10_rl_veto_only", False, v, "named without --r10-rl (a lever of a mode that is off)")
    cfg = getattr(m, "_r10rl_cfg", None)
    return _eq("r10_rl_veto_only", v, None if cfg is None else cfg.veto_only, "model._r10rl_cfg.veto_only")


register("r10_rl_veto_only", "built", _c_r10_rl_veto_only)
register("r10_rl", "built", _c_r10_rl)
register("w_r10_rl", "loss", _c_w_r10_rl)
for _d, _why in (("r10_rl_init", "the init checkpoint path; `refcv10_rl_train.check_flags` refuses it without --r10-rl-init-md5 (the md5 is checked against the file by the B3 init branch, WP-B2 part 2)"),
                 ("r10_rl_init_md5", "md5 of the init checkpoint; pair-checked by `refcv10_rl_train.check_flags`, compared with the file by the B3 init branch (WP-B2 part 2)"),
                 ("r10_rl_pool", "the pool token file; read by `refcv10_rl_train.read_pool`, which refuses a sha256 / count / sorted-token-sha256 that differs"),
                 ("r10_rl_pool_sha256", "sha256 of the pool file, compared by `refcv10_rl_train.read_pool` (`_check_file_sha`)"),
                 ("r10_rl_hold", "the RL-HOLD log list; read by `refcv10_rl_train.read_hold`, which refuses a sha256 / count that differs"),
                 ("r10_rl_hold_sha256", "sha256 of the hold file, compared by `refcv10_rl_train.read_hold`"),
                 ("r10_rl_human", "the pool human-plan file; read by `refcv10_rl_train.read_human`, which refuses a sha256 that differs or a token outside the pool"),
                 ("r10_rl_human_sha256", "sha256 of the human file, compared by `refcv10_rl_train.read_human`"),
                 ("r10_rl_row9", "the row-9 clip list; read by `refcv10_rl_train.read_row9`, which refuses the pinned list sha256 (ROW9_LIST_SHA256) / count that differs"),
                 ("r10_rl_row9_sha256", "sha256 of the row-9 list, compared by `refcv10_rl_train.read_row9`"),
                 ("r10_rl_row9_knots", "A1X-C's pick knots on the row-9 clips; read by `refcv10_rl_train.read_row9`, which refuses a sha256 that differs"),
                 ("r10_rl_row9_knots_sha256", "sha256 of the row-9 knots file, compared by `refcv10_rl_train.read_row9`"),
                 ("r10_rl_probe_tokens", "the in-run probe token list; read by the in-run probe (WP-B3), pair-checked here by `refcv10_rl_train.check_flags`"),
                 ("r10_rl_probe_tokens_sha256", "sha256 of the probe token list; pair-checked by `check_flags`, compared by the in-run probe (WP-B3)"),
                 ("r10_rl_probe_base", "the A1X-C base dump of the in-run probe; read by the in-run probe (WP-B3), pair-checked by `check_flags`"),
                 ("r10_rl_probe_base_sha256", "sha256 of the base dump; pair-checked by `check_flags`, compared by the in-run probe (WP-B3)"),
                 ("r10_rl_probe_code", "the probe code directory; imported by the in-run subprocess (WP-B3), which fails loudly on a missing module")):
    register(_d, "elsewhere", reason=_why)


# -- trunk --
_b("trunk", _c_trunk)
_b("trunk_name", _timm_cfg("trunk_name", "model_name", lambda a: str(_a(a, "trunk_name"))))
_b("trunk_mode", _timm_cfg("trunk_mode", "mode", lambda a: str(_a(a, "trunk_mode", "shared"))))
_b("trunk_fuse", _timm_cfg("trunk_fuse", "fuse", lambda a: str(_a(a, "trunk_fuse", "concat1x1"))))
_b("trunk_fuse_plain_init", _timm_cfg("trunk_fuse_plain_init", "fuse_identity_init",
                                      lambda a: not bool(_a(a, "trunk_fuse_plain_init", False)),
                                      "the fusion init is the CONTROL arm's lever"))
_b("trunk_pretrained", _timm_cfg("trunk_pretrained", "pretrained",
                                 lambda a: True if _a(a, "trunk_pretrained") is None
                                 else bool(_a(a, "trunk_pretrained")),
                                 "ImageNet vs random init is the knockout arm"))
_b("trunk_in_channels", _c_trunk_in_channels)
_b("equalize_bottom_rows", _c_equalize)
_b("image_hw", _c_image_hw)
_b("trunk_chunk_ckpt", lambda m, a: (
    [] if not _is_timm(m) and not int(_a(a, "trunk_chunk_ckpt", 0) or 0) else
    _eq("trunk_chunk_ckpt", int(_a(a, "trunk_chunk_ckpt", 0) or 0),
        int(_levers(m).get("chunk_ckpt", 0) or 0), "core.encoder.memory_levers['chunk_ckpt']")))
_b("trunk_frozen_bn", _c_trunk_lever("trunk_frozen_bn", "frozen_bn",
                                     lambda a: bool(_a(a, "trunk_frozen_bn", False))))
_b("trunk_bf16", _c_trunk_lever("trunk_bf16", "bf16", lambda a: bool(_a(a, "trunk_bf16", False))))
_b("trunk_channels_last", _c_trunk_lever("trunk_channels_last", "channels_last",
                                         lambda a: bool(_a(a, "trunk_channels_last", False))))
_b("trunk_fold_bn", _c_trunk_lever("trunk_fold_bn", "bn_folded",
                                   lambda a: bool(_a(a, "trunk_fold_bn", False)), is_count=True))
_b("trunk_dedup_frames", _c_trunk_lever("trunk_dedup_frames", "dedup_frames",
                                        lambda a: bool(_a(a, "trunk_dedup_frames", False))))
_b("trunk_compile", _c_trunk_compile)
_b("trunk_bn_recalib", _c_trunk_bn_recalib)

# -- decoder / sampler / refcv6 F-flags --
_b("sampler", _c_sampler)
_b("sampler_space", _dec_cfg("sampler_space", "sampler_space",
                             lambda a: str(_a(a, "sampler_space", "control"))))
_b("sampler_train_t_max", _dec_cfg("sampler_train_t_max", "sampler_train_t_max",
                                   lambda a: int(_a(a, "sampler_train_t_max", 50))))
_b("sampler_infer_t", _dec_cfg("sampler_infer_t", "sampler_infer_t",
                               lambda a: int(_a(a, "sampler_infer_t", 8))))
_b("sampler_steps", _dec_cfg("sampler_steps", "sampler_steps",
                             lambda a: int(_a(a, "sampler_steps", 2))))
_b("sampler_groups", _dec_cfg("sampler_groups", "sampler_groups",
                              lambda a: int(_a(a, "sampler_groups", 1))))
for _d in _RV6_FIELD:
    _b(_d, _c_rv6(_d))
_f3_flag = REGISTRY["f3_per_layer"].check
_b("f3_per_layer", lambda m, a, _f=_f3_flag: _f(m, a) + _c_f3_structure(m, a))
_f4_flag = REGISTRY["f4_adaln"].check
_b("f4_adaln", lambda m, a, _f=_f4_flag: _f(m, a) + _c_f4_structure(m, a))
_b("n_anchors", _c_n_anchors)
_b("anchor_v0_conditioned", _c_anchor_v0)
register("anchor_control_units", "elsewhere", reason=(
    "checked with --anchor-v0-conditioned against core.decoder.anchor_control_units (G-DVB), "
    "and against the artifact's own declaration by `_read_anchor_artifact`"))
register("anchor_ref_speed", "elsewhere", reason=(
    "checked with --anchor-v0-conditioned against core.decoder.anchor_ref_speed (G-DVB)"))
register("anchors", "elsewhere", reason=(
    "the vocabulary FILE: `_check_anchor_artifact_against_cfg` refuses a file/config mismatch and "
    "`_anchor_stamp` records the BUILT buffer by sha256 (`model.core.decoder.anchors`)"))
_b("sel_refined", _c_sel("sel_refined", "refined", lambda a: bool(_a(a, "sel_refined", False))))
_b("sel_score_emitted", _c_sel("sel_score_emitted", "score_emitted",
                               lambda a: bool(_a(a, "sel_score_emitted", False))))
_b("sel_score_emitted_t", _c_sel_emitted_t)
_b("sel_accel_max", _c_sel("sel_accel_max", "accel_max",
                           lambda a: None if _a(a, "sel_accel_max") is None
                           else float(_a(a, "sel_accel_max"))))
for _d, _attr, _dflt in (("feasible_decode", "feasible_decode", False),
                         ("feasible_entry", "feasible_entry", False),
                         ("feasible_mu", "feasible_mu", 0.7),
                         ("feasible_a_max", "feasible_a_max", 4.0),
                         ("feasible_kappa_max", "feasible_kappa_max", 0.2),
                         ("feasible_prefix_slots", "feasible_prefix_slots", 4)):
    _b(_d, _dec_cfg(_d, _attr, lambda a, _d=_d, _t=type(_dflt), _v=_dflt: _t(_a(a, _d, _v))))
for _d in SELECTION_KEYS.values():
    _b(_d, _c_selection(_d))
_b("nav_compliance_tau_rad", _c_navc_tau)
_b("nav_compliance_tau_file", _c_navc_tau_file)
_b("bev_coupling", _c_bev_coupling)
register("bev_coupling_learned_offsets", "elsewhere", reason="checked with --bev-coupling (G-DVB)")
register("bev_coupling_offset_max_m", "elsewhere", reason="checked with --bev-coupling (G-DVB)")
_b("wp_index", _c_wp_index)
for _d in ("wp_index_mode", "wp_index_detach", "wp_index_radius_m", "wp_index_hidden",
           "wp_index_scale_m"):
    register(_d, "elsewhere", reason="checked with --wp-index against the built layer's cfg "
                                     "(G-DVB); refused as a dead knob with --wp-index off")
register("wp_index_const_xy", "elsewhere", reason=(
    "the `const` CONTROL's address, refused as a dead knob off that mode (`_pin_refcv5_seams`) "
    "and stamped in `seams.wp_index`; checked by `assert_seams_are_built` (mode)"))
_b("withheld_bank", _c_withheld)
register("withheld_speed_max", "elsewhere", reason="checked with --withheld-bank (G-DVB)")
register("withheld_bank_warmup", "runtime", reason=(
    "a STEP threshold applied inside the loop (the bank goes live after N steps)"))
register("w_u0", "loss", _c_w_u0)
register("ack_ddim_no_u0", "record", reason=(
    "an OPERATOR acknowledgement; stamped as seams.u0_absent_under_ddim"))
register("mode", "runtime", reason=(
    "the in-training eval's decode mode (classifier vs diffusion steps) -- a forward ARGUMENT, "
    "not a module"))

# -- hierarchy / v3 --
_b("arm", _c_arm)
register("size", "elsewhere", reason=(
    "the RUNG: a whole-model choice; the built ledger `param_breakdown_v3` is stamped and the "
    "hier/flat pair is pinned by `REGISTERED_DELTA_KEYS` (C122)"))
register("smoke", "elsewhere", reason="the CI rung; same ledger as --size")
_b("no_strategic", _c_attr("no_strategic", "no_strategic",
                           lambda a: bool(_a(a, "no_strategic", False)),
                           owner=lambda m: _core(m).cfg,
                           where="core.cfg.no_strategic (the forward gate reads it)"))
_b("ego_history", _c_ego_history)
# refcv7 NEW-1: the plan is a residual on a causal kinematic prior
_b("residual_prior", _c_residual_prior)
# v8F alpha-1: the frozen P10 behind --residual-prior p10 (two dests, one check)
_b("p10_prior", _c_p10_prior)
register("p10_prior_sha256", "elsewhere", reason="checked with --p10-prior (_c_p10_prior): the file's bytes, the "
                                                  "built buffers' content, and the config pin")
for _d in ("ego_history_kind", "ego_history_hidden", "ego_history_out"):
    register(_d, "elsewhere", reason="checked with --ego-history against core.ego_hist.cfg (G-DVB)")
_b("ego_state_inject", _c_mod("ego_state_inject", "ego_inj",
                              lambda a: bool(_a(a, "ego_state_inject", False))))
_b("echo_base", _c_attr("echo_base", "echo_base", lambda a: bool(_a(a, "echo_base", False)),
                        owner=lambda m: m.cfg, where="model.cfg.echo_base (read by the forward)"))
_b("ego_valid_channel", _c_ego_valid_channel)
_b("ego_dropout", _c_attr("ego_dropout", "ego_dropout",
                          lambda a: None if _a(a, "ego_dropout") is None
                          else float(_a(a, "ego_dropout")),
                          owner=lambda m: _core(m).cfg, where="core.cfg.ego_dropout", tol=1e-9))
_b("nav_args", _c_mod("nav_args", "nav_arg_proj", lambda a: bool(_a(a, "nav_args", False))))
_b("max_speed_input", _c_mod("max_speed_input", "max_speed_cond",
                             lambda a: bool(_a(a, "max_speed_input", False))))
register("max_speed_mode", "elsewhere", reason=(
    "refused as INERT without --max-speed-input (`_pin_trainer_cfg`); the conditioner carries it"))
_b("max_speed_input_v6", _c_mod("max_speed_input_v6", "max_speed_1h_v6",
                                lambda a: bool(_a(a, "max_speed_input_v6", False))))
# v7F R1 equivalent (audit 2026-10-18): argv --plan-vmax-clamp == the BUILT model's cfg.plan_vmax_clamp
_b("plan_vmax_clamp", _c_attr("plan_vmax_clamp", "plan_vmax_clamp",
                              lambda a: bool(_a(a, "plan_vmax_clamp", False)),
                              owner=lambda m: m.cfg,
                              where="model.cfg.plan_vmax_clamp (the E9 block clamps the emitted plan)"))
_b("goal_point_inject", _c_goal_point)
register("goal_point_geo_prior", "elsewhere", reason="checked with --goal-point-inject (G-DVB)")
register("goal_point_t", "elsewhere", reason="checked with --goal-point-inject (G-DVB)")
register("goal_point_w", "loss", _c_loss_weight("goal_point_w", "_w_goal_point",
                                  lambda m: getattr(m, "gp_head", None) is not None,
                                  "model.gp_head is not None"))
_b("tac_goal_tok_head", _c_mod("tac_goal_tok_head", "tac_goal_tok_head",
                               lambda a: bool(_a(a, "tac_goal_tok_head", False))))
register("w_tac_goal", "loss", _c_loss_weight("w_tac_goal", "_w_tac_goal"))
_b("tac_decoder_v6", _c_tac_v6)
for _d in ("tac_decoder_d_bev", "tac_decoder_bev_detach", "tac_decoder_valid_threshold"):
    register(_d, "elsewhere", reason="checked with --tac-decoder-v6 against the built decoder (G-DVB)")
register("w_tac_v6", "loss", _c_loss_weight("w_tac_v6", "_w_tac_v6",
                              lambda m: getattr(m, "tac_decoder_v6", None) is not None,
                              "model.tac_decoder_v6 is not None"))
# ⛔⛔ DrivoR-T (SPEC_REFCV7 §6.1, PI 2026-09-26): `--refcv7` / `--w-r7-*` / `--r7-*` are the
# 2026-09-19 DrivoR-T draft (`Project Steering/SPEC_DRIVORT.md`), NOT refcv7, and are pending a
# mechanical rename to `drivort_*`. G-DVB reads NONE of their internals; it lists them with the
# literal default each must hold on a refcv7 launch. `check(..., forbid_kinds=("drivort",))`
# refuses any that is set; `train()` itself keeps DrivoR-T's own model-vs-weight refusal.
DRIVORT_DEFAULTS: dict[str, Any] = {
    "refcv7": False, "w_r7_wta": 0.0, "w_r7_scorer": 0.0, "r7_queries": 64, "r7_d_model": 256,
    "r7_layers": 4, "r7_heads": 8, "r7_img_pool": 2, "r7_no_select": False,
    "r7_scorer_self_attn": False, "r7_nav_tau_rad": 0.0, "r7_n_perturb": 32, "r7_toad": False,
    "r7_toad_iters": 5, "r7_toad_samples": 64, "r7_toad_seed": 0, "r7_w_ttc": 5.0,
    "r7_w_ep": 5.0, "r7_w_comf": 2.0,
}
for _d, _v in DRIVORT_DEFAULTS.items():
    REGISTRY[_d] = Lever(_d, "drivort", None, (
        "DrivoR-T (SPEC_DRIVORT.md), not refcv7: OFF on a refcv7 launch (SPEC_REFCV7 §6.1); "
        "pending the refcv7_* -> drivort_* rename"), _v)
register("goal_str", "elsewhere", reason=(
    "a LOSS switch on the strategic LAN goal; stamped as seams.goal_str_loss_applied and "
    "refused against --no-strategic (`route_loss_respects_strategic_bypass`)"))
_b("graft_lan", _c_graft_lan)
register("lan_arclengths", "elsewhere", reason=(
    "the LAN label ladder; pinned onto core.lan (`LanConfig(k=len(...))`) when LAN is on"))
register("lan_min_lead_m", "data", reason="a LAN LABEL derivation parameter (dataset side)")

# -- agents / perception / bev aux --
_b("agents", _c_agents)
register("w_agent", "loss", _c_loss_weight("w_agent", "_w_agent"))
_b("agent_cls_weight", lambda m, a: _eq(
    "agent_cls_weight", str(_a(a, "agent_cls_weight", "off")) != "off",
    getattr(m, "_cls_class_weight", None) is not None, "model._cls_class_weight is not None"))
for _d in ("agent_queries", "agent_w_project", "agent_w_ground", "agent_rig_camera",
           "agent_cam_height", "agent_sigma_range", "agent_miss_rate", "agent_pad",
           "agent_presence_hard"):
    register(_d, "elsewhere", reason=(
        "an agent-seam knob: every value must be recoverable from `seams.agent_knobs` "
        "(`assert_knobs_stamped`), and the seam itself is built-checked by --agents (G-DVB) and "
        "`assert_seams_are_built`"))
# -- refcv7 A9: the refined slot heads (R1-R3). Each reads BOTH built slot heads -- the
#    learned agent head (`core.agent_head`) and the box decoder (`_perception.box_dec`) --
#    and the loss config each head's loss reads. A flag set with NO learned head is itself
#    a mismatch (declared, built nowhere).
def _slot_heads(m):
    out = []
    ah = getattr(_core(m), "agent_head", None)
    if ah is not None and hasattr(ah, "deep_supervision"):      # learned, not the oracle
        out.append(("agent", ah, getattr(getattr(_core(m), "cfg", None), "agents", None)))
    br = getattr(m, "_perception", None)
    bd = getattr(br, "box_dec", None) if br is not None else None
    if bd is not None:
        out.append(("box3d", bd, getattr(br, "cfg", None)))
    return out


def _c_slot(dest, default, read, where, tol=None):
    def chk(m, a):
        want = _a(a, dest, default)
        want = type(default)(want) if want is not None else default
        heads = _slot_heads(m)
        out = []
        if not heads and want != default:
            out.append(Mismatch(_flag(dest), want, "no learned slot head built",
                                "core.agent_head / _perception.box_dec",
                                "a refinement declared on a model that built no slot head"))
        for name, dec, lcfg in heads:
            got = read(dec, lcfg)
            if tol is not None:
                out += _near(dest, float(want), got, f"{name}: {where}", tol=tol)
            else:
                out += _eq(dest, want, got, f"{name}: {where}")
        return out
    return chk


def _c_slot_vis1(m, a):
    want = bool(_a(a, "slot_vis1", False))
    out = _eq("slot_vis1", want, bool(getattr(m, "_vis1", False)),
              "model._vis1 (read by the loss-time batch block)")
    return out + _c_slot("slot_vis1", False, lambda d, c: bool(getattr(c, "vis1", False)),
                         "loss config .vis1 (read by the loss)")(m, a)


_b("slot_presence_loss", _c_slot("slot_presence_loss", "bce",
                                  lambda d, c: str(getattr(c, "presence_loss", "<absent>")),
                                  "loss config .presence_loss (read by the loss)"))
_b("slot_presence_prior", _c_slot("slot_presence_prior", 0.05,
                                   lambda d, c: getattr(d, "presence_prior", None),
                                   "decoder.presence_prior (its init bias)", tol=1e-12))
_b("slot_deep_supervision", _c_slot("slot_deep_supervision", False,
                                     lambda d, c: bool(getattr(d, "deep_supervision", False)),
                                     "decoder.deep_supervision (read by the forward)"))
_b("slot_vis1", _c_slot_vis1)


def _c_slot_query_select(m, a):
    want = str(_a(a, "slot_query_select", "learned") or "learned")
    br = getattr(m, "_perception", None)
    out = _eq("slot_query_select", want == "heatmap", getattr(br, "box_heat", None) is not None,
              "model._perception.box_heat is not None", "HQS's heatmap is built iff heatmap is declared")
    out += _eq("slot_query_select", want == "learned_ref", getattr(br, "box_refpts", None) is not None,
               "model._perception.box_refpts is not None", "the reference points are built iff learned_ref")
    if br is not None:
        out += _eq("slot_query_select", want, str(getattr(br.cfg, "query_select", "learned")),
                   "model._perception.cfg.query_select (read by the forward)")
    return out


_b("slot_query_select", _c_slot_query_select)
register("vis1_sidecar", "data", reason=(
    "the VIS-1 visibility sidecar (refcv7 A9 R3); its sha256 is stamped in config.json[vis1] "
    "and the dataset REFUSES a missing clip, frame, row or a mismatched track/centre"))


def _c_map_hires_class_thresholds(m, a):
    """refcv7 diagnostics F1/F2 (2026-10-04, OPT-IN): the thresholds the loss row and the monitor read
    (``model._map_hires_class_thresholds``) ARE the file argv names -- by sha256 on the stamp the trainer wrote, and
    value by value on the tensor (the expectation parsed from the file here, never from the loader under test) -- and an
    argv with no file builds none."""
    import hashlib
    import json
    from pathlib import Path
    path = _a(a, "map_hires_class_thresholds", None)
    t = getattr(m, "_map_hires_class_thresholds", None)
    st = getattr(m, "_map_hires_class_thresholds_stamp", None)
    where = "model._map_hires_class_thresholds (read by the 10 cm loss row and the monitor)"
    if bool(path) != (t is not None):
        return [Mismatch(_flag("map_hires_class_thresholds"), path, None if t is None else "a tensor", where,
                         "the thresholded monitor would run on no declared file (or the declared file be ignored)")]
    if not path:
        return []
    raw = Path(path).read_bytes()
    out = _eq("map_hires_class_thresholds", hashlib.sha256(raw).hexdigest()[:12],
              str((st or {}).get("sha256", ""))[:12],
              "model._map_hires_class_thresholds_stamp['sha256'] vs sha256(argv file)")
    want = [float(v) for v in json.loads(raw.decode("utf-8")).get("tau_phat_logit") or ()]
    got = [float(v) for v in t.detach().cpu().reshape(-1).tolist()]
    if len(want) != len(got) or any(abs(x - y) > 1e-6 for x, y in zip(want, got)):
        out.append(Mismatch(_flag("map_hires_class_thresholds"), want, got, where))
    return out


_b("map_hires_class_thresholds", _c_map_hires_class_thresholds)
register("det_presence_gates", "data", reason=(
    "the per-head detection-gate JSON (refcv7 diagnostics F4, OPT-IN); read ONLY by the in-run eval census "
    "(`detection_metrics.gated_census_keys`, new `eval_<head>_gated_*` keys) -- never by the model or the planner. "
    "`_pin_slot_refine` refuses a missing / invalid file or one without --slot-vis1 before config.json, and its "
    "sha256 is stamped in config.json[vis1][calib][presence_gates]"))
register("det_nms", "data", reason=(
    "the per-head NMS radius + gate JSON (refcv8 WP-C F4b / INTEGRATION_WPC I1, OPT-IN); read ONLY by the in-run eval "
    "census (`detection_nms.nms_census_keys`, new `eval_<head>_nms_*` keys) -- never by the model or the planner. "
    "`_pin_wpc_fixes` refuses a missing / invalid file or one without --slot-vis1 before config.json, and its sha256 "
    "is stamped in config.json[vis1][calib][det_nms]"))
register("det_zh_trust", "data", reason=(
    "the box3d z / h range-trust JSON (refcv8 WP-C fix 5 / INTEGRATION_WPC I2, OPT-IN); read ONLY by the in-run eval "
    "(`detection_zh.zh_range_keys`, new `eval_box3d_zh_*` keys; the packs gain pair_zh_range / pair_h_err in EVAL mode "
    "only, via model._det_zh_range) -- never by the model, the planner or a loss. `_pin_wpc_fixes` refuses a missing / "
    "invalid file or one without --slot-vis1 / --w-box3d > 0 / --join3d before config.json; sha256 stamped in "
    "config.json[vis1][calib][det_zh_trust]"))
register("join_defect_masks", "data", reason=(
    "the agent-join label-defect list (refcv8 WP-C fixes 3+4 / INTEGRATION_WPC I3, OPT-IN): the TRAIN join reader "
    "(`JoinFileReader(defect_masks=)`) drops the ego-as-agent boxes and MASKS the id-switch rate rows; the eval reader "
    "is deliberately unmasked. `_pin_wpc_fixes` refuses it without --agent-join or with an invalid file before "
    "config.json; counts + sha256 land in config.json[agent_join_stats][train][defect_masks]"))
_b("w_map", _c_perception)
register("w_box3d", "elsewhere", reason="checked with --w-map against model._perception (G-DVB)")
_b("map_lift_valid_mask", _c_attr("map_lift_valid_mask", "_map_lift_valid_mask",
                                  lambda a: bool(_a(a, "map_lift_valid_mask", True))))
_b("box3d_visible_filter", _c_attr("box3d_visible_filter", "_box3d_visible_filter",
                                   lambda a: bool(_a(a, "box3d_visible_filter", True))))
_b("bev_aux", _c_bev_aux)
register("w_bev_aux", "loss", _c_loss_weight("w_bev_aux", "_w_bev_aux"))
_b("bev_aux_shuffle", _c_attr("bev_aux_shuffle", "_bev_shuffle",
                              lambda a: bool(_a(a, "bev_aux_shuffle", False))))
for _d in ("bev_aux_occlusion", "bev_aux_detach", "bev_aux_rng", "bev_aux_rmax",
           "bev_aux_pos_weight", "bev_aux_hidden", "bev_aux_dtok"):
    register(_d, "elsewhere", reason=(
        "a BEV-aux knob pinned onto core.bev_aux (BEVAuxConfig) and stamped in seams.bev_aux; the "
        "head itself is built-checked by --bev-aux (G-DVB)"))
register("conflict_detector", "runtime", reason=(
    "an INSTRUMENT built after config.json (`GradientConflictDetector.for_model`); refused when "
    "`on` with no perception term, and its config is stamped as `conflict_detector`"))
register("conflict_mode", "runtime", reason="the conflict detector's mode (stamped)")
register("conflict_every", "runtime", reason="the conflict detector's cadence (stamped)")
register("grad_probe_modules", "runtime", reason="logging only (per-module grad_abs_sum rows)")
register("ablate_frames", "runtime", reason=(
    "a gate CONTROL applied to the BATCH (frames zeroed), stamped as `ablate_frames`"))

# -- optimiser / schedule --
for _d in ("opt", "weight_decay", "encoder_lr_mult", "lr"):
    register(_d, "elsewhere", reason=(
        "the OPTIMIZER that will run is checked against the recipe by "
        "`assert_optimizer_matches_recipe` after `build_optimizer`"))
register("warmup", "runtime", reason="the lr schedule (applied per step by `apply_lr_schedule`)")
register("steps", "runtime", reason="the run length")
register("batch", "runtime", reason="the batch size (a data-loader argument)")
register("seed", "runtime", reason="the RNG seed (recorded; data order is ResumableEpochSampler)")
register("cudnn_benchmark", "runtime", reason="a backend setting, stamped as READ BACK")

# -- data / labels / sidecars / IO --
for _d, _why in (
        ("data_root", "the corpus path"), ("v2_cache", "the corpus path"),
        ("prefetch_factor", "a data-loader argument"), ("u8_batches", "the in-flight dtype"),
        ("eval_cache", "the eval corpus path"), ("eval_labels", "the eval label blob"),
        ("clip_clock_sidecar", "the label CLOCK source; G3 checks the clock it produces"),
        ("pose_sync_sidecar", "the X10 pose-to-image timing sidecar (training ego-state clock; stamped `pose_sync`)"),
        ("label_clock_max_unverified", "G3's coverage cap (an operator decision, stamped)"),
        ("v7_labels", "the train label blob"), ("cot_negative_sidecar", "a label sidecar"),
        ("tac_goal_negatives", "the label NEGATIVE policy"), ("v2_lru", "a cache size"),
        ("allow_eval_clips_in_train", "a corpus-split override (stamped)"),
        # H-NT-DECIDE-1 (PREREG_NT_DECIDE): input-path only, each stamped in config.json[nt_decide]
        ("window_starts", "the TRAIN window index filter (t = 0 per NavSim token-episode; stamped)"),
        ("nt_heldout", "the NavSim held-out log guard (a corpus-split refusal; stamped)"),
        ("nt_heldout_sha256", "the pinned digest of the held-out guard file"),
        ("nt_token_table", "the clip -> (token, log) table the held-out guard reads"),
        ("r8_speed_unknown_always", "the declared all-UNKNOWN train speed sidecar (a sidecar-reader switch; "
                                    "the trained unknown row is the model's existing input)"),
        ("require_parity", "a corpus-parity refusal"), ("synth_episodes", "the CI corpus"),
        ("episodes", "a corpus subset size"), ("map_gt_root", "the SAM3 map GT path"),
        ("map_min_coverage", "a map-GT coverage filter"), ("map_lru", "a cache size"),
        ("join3d", "the 3-D box join path"), ("agent_join", "the agent label join path"),
        ("agent_join_no_rates", "a join reporting switch"),
        ("agent_join_verify", "the join digest check"),
        ("agent_join_allow_legacy_ids", "a join id override"),
        ("agent_rig_extrinsics", "the per-clip camera table (lift + projection geometry)"),
        ("agent_rig_extrinsics_allow_partial", "an extrinsics coverage override"),
        ("speed_max_sidecar_v6", "the max-speed INPUT sidecar (train)"),
        ("speed_max_sidecar_v6_eval", "the max-speed INPUT sidecar (eval)"),
        ("nav_from_v7", "the nav command SOURCE (labels)"),
        ("trunk_bn_recalib_seed", "which windows recalibrate BN (data)")):
    register(_d, "data", reason=_why)
for _d, _why in (
        ("eval_every", "in-training eval cadence"), ("eval_batches", "in-training eval size"),
        ("eval_window_dump", "an eval output path"), ("out", "the run directory"),
        ("workers", "data-loader workers"), ("log_every", "logging cadence"),
        ("save_every", "checkpoint cadence"), ("device", "the device"),
        ("snapshot_steps", "H-NT-DECIDE-1 model-only RAW + EMA snapshot steps (checkpoint cadence)"),
        ("preflight", "the preflight mode switch")):
    register(_d, "runtime", reason=_why)


# ============================================================================
# the API
# ============================================================================

def coverage(parser) -> list[str]:
    """Every ``dest`` of ``parser`` with no registry entry (``[]`` == every flag is covered)."""
    dests = sorted({a.dest for a in parser._actions if a.dest not in ("help",)})
    return [d for d in dests if d not in REGISTRY]


#: ⛔⛔ PI RULING 2026-09-26, verbatim: *"go with your recommendation for E1, assure that the three
#: selection mechanism are on"* (SPEC_REFCV7 §7 / A2, GOALS D-REFCV7-E1). The trainer's defaults
#: stay OFF (other arms bit-identical); a refcv7 launch must carry all three, built.
REFCV7_REQUIRED_ON: tuple[str, ...] = ("graft_tac8_prior", "graft_nav_compliance",
                                       "speed_ceiling_filter")

#: ⛔⛔ SPEC_REFCV7 §10 (A5): refcv7's prior is ``ha0_ext_pose`` -- past poses only -- and "G-DVB
#: refuses any other mode for a refcv7 launch": ``ha0_ext`` reads the recorded STEER at t0 (no PI
#: ruling on that channel at inference; NavSim has none, so BAR-R7-N1 could not be scored),
#: ``cv_yawrate`` starts 0.23 m behind the bar it must beat, ``off`` is refcv6. It requires
#: ``--ego-history``, the window the prior reads. A LITERAL, never read from kinematic_prior.
REFCV7_RESIDUAL_PRIOR: str = "ha0_ext_pose"


#: v8F rung alpha, arm alpha-1: the ONE prior a v8f launch carries (PLAN_V8F section 6: "the refcv8 recipe with ONE
#: lever changed: the residual prior -> P10"), the POSE-ONLY P10: alpha-0's prior `ha0_ext_pose` reads past poses only, so
#: swapping in a steer-reading P10 would move TWO things (the prior AND the input set; SPEC_REFCV7 A5 excluded the steer
#: channel). The steer variant `p10` is the optional arm alpha-1s, pending the PI. A LITERAL, like REFCV7_RESIDUAL_PRIOR.
V8F_RESIDUAL_PRIOR: str = "p10_pose"


def check_refcv7_required(model, args, *, tau_file: str | None = None,
                          residual_prior: str | None = None) -> list[Mismatch]:
    """-> a Mismatch for every REFCV7_REQUIRED_ON lever that is OFF in argv or UNBUILT in the
    model, for a residual prior that is not REFCV7_RESIDUAL_PRIOR in argv or on the BUILT
    decoder, and for an ego history OFF in argv or not built ([] == a refcv7 build). With
    ``tau_file`` (the banked `raw/nav_compliance_tau_train.json`), argv's
    `--nav-compliance-tau-rad` must equal its `tau`.
    """
    out: list[Mismatch] = []
    built = _sel_built(model)
    for dest in REFCV7_REQUIRED_ON:
        key = {v: k for k, v in SELECTION_KEYS.items()}[dest]
        if not bool(_a(args, dest, False)):
            out.append(Mismatch(_flag(dest), "ON (PI 2026-09-26, D-REFCV7-E1)", "OFF in argv",
                                "argv", "refcv7 requires all three selection mechanisms"))
        if not built[key]:
            out.append(Mismatch(_flag(dest), "BUILT", "not built",
                                f"selection mechanism `{key}` (built)",
                                "refcv7 requires all three selection mechanisms"))
    # ---- SPEC_REFCV7 §10 (A5): the prior, in argv AND on the built decoder ---------------- #
    want_prior = REFCV7_RESIDUAL_PRIOR if residual_prior is None else str(residual_prior)
    why_prior = ("SPEC_REFCV7 §10 (A5): a refcv7 launch uses ha0_ext_pose only" if residual_prior is None else
                 "the profile's ONE admissible prior (v8F alpha: PLAN_V8F section 6)")
    got = str(_a(args, "residual_prior", "off"))
    if got != want_prior:
        out.append(Mismatch("--residual-prior", want_prior, got, "argv", why_prior))
    dec = getattr(_core(model), "decoder", None)
    built = str(getattr(dec, "residual_prior", "<absent>")) if dec is not None else "<absent>"
    if built != want_prior:
        out.append(Mismatch("--residual-prior", want_prior, built,
                            "core.decoder.residual_prior",
                            "SPEC_REFCV7 §10 (A5): the BUILT prior is the one that trains"))
    # ...and the observed pose window it reads
    if not bool(_a(args, "ego_history", False)):
        out.append(Mismatch("--ego-history", "ON (SPEC_REFCV7 §10)", "OFF in argv", "argv",
                            "ha0_ext_pose reads the observed pose window"))
    if getattr(_core(model), "ego_hist", None) is None:
        out.append(Mismatch("--ego-history", "BUILT", "not built", "core.ego_hist",
                            "ha0_ext_pose reads the observed pose window"))
    if tau_file is not None:
        import json as _json
        want = float(_json.load(open(tau_file, encoding="utf-8"))["tau"])
        got = float(_a(args, "nav_compliance_tau_rad", 0.0) or 0.0)
        if abs(got - want) > 1e-12:
            out.append(Mismatch("--nav-compliance-tau-rad", want, got, f"argv vs {tau_file}",
                                "tau must be the value derived on the TRAIN split"))
    return out


def drivort_levers_set(args) -> list[str]:
    """The DrivoR-T flags ``args`` sets away from their literal defaults (SPEC_REFCV7 §6.1)."""
    out = []
    for d, v in DRIVORT_DEFAULTS.items():
        got = getattr(args, d, v)
        if (abs(float(got) - float(v)) > 1e-12 if isinstance(v, float) else got != v):
            out.append(_flag(d))
    return out


_RIG_ABSENT_RE = re.compile(r"has no attribute '([A-Za-z_0-9]+)'")


def _rig_exempt(model, exc) -> bool:
    """refcv9 C7 (--r9-perc-rig): a lever READER that raised because it reads a planner / tactical module the rig does
    not build (``RefCModel`` has no ``decoder`` ...) is EXEMPT -- the planner levers are refused at argv by
    ``refcv9_perc_rig.pin_args`` and the rig's own ``dvb_check`` asserts the built roots. Exempt ONLY an AttributeError
    naming a skipped planner module on a model that declares ``_perc_rig``; any other reader failure, and any failure on
    a non-rig model, is still a FAIL."""
    if not bool(getattr(getattr(model, "core", model), "_perc_rig", False)) or not isinstance(exc, AttributeError):
        return False
    m = _RIG_ABSENT_RE.search(str(exc))
    if m is None:
        return False
    from tanitad.refs import refcv9_perc_rig as _rig
    return m.group(1) in {s.split(".")[-1] for s in _rig.RIG_SKIPPED_MODULES}


def check(model, args, parser=None, *, forbid_kinds: tuple = ()) -> list[Mismatch]:
    """-> every declared-vs-built mismatch on the BUILT ``model``; ``[]`` == clean.

    ``forbid_kinds=("drivort",)`` -- what a refcv7 launch passes -- also refuses every DrivoR-T
    flag set away from its default (SPEC_REFCV7 §6.1). ``train()`` does not forbid them, so a
    DrivoR-T arm still trains under its own refusals until it is renamed.

    ⛔ Order of the report: unregistered flags first (a flag G-DVB cannot see is a hole in the
    guard itself), then every lever's mismatches in registry order, then the selection
    DECLARATION, then the grad-unreachable DECLARATION (batch 3: the frozen modules against
    argv), then G-HYG on the config tree the model holds.
    """
    out: list[Mismatch] = []
    if parser is not None:
        for d in coverage(parser):
            out.append(Mismatch(_flag(d), "a G-DVB registry entry", "none",
                                "tanitad.train.declared_vs_built.REGISTRY",
                                "a trainer flag with no declared-vs-built entry is refused "
                                "(SPEC_REFCV7 §2): register it with its built reader"))
    _rig_skipped = []
    for lever in list(REGISTRY.values()):
        if lever.kind in ("built", "loss") and lever.check is not None:
            try:
                out += list(lever.check(model, args) or [])
            except Exception as e:                  # a reader that cannot read is a FAIL
                if _rig_exempt(model, e):           # refcv9 C7: reads a module the rig does not build
                    _rig_skipped.append(lever.dest)
                    continue
                out.append(Mismatch(_flag(lever.dest), "readable", f"{type(e).__name__}: {e}",
                                    "G-DVB reader", "the built value could not be read"))
    if "drivort" in tuple(forbid_kinds):
        for f in drivort_levers_set(args):
            d = f[2:].replace("-", "_")
            out.append(Mismatch(f, DRIVORT_DEFAULTS[d], getattr(args, d, None), "argv",
                                "a DrivoR-T lever on a refcv7 launch (SPEC_REFCV7 §6.1): "
                                "refcv7 passes none of them"))
    if _rig_skipped:
        print("[g-dvb] r9-perc-rig: %d lever reader(s) read a planner module the rig does not build and are EXEMPT "
              "(planner flags are refused at argv by refcv9_perc_rig.pin_args): %s" % (len(_rig_skipped), ", ".join(_rig_skipped)),
              flush=True)
    for _fn in (_c_selection_declaration, check_grad_unreachable):
        try:
            out += _fn(model, args)
        except AttributeError as e:
            if not _rig_exempt(model, e):            # refcv9 C7: only a planner-module absence on a rig model
                raise
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        for path, cls, attr in undeclared_attributes(cfg, "model.cfg"):
            out.append(Mismatch(f"{path}.{attr}", "a declared field", "an ad-hoc attribute",
                                f"{path} ({cls})", "G-HYG: dropped by the next rebuild"))
    return out


def refuse_on_mismatch(model, args, parser=None, where: str = "train", *,
                       forbid_kinds: tuple = ()) -> None:
    """``SystemExit`` naming EVERY mismatch, or return ``None`` when the build is clean."""
    bad = check(model, args, parser, forbid_kinds=forbid_kinds)
    if bad:
        raise SystemExit(
            f"[G-DVB] ⛔⛔ {where}: {len(bad)} lever(s) DECLARED in argv are NOT what the model "
            f"BUILT. Refusing before the first step -- a run that trains the other arm while "
            f"its record names this one is FALSE PROVENANCE (D-REFCV6-EQUALIZE-DROPPED, "
            f"D-REFCV6-F3-WHITELIST, D-REFCV6-CONFIG-BUILD):\n  - "
            + "\n  - ".join(str(b) for b in bad))


# ============================================================================
# D3 (2026-09-26): declared vs LOGGED -- the same defect class, one step later
# ============================================================================

def check_logged_rows(config: dict, rows) -> list[Mismatch]:
    """-> a Mismatch per key the run DECLARED it logs (config.json ``grad_reach_logging``) that a
    regular metrics row (one carrying ``loss``) does NOT carry, and per ``ga_*`` key in any row of
    a run that declared none ([] == the rows carry exactly what config.json declared).

    ⛔⛔ An instrument that is BUILT and DECLARED but never WRITES is the declared-vs-built defect
    one step later. MEASURED 2026-09-26 by the map-signal audit: refcv6-r101-s0 reports per-head
    gradient reach, and **0 of its 4,621 metrics rows carry a `ga_*` key** -- the row was filled
    on the pre-increment step and written on the post-increment one. Run this on a launch
    smoke's ``metrics.jsonl``; the trainer runs it itself on its FIRST log row and refuses.
    ⚠️ A config.json with NO declaration (a pre-D3 trainer) is itself a Mismatch: nothing in it
    says what should have been logged, so nothing can be shown to have been.
    """
    dec = (config or {}).get("grad_reach_logging")
    if not isinstance(dec, dict):
        return [Mismatch("grad_reach_logging", "a declaration in config.json", None,
                         "config.json", "pre-D3 trainer: nothing says what the run logs")]
    keys = [str(k) for k in (dec.get("keys") or [])]
    regular = [r for r in rows if isinstance(r, dict) and "loss" in r]
    out: list[Mismatch] = []
    if dec.get("declared"):
        if not keys:
            out.append(Mismatch("grad_reach_logging.keys", "the ga_* keys of the built heads",
                                [], "config.json", "declared ON with an empty key list"))
        if not regular:
            out.append(Mismatch("grad_reach_logging", "at least one metrics row", 0,
                                "metrics.jsonl",
                                "no regular (loss-carrying) row to hold the declaration against"))
        for r in regular:
            miss = [k for k in keys if k not in r]
            if miss:
                out.append(Mismatch("grad_reach_logging", keys, [k for k in keys if k in r],
                                    f"metrics.jsonl row step={r.get('step')}",
                                    f"declared ga_* keys MISSING: {miss}"))
    else:
        for r in rows:
            extra = sorted(k for k in (r if isinstance(r, dict) else {})
                           if str(k).startswith("ga_"))
            if extra:
                out.append(Mismatch("grad_reach_logging", "no ga_* key (declared OFF)", extra,
                                    f"metrics.jsonl row step={r.get('step')}",
                                    "a key the run did not declare: an OFF arm's schema must "
                                    "equal the pre-instrument trainer's"))
    return out


# ============================================================================
# BATCH 3 (a), 2026-09-27: BUILT, BYPASSED BY DESIGN -- the grad-unreachable declaration
# ============================================================================
# MEASURED by the refcv7 launch gate's G-LIVE smoke: three modules take ZERO gradient on the
# refcv7 argv. Each is bypassed BY CONSTRUCTION, so the model FREEZES and DECLARES it
# (`tanitad/models/_gradreach.declare_grad_unreachable`, kept built for strict checkpoint
# loads). A freeze is exactly what could hide a dead group from G-LIVE, so it is held here in
# BOTH directions against a LITERAL rule table read from ARGV -- never from the config or the
# model -- and `probe_grad_unreachable` re-opens the frozen tensors for one backward to MEASURE
# that no loss reaches them.

#: (module path, the argv rule, why) -- the modules a refc_v3 build DECLARES grad-unreachable.
GRAD_UNREACHABLE_RULES: tuple[tuple[str, str, str], ...] = (
    ("core.decoder.offset_head", "--sampler ddim",
     "a sampler build: `_sample` REPLACES the classifier-pass fan bank + offset"),
    ("core.decoder.control_head", "--sampler ddim --f3-per-layer",
     "F3: the cascade's per-layer heads emit the fan (refcv6_diffusion.CascadeHeads)"),
    ("scorer.goal_point", "--arm hier",
     "E9 always passes the structured goal; the free decode is only out['goal_point_free']"),
)

#: ⛔⛔ refcv7 RESTART FREEZE (the launch gate's G-LIVE ADMITTED these ten leaf groups by flag at
#: launch -- `launch_gate.PROFILES["refcv7"]["live_dead_admitted"]` -- and the model-side
#: declaration was owed at the next restart). MEASURED dead twice: G-LIVE's launch smoke (10 of 474
#: leaf groups) and the live run's step-1,500 checkpoint (the only 20 of 808 optimiser entries with
#: no AdamW state). The MODEL side is `refc_v3.BYPASS_DECLARATIONS` (keyed on the CORE config);
#: this is the ARGV side, written independently. (module path, the argv flag, why)
#: A row whose module the build did not construct is not demanded (see check_grad_unreachable).
GRAD_UNREACHABLE_BYPASS_RULES: tuple[tuple[str, str, str], ...] = (
    ("core.strategic.gru", "--no-strategic", "the strategic ctx is a diagnostic only"),
    ("core.strategic.proj", "--no-strategic", "the strategic ctx projection"),
    ("nav_to_str", "--no-strategic", "nav -> strategic ctx (diagnostic only)"),
    ("str_goal_head", "--no-strategic", "the strategic goal head; its loss is dropped"),
    ("gstr_embed", "--no-strategic", "S-BYPASS-2: the g_str FiLM is skipped"),
    ("gstr_film", "--no-strategic", "S-BYPASS-2: the g_str FiLM is skipped"),
    ("core.decoder.ctx_to_cond", "--no-strategic", "S-BYPASS-1: the decoder gets ctx=None"),
    ("core.route_head", "--no-strategic", "the route readout; route_loss_applied False"),
    ("core.decoder.lat_to_anchor", "--graft-tac8-prior", "the 8x8 posterior replaces lat3"),
    ("core.decoder.lon_to_anchor", "--graft-tac8-prior", "the 8x8 posterior replaces lon3"),
)
_BYPASS_ARGV = {"--no-strategic": "no_strategic", "--graft-tac8-prior": "graft_tac8_prior"}

#: the attributes the two freeze declarations set (`_gradreach.GRAD_UNREACHABLE_FLAG` and
#: `v6.FROZEN_EXTERNAL_FLAG`), read BY NAME so this module imports neither torch nor v6
_GRAD_UNREACHABLE_ATTR = "_tanitad_grad_unreachable"
_FROZEN_EXTERNAL_ATTR = "_tanitad_frozen_external"
#: ``--r8-train-only-map`` (PI D-R9-MAPHEAD-PRECISION, 2026-10-26): the ROOT model's freeze record
#: (``map_only_ft.MARKER_ATTR``), read BY NAME like the two above. Its ``modules`` are the ONLY trainable subtrees;
#: every parameter outside them is frozen BY THAT DECLARATION. The trainable set itself is held against argv by the
#: flag's own ``built`` lever (``map_only_ft.dvb_check``).
_MAP_ONLY_ATTR = "_tanitad_map_only_ft"
#: ``--r9-calib-stage`` (refcv9 R9-PF, REFCV9_INMODEL_DESIGN.md): the same shape of ROOT record
#: (``refcv9_progress.CALIB_MARKER_ATTR``) -- its ``modules`` (the progress head) are the ONLY trainable subtrees; the
#: trainable set is held against argv by the flag's own ``built`` lever (``refcv9_progress.register_dvb_levers``).
_R9_CALIB_ATTR = "_tanitad_r9_calib"
#: ``--r10-rl`` (R10-RL pilot, D-R10RL-KTRL-DVB-1, MM 2026-12-16): the same shape of ROOT record
#: (``refcv10_rl_train.FREEZE_ATTR``) -- its ``modules`` (the gen copy of the split last decoder layer) are the ONLY trainable
#: subtrees; every parameter outside them is frozen BY THAT DECLARATION. The trainable set itself is held against the literal
#: gen list by ``refcv10_rl_train.build_optimizer`` / ``refcv10_rl.check_trainable``. MEASURED on Thor 2026-12-16: without it the
#: real trainer refused the first RL launch (KT-RL) with 820 "undeclared" frozen parameters.
_R10RL_ATTR = "_tanitad_r10rl_freeze"


def expected_grad_unreachable(args) -> dict[str, str]:
    """``{module path: why}`` -- the rule column of GRAD_UNREACHABLE_RULES evaluated on argv."""
    ddim = str(_a(args, "sampler", "none")) == "ddim"
    on = {"core.decoder.offset_head": ddim,
          "core.decoder.control_head": ddim and bool(_a(args, "f3_per_layer", False)),
          "scorer.goal_point": str(_a(args, "arm", "")) == "hier"}
    out = {p: why for p, _rule, why in GRAD_UNREACHABLE_RULES if on[p]}
    out.update(expected_bypass_unreachable(args))
    return out


#: refcv10 S3 (MM Q11, SPEC_REFCV10_S3 sec. 8.1): `--r10-strategic-tac` RE-OPENS these six of the `--no-strategic` rows (the strategic -> tactical edge, trained by the strategic goal loss), so
#: with the flag in argv they are NOT expected grad-unreachable. ``core.decoder.ctx_to_cond`` and ``core.route_head`` stay bypassed. Written independently of the model-side list
#: (`refc_v3.RefCV3Model.R10_STR_TAC_MODULES`); tests/test_r10_s3_wiring.py holds the two equal.
R10_STR_TAC_REOPENED: tuple[str, ...] = ("core.strategic.gru", "core.strategic.proj", "nav_to_str", "str_goal_head", "gstr_embed", "gstr_film")


def expected_bypass_unreachable(args) -> dict[str, str]:
    """``{module path: why}`` -- GRAD_UNREACHABLE_BYPASS_RULES evaluated on argv (the refcv7
    restart freeze): a row is ON when its flag is in argv, EXCEPT the six rows `--r10-strategic-tac` re-opens (Q11)."""
    reopened = set(R10_STR_TAC_REOPENED) if bool(_a(args, "r10_strategic_tac", False)) else set()
    return {p: why for p, flag, why in GRAD_UNREACHABLE_BYPASS_RULES
            if bool(_a(args, _BYPASS_ARGV[flag], False)) and p not in reopened}


def _built_module(model, path: str) -> bool:
    node = model
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return False
    return callable(getattr(node, "named_parameters", None))


def _freezes(model) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for name, mod in model.named_modules():
        for attr in (_GRAD_UNREACHABLE_ATTR, _FROZEN_EXTERNAL_ATTR):
            why = getattr(mod, attr, None)
            if why:
                out[name] = (attr, str(why))
    return out


def declared_grad_unreachable(model) -> dict[str, str]:
    """``{module path: reason}`` of every subtree the BUILT model declared grad-unreachable
    (`config.json` records it: a frozen tensor that cannot say WHY it is frozen is the defect)."""
    if not callable(getattr(model, "named_modules", None)):
        return {}
    return {p: why for p, (attr, why) in sorted(_freezes(model).items())
            if attr == _GRAD_UNREACHABLE_ATTR}


def _under(name: str, prefix: str) -> bool:
    return prefix == "" or name == prefix or name.startswith(prefix + ".")


def check_grad_unreachable(model, args) -> list[Mismatch]:
    """-> the frozen-by-declaration modules held against argv; ``[]`` == they agree.

    * a module argv says is bypassed and the build did NOT declare (left trainable, it is a
      dead group G-LIVE refuses);
    * a declaration argv does NOT justify (a freeze that hides a live head from G-LIVE);
    * a declared module trainable again (the v6 stage-freeze class: a later pass UNDID the
      constructor's freeze -- `_gradreach.py`'s own measurement);
    * ANY frozen parameter outside a declared subtree (grad-unreachable or frozen-external).
    A hand-built stand-in with no ``named_parameters`` (unit tests) has nothing built and
    nothing declared, and returns ``[]``.
    """
    if not callable(getattr(model, "named_parameters", None)):
        return []
    decl = _freezes(model)
    gr = {p: why for p, (attr, why) in decl.items() if attr == _GRAD_UNREACHABLE_ATTR}
    want = expected_grad_unreachable(args)
    # the refcv7 restart freeze: a bypass row whose module this build did not construct is not
    # demanded (it cannot be a dead TRAINABLE group); every built one is.
    _bp = {p for p, _f, _w in GRAD_UNREACHABLE_BYPASS_RULES}
    want = {p: w for p, w in want.items() if p not in _bp or _built_module(model, p)}
    out: list[Mismatch] = []
    for p in sorted(set(want) - set(gr)):
        out.append(Mismatch(f"grad_unreachable[{p}]", "declared (argv: bypassed by design)",
                            "not declared", p,
                            f"{want[p]} -- left trainable it is a dead group G-LIVE refuses"))
    for p in sorted(set(gr) - set(want)):
        out.append(Mismatch(f"grad_unreachable[{p}]", "not declared (argv: reached)",
                            "declared", p,
                            f"a freeze argv does not justify hides a live head from G-LIVE: "
                            f"{gr[p]}"))
    params = list(model.named_parameters())
    for p in sorted(decl):
        live = [n for n, t in params if _under(n, p) and t.requires_grad]
        if live:
            out.append(Mismatch(f"grad_unreachable[{p}]", "requires_grad False",
                                f"{len(live)} trainable tensor(s)", p,
                                f"declared frozen but trainable again: {live[:3]}"))
    # the map-only fine-tune declares everything OUTSIDE its modules frozen; a frozen parameter INSIDE them is
    # still undeclared (a map-only module frozen too trains nothing -- the flag's red arm)
    _mo = getattr(model, _MAP_ONLY_ATTR, None)
    _mo_mods = tuple((_mo or {}).get("modules") or ()) if isinstance(_mo, dict) else ()
    _r9 = getattr(model, _R9_CALIB_ATTR, None)
    _r9_mods = tuple((_r9 or {}).get("modules") or ()) if isinstance(_r9, dict) else ()
    _rl = getattr(model, _R10RL_ATTR, None)
    _rl_mods = tuple((_rl or {}).get("modules") or ()) if isinstance(_rl, dict) else ()
    stray = [n for n, t in params if not t.requires_grad and not any(_under(n, p) for p in decl)
             and not (_mo_mods and not any(_under(n, m) for m in _mo_mods))
             and not (_r9_mods and not any(_under(n, m) for m in _r9_mods))
             and not (_rl_mods and not any(_under(n, m) for m in _rl_mods))]
    if stray:
        out.append(Mismatch("frozen parameters", "declared (grad-unreachable / frozen-external)",
                            f"{len(stray)} undeclared", "model.named_parameters()",
                            f"a freeze nobody declared hides a dead group from G-LIVE: "
                            f"{stray[:4]}"))
    return out


def probe_grad_unreachable(model, backward: Callable[[], Any]) -> list[Mismatch]:
    """MEASURE the declaration: re-open every declared grad-unreachable tensor, run
    ``backward()`` (the caller's forward + loss + ``.backward()``), and require that NONE of them
    received a gradient -- ``p.grad is None``: never in the graph. ``[]`` == every declaration
    is TRUE on this batch.

    ⛔ A freeze alone cannot prove a module is unreachable -- it makes the question
    unanswerable, since no gradient can arrive at a frozen tensor. This re-opens it for ONE
    backward. A present-but-zero gradient is a module IN the graph (wired, currently zero) and
    is reported: "unreachable" must mean no loss reaches it at all.
    ⛔ A POSITIVE CONTROL: some parameter outside the declared subtrees must receive a non-zero
    gradient, or the closure never ran a real backward and the probe read nothing.
    Restores ``requires_grad=False`` and ``.grad = None`` on every tensor it re-opened, and
    clears every gradient before and after (``zero_grad(set_to_none=True)``).
    """
    decl = declared_grad_unreachable(model)
    params = list(model.named_parameters())
    touched = [(n, t) for n, t in params if any(_under(n, p) for p in decl)]
    model.zero_grad(set_to_none=True)
    for _, t in touched:
        t.requires_grad_(True)
    try:
        backward()
        out: list[Mismatch] = []
        for p in sorted(decl):
            hit = [n for n, t in touched if _under(n, p) and t.grad is not None]
            if hit:
                out.append(Mismatch(f"grad_unreachable[{p}]", "no gradient (declared unreachable)",
                                    f"a gradient on {len(hit)} tensor(s)", p,
                                    f"the declaration is FALSE on this batch -- a loss reaches "
                                    f"{hit[:3]}: {decl[p]}"))
        reached = [n for n, t in params if not any(_under(n, p) for p in decl)
                   and t.grad is not None and bool((t.grad != 0).any())]
        if not reached:
            out.append(Mismatch("grad_unreachable probe", "a backward that reached the model",
                                "no non-zero gradient anywhere", "probe",
                                "the closure computed no gradient -- a probe that read nothing "
                                "certifies nothing"))
        return out
    finally:
        for _, t in touched:
            t.grad = None
            t.requires_grad_(False)
        model.zero_grad(set_to_none=True)
