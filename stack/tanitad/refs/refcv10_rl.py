"""R10-RL WP-A1 -- the TRAINABLE LIST of the gen / rank split (list part only; the loss, KL, advantage and halt state are later packages).

The model (``refc.py``, ``DecoderConfig.r10_rl_split``, flag ``--r10-rl-split``, default OFF) carries the decoder's last layer twice:

* ``gen``  -- the ORIGINAL names: ``layers.L``, ``adaln.L``, the ``L``-th ``r8_mod`` slot and ``cascade.control_heads.L``. It emits the plan. THIS is what R10-RL trains.
* ``rank`` -- the deep copy under ``rl_rank.*`` (frozen at the warm start). It emits the confidence (``cascade.conf_heads.L``) and the per-candidate query the
  ranking and the scorer heads read (``_r8_last_q``), and it is the last layer of the classifier pass.

``L`` is the last decoder layer (3 on A1X-C, which has 4 layers; 1 on the tiny CPU rig). Everything else -- trunk, BEV, agents, tactical heads, layers 0 to L-1,
``time_mlp``, ``conf_heads``, ``r8_sel``, the scorer heads -- stays frozen. ``time_mlp`` is NOT in the list although the design text names it "through
``adaln.3``": it also feeds the input of layers 0..L-1 and so the rank copy; training it would move the ranking. (``adaln.L`` takes its output as an INPUT.)

DESIGN_R10RL sec. 3, "how the gate sees it": the optimiser must hold EXACTLY these tensors; the zero-gradient gate lists only what the optimiser holds, so a frozen
tensor is invisible to it -- :func:`check_trainable` compares the SET of trainable names with the literal list instead (G-DVB entry, WP-C).
"""
from __future__ import annotations

#: the name templates of the gen copy, relative to the model (``RefCV3Model``); ``{L}`` = the last decoder layer index
GEN_PREFIX_TEMPLATES = (
    "core.decoder.layers.{L}.",
    "core.decoder.adaln.{L}.",
    "core.decoder.r8_mod.proj.{L}.",
    "core.decoder.cascade.control_heads.{L}.",
)
#: the rank copy lives under this prefix (``layer``, ``adaln``, ``r8_proj``)
RANK_PREFIX = "core.decoder.rl_rank."


class RlSplitError(ValueError):
    pass


def _decoder(model):
    core = getattr(model, "core", model)
    return core.decoder


def last_layer_index(model) -> int:
    return len(_decoder(model).layers) - 1


def is_split(model) -> bool:
    return getattr(_decoder(model), "rl_rank", None) is not None


def _require_split(model) -> int:
    if not is_split(model):
        raise RlSplitError("[r10-rl] the model is not split (--r10-rl-split off): there is no gen / rank to list")
    return last_layer_index(model)


def gen_tensor_names(model) -> tuple:
    """EXACTLY the gen tensors (parameters, by state_dict name), sorted. Raises on an unsplit model or when a template matches nothing
    (a template that matches no tensor would silently shrink the list)."""
    last = _require_split(model)
    names = [n for n, _ in model.named_parameters()]
    out: list = []
    for tpl in GEN_PREFIX_TEMPLATES:
        pre = tpl.format(L=last)
        hit = [n for n in names if n.startswith(pre)]
        if tpl.startswith("core.decoder.adaln") and _decoder(model).adaln is None:
            continue
        if tpl.startswith("core.decoder.r8_mod") and _decoder(model).r8_mod is None:
            continue
        if not hit:
            raise RlSplitError(f"[r10-rl] gen template {pre!r} matches no parameter of the built model")
        out += hit
    return tuple(sorted(set(out)))


def rank_tensor_names(model) -> tuple:
    _require_split(model)
    return tuple(sorted(n for n, _ in model.named_parameters() if n.startswith(RANK_PREFIX)))


def freeze_all_but_gen(model) -> tuple:
    """``requires_grad`` True on exactly the gen tensors, False on every other parameter; returns the gen names."""
    gen = gen_tensor_names(model)
    gs = set(gen)
    for n, p in model.named_parameters():
        p.requires_grad_(n in gs)
    return gen


def trainable_names(model) -> tuple:
    return tuple(sorted(n for n, p in model.named_parameters() if p.requires_grad))


def optimizer_names(model, optimizer) -> tuple:
    """The names of the parameters an optimiser holds (by identity), sorted."""
    held = {id(p) for g in optimizer.param_groups for p in g["params"]}
    return tuple(sorted(n for n, p in model.named_parameters() if id(p) in held))


def check_trainable(names, model, literal=None) -> list:
    """Compare a set of trainable names (the optimiser's, or ``trainable_names(model)``) with the literal gen list.
    Returns the mismatch lines ([] = identical). ``literal=None`` -> :func:`gen_tensor_names` of the built model; pass the pinned tuple to compare against a
    LITERAL. A list missing one gen tensor, or a trainable tensor outside it, is a mismatch."""
    want = set(gen_tensor_names(model) if literal is None else literal)
    got = set(names)
    out = []
    for n in sorted(want - got):
        out.append(f"gen tensor NOT trainable: {n}")
    for n in sorted(got - want):
        out.append(f"trainable tensor outside the gen list: {n}")
    return out
