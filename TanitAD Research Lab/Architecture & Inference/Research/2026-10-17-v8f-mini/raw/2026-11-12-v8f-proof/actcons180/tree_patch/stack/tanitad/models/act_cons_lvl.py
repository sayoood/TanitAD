"""ACTCONS level dispatch (`--act-cons-level {1, 2}`; card PREREG_V8F_PROOF_ADD180 section 2): the ADD157 action-consistency term at level 2 (UNCHANGED: every level-2 call
delegates to :mod:`tanitad.models.act_cons_rh`, so level 2 = the ADD157 / ADD179 trainer bit for bit) or its LEVEL-1 PROBE FORM (new, level 1).

A TRAINING-ONLY term, as ADD157: no module, no parameter, no state-dict key and no config field is added; nothing runs at inference; the probe is a plain tensor loaded from a file.

The level-1 form. For each valid (sample, start frame s in {0, 2, 4}) -- the SAME valid set as level 2 (:func:`act_cons_rh.valid_mask`: a label lead 0..60 m at frame s, a real frame, ego speed
>= 2 x max) -- the LEVEL-1 predictor is rolled ``L1_K`` = 10 steps (2.0 s at 0.2 s) from the DETACHED level-1 state ``wm.z1(adapter tokens)[:, s]`` with ``HJEPAStack.rollout(1, ..)`` at context 1
(the context of card ADD155's A4 read), twice: under the scaled logged level-1 actions of transitions s .. s+9 (no gradient: the reference) and under the same actions with ONE offset d [m/s^2] per
sample on the acceleration channel (gradient). A FROZEN linear level-1 probe g1(z) = w . z + b (fitted on level-1 states; ``meta.level`` == 1) reads the gap at level-1 steps 6 (T = 1.2 s) and
10 (T = 2.0 s); term = mean over the valid (sample, start) pairs and the two times of | g1(z_off) - g1(z_ref) + 0.5 d T^2 | (probe units). The gradient reaches the level-1 predictor
(``stack.predictors[0]``) and the level-1 action embedding (``stack.act_embed``) only; every other parameter, the level-2 predictor and the macro encoders included, receives exactly 0.0."""
from __future__ import annotations

import torch
from torch import Tensor

from tanitad.models import act_cons_rh as ACR
from tanitad.models import v8f_mini as M

LEVELS = (1, 2)
LEVEL_DEFAULT = 2                           # = the ADD157 / ADD179 term
L1_K = ACR.L1_SPAN                          # 10 level-1 steps (2.0 s at 0.2 s)
L1_STEP_S = 0.2
#: (1-based level-1 step, horizon T [s]) the level-1 probe reads: the same two horizons as level 2
T_READS_L1 = ((6, 1.2), (10, 2.0))


def check_buildable(cfg, model, level: int) -> list:
    """Level 2: exactly :func:`act_cons_rh.check_buildable`. Level 1: a world model, level-1 action width 2, a window the rollout fits, no level-1 predictor dropout."""
    if level == 2:
        return ACR.check_buildable(cfg, model)
    if level != 1:
        return [f"act_cons_level {level!r} is not one of {LEVELS}"]
    wm = getattr(model, "wm", None)
    if wm is None:
        return ["act_cons level 1 needs the world model (--wm a / b): the term rolls its level-1 predictor"]
    st = wm.stack
    bad = []
    if int(st.cfg[0].action_dim) != 2:
        bad.append(f"act_cons level 1 needs the level-1 action width 2 (acc, yaw), built {st.cfg[0].action_dim}")
    if not ACR.valid_starts(cfg.hmax):
        bad.append(f"act_cons level 1 needs a window of at least {ACR.L1_SPAN + 1} frames (hmax {cfg.hmax})")
    pd = float(getattr(st.cfg[0], "pred_dropout", 0.0) or 0.0)
    if pd != 0.0:
        bad.append(f"act_cons level 1 needs a level-1 predictor without dropout (pred_dropout {pd}): the two rollouts would use different masks")
    if not list(st.act_embed.parameters()):
        bad.append("act_cons level 1: the level-1 action embedding has no parameter (act_embed_dim None); the declared reach set would be the predictor alone")
    return bad


def check_probe_level(probe: dict, level: int) -> list:
    """A level-1 probe (``meta.level`` == 1) only at level 1; at level 2 a probe without a level key (ADD157 / ADD179 files) or with level 2. A probe fitted on one level's states read on another
    level's states reads nothing: refused."""
    pl = (probe.get("meta") or {}).get("level")
    if level == 1 and pl != 1:
        return [f"act_cons level 1 needs a level-1 probe (meta.level 1), the loaded probe declares level {pl!r}"]
    if level == 2 and pl not in (None, 2):
        return [f"act_cons level 2 needs a level-2 probe, the loaded probe declares level {pl!r}"]
    return []


def build_record(w: float, max_off: float, cfg, model, probe: dict, level: int) -> dict:
    """Level 2: exactly :func:`act_cons_rh.build_record`. Level 1: what the level-1 term was BUILT as (the G-DVB 'built' side; ``info["act_cons"]``)."""
    if level == 2:
        return ACR.build_record(w, max_off, cfg, model, probe)
    return {"w_act_cons": float(w), "act_cons_max": float(max_off), "level": 1, "l1_k": L1_K, "l1_span": ACR.L1_SPAN, "context": ACR.CONTEXT,
            "starts": ACR.valid_starts(cfg.hmax), "reads": [list(r) for r in T_READS_L1], "speed_bound_mps": float(max_off) * ACR.SPEED_MULT, "gap_range_m": [ACR.GAP_LO_M, ACR.GAP_HI_M],
            "acc_scale": float(M.WM_ACC_SCALE), "act_cons_probe": probe["path"], "act_cons_probe_sha256": probe["sha256"], "probe_width": int(probe["w"].shape[0]),
            "probe_base_sha256": probe["meta"].get("base_sha256"), "probe_level": (probe["meta"] or {}).get("level"),
            "probe_meta": {k: v for k, v in probe["meta"].items() if k != "clips"}, "start_state_detached": True, "probe_is_parameter": False}


def check_record(rec: dict, cfg, level: int) -> list:
    """The declared level against the BUILT record. Level 2: the ADD157 trainer's own condition and message, verbatim. Level 1: level 1, k 10, the start set, a level-1 probe."""
    if level == 2:
        if rec.get("starts") != ACR.valid_starts(cfg.hmax) or not rec.get("starts") or rec.get("l2_k") != ACR.L2_K or rec.get("level") != 2:
            return [f"act_cons: built level {rec.get('level')} k {rec.get('l2_k')} from starts {rec.get('starts')}, expected level 2 k {ACR.L2_K} from {ACR.valid_starts(cfg.hmax)}"]
        return []
    if rec.get("starts") != ACR.valid_starts(cfg.hmax) or not rec.get("starts") or rec.get("l1_k") != L1_K or rec.get("level") != 1 or rec.get("probe_level") != 1:
        return [f"act_cons: built level {rec.get('level')} k {rec.get('l1_k')} probe level {rec.get('probe_level')} from starts {rec.get('starts')}, "
                f"declared level 1 k {L1_K} probe level 1 from {ACR.valid_starts(cfg.hmax)}"]
    return []


def reach_groups(model, level: int) -> dict:
    """The parameters the term must reach (G-LIVE), by name. Level 2: the ADD157 set; level 1: the level-1 predictor and the level-1 action embedding."""
    st = model.wm.stack
    if level == 2:
        return {"predictor_L2": [p for p in st.predictors[1].parameters()], "macro_L2": [p for p in st.macro_encoders[0].parameters()], "act_embed": [p for p in st.act_embed.parameters()]}
    return {"predictor_L1": [p for p in st.predictors[0].parameters()], "act_embed": [p for p in st.act_embed.parameters()]}


def act_cons_term_l1(model, adapt: Tensor, batch: dict, d: Tensor, max_off: float, probe: dict) -> dict:
    """The level-1 term on one batch (same arguments and returns as :func:`act_cons_rh.act_cons_term`). ``term`` exactly 0.0 with NO graph when nothing is valid. Float32, autocast off."""
    wm = model.wm
    st = wm.stack
    dev = adapt.device
    with torch.autocast(device_type=dev.type, enabled=False):
        starts = ACR.valid_starts(adapt.shape[1])
        valid = ACR.valid_mask(batch, starts, max_off).to(dev)                          # [B, S]: the level-2 term's valid set
        rows = valid.any(1)
        n_valid = valid.sum().to(torch.float32)
        if not bool(rows.any()):
            z0 = torch.zeros((), dtype=torch.float32, device=dev)
            return {"term": z0, "n_valid": n_valid, "n_rows": z0.clone()}
        with torch.no_grad():
            z1 = wm.z1(adapt.detach()[rows].float()).float()                            # [Br, F, D]: no gradient into the adapter / projection
            z1s = torch.stack([z1[:, s] for s in starts], 0)                              # [S, Br, D]: the level-1 START states, no gradient
        a_all = wm.scale_actions(batch["act"].to(dev)[rows].float())                     # [Br, F, 2] the WM's action units
        a_sub = torch.stack([a_all[:, s:s + ACR.L1_SPAN] for s in starts], 0)          # [S, Br, 10, 2]: transitions s .. s+9
        dr = d.to(dev).float()[rows]
        off = torch.stack([dr / float(M.WM_ACC_SCALE), torch.zeros_like(dr)], -1)       # [Br, 2]: d / WM_ACC_SCALE on the acceleration channel, yaw unchanged
        S, Br = a_sub.shape[:2]
        flat = lambda x: x.reshape(S * Br, *x.shape[2:])                                 # noqa: E731
        with torch.no_grad():
            ref = st.rollout(1, flat(z1s), flat(a_sub), context=ACR.CONTEXT)                                  # [S*Br, 10, D] reference
        rolled = st.rollout(1, flat(z1s), flat(a_sub + off[None, :, None, :]), context=ACR.CONTEXT)          # with gradient (act_embed inside rollout at level 1)
        w = probe["w"].to(dev)
        vr = valid[rows].T.float().reshape(S * Br)
        dd = dr[None, :].expand(S, Br).reshape(S * Br)
        tot = rolled.new_zeros(())
        for k, T in T_READS_L1:
            g_ref = ref[:, k - 1] @ w + probe["b"]
            g_off = rolled[:, k - 1] @ w + probe["b"]
            resid = g_off - g_ref + 0.5 * dd * (T ** 2)
            tot = tot + (resid.abs() * vr).sum()
        term = tot / (len(T_READS_L1) * n_valid.clamp_min(1.0))
    return {"term": term, "n_valid": n_valid, "n_rows": rows.sum().to(torch.float32)}


def act_cons_term(model, adapt: Tensor, batch: dict, d: Tensor, max_off: float, probe: dict, level: int) -> dict:
    if level == 2:
        return ACR.act_cons_term(model, adapt, batch, d, max_off, probe)
    if level != 1:
        raise ValueError(f"act_cons_level {level!r} is not one of {LEVELS}")
    return act_cons_term_l1(model, adapt, batch, d, max_off, probe)


def apply_act_cons(T: dict, model, out: dict, batch: dict, w: float, d: Tensor, max_off: float, probe: dict, level: int) -> dict:
    """THE one place the term enters the loss (the loop and the G-LIVE probe both call it). Level 2: :func:`act_cons_rh.apply_act_cons`, unchanged. Level 1: adds ``w * term`` to ``T["total"]``,
    logs ``act_cons`` / ``act_cons_n``, and raises ``ZZACT-CONS-NOT-APPLIEDZZ`` when valid pairs exist but the total did not change object or the term carries no graph."""
    if level == 2:
        return ACR.apply_act_cons(T, model, out, batch, w, d, max_off, probe)
    r = act_cons_term(model, out["adapt"], batch, d, max_off, probe, level)
    before = T["total"]
    T["total"] = before + w * r["term"]                                              # <- the level-1 line the mutation test deletes
    T["act_cons"], T["act_cons_n"] = r["term"].detach(), r["n_valid"].detach()
    if float(r["n_valid"]) > 0.0 and (T["total"] is before or not r["term"].requires_grad):
        raise RuntimeError(f"ZZACT-CONS-NOT-APPLIEDZZ: --w-act-cons {w} level {level} with {float(r['n_valid'])} valid pairs but the term did not reach the total with a graph")
    return r
