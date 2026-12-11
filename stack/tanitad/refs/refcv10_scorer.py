"""refcv10 L2b / R10-SCR -- the joint ONLINE per-term PDM scorer inside the refc model (REFCV10_PLAN sec. 3 L2, REFe P6's form).

What it is (and the ONE thing it changes)
-----------------------------------------
* `PdmTermHeads`: per-candidate POINTWISE heads for the five NAVSIM v1.1 PDM terms (NC, DAC, TTC, C, EP) on
  [q_k | phi_k | 8 geometry features], q_k = the emitting pass's per-candidate decoder query (`decoder._r8_last_q`, NOT
  detached: the PDM loss reaches the decoder query, the BEV / agent tokens it attends to and the trunk -- REFe P2/P6's
  un-detached scorer context). The fan geometry itself is DETACHED (the loss shapes the scorer's view of a candidate,
  never the candidate's coordinates through the geometry features).
* labels: the pinned NAVSIM v1.1 PDM scorer on the model's OWN current fan, lag 0 (`refcv10_labeller.py`).
* loss: sum over the five terms of BCE-with-logits, a POINTWISE loss (never a rank loss: SCORER-FT T/P, MEASURED
  -0.90 / -2.55 safety-adverse). DDC is an auxiliary in the plan and is not trained here (stated, not silent).
* selection (INFERENCE ONLY, `model.eval()`): argmax over the survivors of log( NC*DAC*(5 TTC + 5 EP + 2 C)/12 ) with the
  heads' sigmoids -- the `navsim_v1` aggregator. Training-mode `sel_score_v3` is unchanged, so every other loss term of
  A1X-C reads exactly what it read.

Inference inputs: vision + nav + measured ego motion ONLY (q, phi and the fan are the model's own tensors); the labels are
privileged and exist only at label time. No goal input and no situation-classifier output is added.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from tanitad.refs import refcv8_conditioning as r8c

Tensor = torch.Tensor

#: the heads' output order == the label order of `refcv10_labeller.TERMS`
TERMS = ("nc", "dac", "ttc", "c", "ep")
#: NAVSIM v1.1 PDMS = NC * DAC * (5 TTC + 5 EP + 2 C) / 12 (the multiplicative NC/DAC; EP, TTC, C weighted 5/5/2)
AGG_W = {"ttc": 5.0, "ep": 5.0, "c": 2.0}
AGG_DEN = 12.0
LOG_EPS = 1e-6

SCHEMA = "tanitad.refcv10_scorer/1"

#: EVAL-ONLY rank-key choice (R10-SCR attribution read, MM 2026-12-10; selector-fix read, PREREG_R10SCR_SELFIX sec. 2).
#: `heads` (the DEFAULT, env unset) = the heads' aggregate; `blended` = A1X-C's rank key, with `r10_sel_score` still exported;
#: `veto` = `blended` with every candidate whose NC or DAC head says "fail" (sigmoid < VETO_P) set to -inf (fallback: a row with no
#: survivor keeps the unvetoed `blended`); `ep_geom` = the heads' aggregate with the EP head replaced by the candidate's own path length
#: over the fan's maximum. Any other value RAISES (no silent fallback). Training is unaffected in every mode (it always ranks by `blended`).
EVAL_RANK_ENV = "TANITAD_R10_EVAL_RANK"
EVAL_RANKS = ("heads", "blended", "veto", "ep_geom")
#: G (`veto`): the BCE decision boundary, fixed by convention, NOT tuned (PREREG_R10SCR_SELFIX sec. 2).
VETO_P = 0.5
#: P (`ep_geom`): NAVSIM's `progress_distance_threshold` (metres): if the fan's longest path is below it, EP_geom = 1 for the whole row.
#: TODO(pod-side quote): the value 5.0 is NOT verified from this repo (no navsim source here; PREREG sec. 2 says the kit quotes it file:line
#: from the pod's navsim `PDMScorerConfig`). The kit's pod preflight prints the pod's value and refuses on a mismatch with this constant.
EP_GEOM_FLOOR_M = 5.0
#: optional eval-time counters (veto / fallback / floor rates for the read's beside items): when this env var names a file, the process
#: writes its counters there at exit. Unset = nothing is written. Never read by the model.
SELFIX_STATS_ENV = "TANITAD_R10_SELFIX_STATS"


def eval_rank_mode() -> str:
    """The active eval rank mode, read from the environment at CALL time. Unset -> `heads`; an unknown (or empty) value raises."""
    v = os.environ.get(EVAL_RANK_ENV)
    if v is None:
        return "heads"
    if v not in EVAL_RANKS:
        raise ValueError(f"[r10] {EVAL_RANK_ENV}={v!r} is not one of {EVAL_RANKS} (no silent fallback)")
    return v


@dataclasses.dataclass(frozen=True, slots=True)
class R10Config:
    """The lever's declared configuration. FROZEN + slots: an undeclared attribute raises (G-HYG). Every field is stamped
    in config.json[r10_scorer] and read back by G-DVB against the BUILT module."""
    enabled: bool = False
    hidden: int = 256
    w: float = 1.0
    seed: int = 0
    backend: str = "pdm"
    n_terms: int = 5


class PdmTermHeads(nn.Module):
    """[q | phi | geometry] -> five term logits. Default (non-zero) init: a zero-init last layer would make step 0's gradient to
    q exactly zero, which is the zero-grad trap this programme has paid for five times."""

    def __init__(self, d_q: int, d_phi: int = r8c.PHI_DIMS, hidden: int = 256):
        super().__init__()
        self.d_q, self.d_phi, self.hidden = int(d_q), int(d_phi), int(hidden)
        self.mlp = nn.Sequential(nn.Linear(self.d_q + self.d_phi + 8, self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, len(TERMS)))

    def forward(self, q: Tensor, phi: Tensor, paths: Tensor) -> Tensor:
        geo = r8c.SubScoreHeads.geometry(paths.detach())          # the fan is NOT shaped through the scorer's geometry input
        x = torch.cat([q.to(torch.float32), phi.to(torch.float32), geo], -1)
        return self.mlp(x)                                         # [B, N, 5] logits


def aggregate(prob: Tensor) -> Tensor:
    """prob [..., 5] in TERMS order -> expected PDMS [...] (the navsim_v1 combination)."""
    nc, dac, ttc, c, ep = (prob[..., i] for i in range(5))
    return nc * dac * (AGG_W["ttc"] * ttc + AGG_W["ep"] * ep + AGG_W["c"] * c) / AGG_DEN


def selection_score(logits: Tensor) -> Tensor:
    """logits [B, N, 5] -> log expected PDMS [B, N] (monotone in the aggregate; the rank key at inference)."""
    return torch.log(aggregate(torch.sigmoid(logits.to(torch.float32))) + LOG_EPS)


def scorer_bce(logits: Tensor, labels: Tensor, row_mask: Tensor) -> tuple[Tensor, dict]:
    """Pointwise BCE per term. labels [B, N, 5] in [0, 1]; row_mask [B] (1 = the sample's whole fan was labelled).
    Returns (loss, per-term BCE telemetry). A batch with no labelled row returns an EXACT 0.0 that is still attached to the
    logits (`logits.sum() * 0`), so the backward is defined and the gradient is exactly zero -- the labeller-OFF control."""
    m = row_mask.to(torch.float32)
    n_cand = logits.shape[1]
    denom = m.sum().clamp_min(1.0) * n_cand
    bce = F.binary_cross_entropy_with_logits(logits.to(torch.float32), labels.to(torch.float32), reduction="none")  # [B,N,5]
    per_term = (bce * m[:, None, None]).sum((0, 1)) / denom                                                       # [5]
    if float(m.sum()) == 0.0:
        return logits.sum() * 0.0, {f"r10_bce_{t}": per_term[i].detach() for i, t in enumerate(TERMS)}
    return per_term.sum(), {f"r10_bce_{t}": per_term[i].detach() for i, t in enumerate(TERMS)}


def pick_quality(logits: Tensor, labels: Tensor, row_mask: Tensor, keep: Tensor | None = None) -> dict:
    """Telemetry on the labelled rows: the TRUE PDMS (from the labels) of the scorer's pick vs the mean and the oracle best
    -- the in-run read of 'does the scorer rank'. `keep` [B, N] bool = the survivors (reach & ceiling & emit)."""
    with torch.no_grad():
        m = row_mask.to(torch.bool)
        if not bool(m.any()):
            return {}
        true = aggregate(labels.to(torch.float32))[m]
        s = selection_score(logits)[m]
        if keep is not None:
            k = keep[m]
            dead = ~k.any(1)
            k = k | dead[:, None]
            s = s.masked_fill(~k, float("-inf"))
            true_k = true.masked_fill(~k, float("-inf"))
            best = true_k.max(1).values
        else:
            best = true.max(1).values
        pick = true[torch.arange(true.shape[0]), s.argmax(1)]
        return {"r10_pick_pdms": pick.mean(), "r10_oracle_pdms": best.mean(), "r10_mean_pdms": true.mean()}


# ------------------------------------------------------------------------------------------------------------------ #
# attach / config                                                                                                    #
# ------------------------------------------------------------------------------------------------------------------ #
def config_from_args(args) -> R10Config:
    on = bool(getattr(args, "online_pdm_scorer", False))
    return R10Config(enabled=on, hidden=int(getattr(args, "r10_scorer_hidden", 256) or 256),
                     w=float(getattr(args, "w_r10_scorer", 0.0) or 0.0),
                     seed=int(getattr(args, "seed", 0) or 0),
                     backend=str(getattr(args, "r10_label_backend", "pdm") or "pdm"))


def decoder_of(model):
    core = getattr(model, "core", model)
    return getattr(core, "decoder", None)


def attach(model, args, *, d_q: int | None = None) -> R10Config:
    """Build the heads on `model.core.decoder.r10_scr` iff `--online-pdm-scorer`. MUST be called BEFORE `build_optimizer`
    (the heads' parameters have to be in the optimiser) and before any resume. OFF: nothing is built, nothing is touched --
    the state_dict, the optimiser and every forward are bit-identical to the A1X-C build."""
    cfg = config_from_args(args)
    if not cfg.enabled:
        return cfg
    dec = decoder_of(model)
    if dec is None or getattr(dec, "r8_cfg", None) is None:
        raise SystemExit("[r10] --online-pdm-scorer needs --refcv8: the scorer reads the emitting pass's per-candidate query "
                         "(`decoder._r8_last_q`, set only when refcv8 is built)")
    if getattr(dec, "r10_scr", None) is not None:
        raise SystemExit("[r10] the PDM scorer is already attached to this decoder")
    d = int(d_q if d_q is not None else getattr(dec, "d", None) or dec.conf_head.in_features)
    # a dedicated init stream so building the heads does not consume (or depend on) the global RNG
    gen_state = torch.get_rng_state()
    torch.manual_seed(int(cfg.seed) + 1_010_010)
    try:
        dec.r10_scr = PdmTermHeads(d, hidden=cfg.hidden)
    finally:
        torch.set_rng_state(gen_state)
    dec.r10_cfg = cfg
    p = next(dec.parameters())
    dec.r10_scr.to(device=p.device)
    return cfg


def declared_stamp(model, args) -> dict:
    """config.json[r10_scorer]: what the launch declares AND what was built (G-DVB compares the two)."""
    cfg = config_from_args(args)
    dec = decoder_of(model)
    m = getattr(dec, "r10_scr", None)
    return {"schema": SCHEMA, "declared": dataclasses.asdict(cfg), "built": m is not None,
            "n_params": 0 if m is None else int(sum(p.numel() for p in m.parameters())),
            "terms": list(TERMS), "aggregator": "navsim_v1: NC*DAC*(5*TTC+5*EP+2*C)/12",
            "q_detached": False, "fan_geometry_detached": True, "ddc": "not trained (auxiliary only in the plan)",
            "selection": "eval-mode argmax over survivors of log expected PDMS; training sel_score_v3 unchanged",
            "eval_rank": eval_rank_mode(), "eval_rank_env": EVAL_RANK_ENV}


def selection_override(out: dict, blended: Tensor, training: bool) -> Tensor:
    """Called by RefCV3Model.forward right before `e9_rank`: exports `r10_sel_score` whenever the heads ran, and in EVAL mode
    returns it as the rank key unless `TANITAD_R10_EVAL_RANK=blended`, which returns `blended` UNCHANGED (A1X-C's key) while still
    exporting `r10_sel_score`; `veto` / `ep_geom` return the selector-fix keys below. In training (or without the heads) returns `blended` UNCHANGED, the same object."""
    mode = eval_rank_mode()                      # validated on EVERY call: a bad value is loud, never a silent default
    lg = out.get("r10_term_logits")
    if lg is None:
        return blended
    sc = selection_score(lg)
    out["r10_sel_score"] = sc.detach()
    if training:
        return blended
    # EVAL only: 0 = heads, 1 = blended (a tensor, so every consumer of `out` can handle it). `blended` mode returns the SAME object.
    out["r10_eval_rank"] = torch.tensor(EVAL_RANKS.index(mode), dtype=torch.int8, device=lg.device)
    if mode == "blended":
        return blended
    if mode == "veto":
        return _veto_key(out, blended, lg)
    if mode == "ep_geom":
        return _ep_geom_key(out, blended, lg)
    return sc.to(blended.dtype)


# ------------------------------------------------------------------------------------------------------------------ #
# the two selector-fix rank keys (EVAL ONLY; PREREG_R10SCR_SELFIX sec. 2). No parameter is tuned on any data.              #
# ------------------------------------------------------------------------------------------------------------------ #
_STATS: dict = {"calls": 0, "rows": 0, "cands": 0, "veto_cands": 0, "veto_rows_any": 0, "fallback_rows": 0, "floor_rows": 0}


def _bump(**kw) -> None:
    for k, v in kw.items():
        _STATS[k] += int(v)
    _STATS["calls"] += 1


def _dump_stats() -> None:
    p = os.environ.get(SELFIX_STATS_ENV)
    if p and _STATS["calls"]:
        import json
        with open(p, "w", encoding="utf-8", newline=chr(10)) as fh:
            json.dump({"schema": SCHEMA + "/selfix_stats", "env_rank": os.environ.get(EVAL_RANK_ENV), **_STATS}, fh, indent=1)


if os.environ.get(SELFIX_STATS_ENV):
    import atexit
    atexit.register(_dump_stats)


def veto_pass(lg: Tensor) -> Tensor:
    """[B, N] bool: the candidate survives the safety veto (sigmoid(NC) >= VETO_P AND sigmoid(DAC) >= VETO_P; TERMS order = nc, dac, ...)."""
    p = torch.sigmoid(lg.to(torch.float32))
    return (p[..., TERMS.index("nc")] >= VETO_P) & (p[..., TERMS.index("dac")] >= VETO_P)


def _veto_key(out: dict, blended: Tensor, lg: Tensor) -> Tensor:
    """G: `blended`, with vetoed candidates at -inf. A row with NO candidate surviving BOTH the veto and `e9_rank`'s own survivor mask ranks by
    `blended` UNVETOED (never an all -inf row). The survivor set S is read from `e9_rank` itself (lazy import: the SAME function the forward calls
    next, on the same `out`) applied to the UNVETOED key; the returned key is `blended` on S & pass only, so `e9_rank`'s own masks and dead-row rules
    see a key whose finite set already lies inside S (the choice is the argmax of `blended` over S & pass, exactly)."""
    from tanitad.refs.refc_v3 import e9_rank
    ok_c = veto_pass(lg).to(blended.device)
    rank_unv, _ = e9_rank(blended, out)
    surv = torch.isfinite(rank_unv)                                 # S: what e9_rank lets win on the unvetoed key
    keep = surv & ok_c
    row_ok = keep.any(dim=1)                                        # False -> fallback to the unvetoed `blended`
    key = torch.where(row_ok[:, None], blended.masked_fill(~keep, float("-inf")), blended)
    out["r10_veto_n"] = (~ok_c).sum(dim=1).detach()
    out["r10_veto_fallback"] = (~row_ok).detach()
    _bump(rows=blended.shape[0], cands=blended.numel(), veto_cands=int((~ok_c).sum()), veto_rows_any=int((~ok_c).any(dim=1).sum()),
          fallback_rows=int((~row_ok).sum()))
    return key.to(blended.dtype)


def ep_geom(fan: Tensor, floor_m: float | None = None) -> tuple[Tensor, Tensor]:
    """EP_geom [B, N] = L(c) / max_c' L(c'); L = the candidate's own path length (sum of segment lengths from the origin over its poses, the same
    `_path_len` the heads' own geometry feature uses); the max is over the scene's FULL fan. A row whose max L is below `floor_m`
    (default EP_GEOM_FLOOR_M) gets EP_geom = 1 for every candidate (NAVSIM's own convention). Returns (EP_geom, floor_row [B] bool)."""
    fl = EP_GEOM_FLOOR_M if floor_m is None else float(floor_m)
    L = r8c._path_len(fan.detach().to(torch.float32))               # [B, N]
    mx = L.max(dim=1, keepdim=True).values
    floor = (mx < fl)[:, 0]
    ep = torch.where(floor[:, None], torch.ones_like(L), L / mx.clamp_min(1e-9))
    return ep, floor


def _ep_geom_key(out: dict, blended: Tensor, lg: Tensor) -> Tensor:
    """P: the heads' aggregate `log(NC*DAC*(5 TTC + 5 EP_geom + 2 C)/12 + 1e-6)` with the EP head's sigmoid REPLACED by EP_geom. The fan is
    `out["anchor_traj"]` [B, N, S, 2] (set at refc.py `"anchor_traj": x`, the tensor the heads' own geometry reads, and read back as `fan` at
    refc_v3.py `fan = out["anchor_traj"]` right before this call); candidate poses are in the ego frame, so the origin is (0, 0)."""
    fan = out.get("anchor_traj")
    if fan is None:
        raise ValueError("[r10] TANITAD_R10_EVAL_RANK=ep_geom needs out['anchor_traj'] (the candidate fan); it is absent (no silent fallback)")
    ep, floor = ep_geom(fan)
    p = torch.sigmoid(lg.to(torch.float32)).clone()
    p[..., TERMS.index("ep")] = ep.to(p.dtype).to(p.device)
    out["r10_ep_geom"] = ep.detach()
    out["r10_ep_floor"] = floor.detach()
    _bump(rows=blended.shape[0], cands=blended.numel(), floor_rows=int(floor.sum()))
    return torch.log(aggregate(p) + LOG_EPS).to(blended.dtype)


def meta_for_batch(batch: dict, resolver) -> list[dict]:
    """One meta dict per row: {log_name, token, path}. `resolver(sid) -> dict`; an unresolvable row is REFUSED."""
    sids = [int(x) for x in batch["episode_id"].reshape(-1).tolist()]
    return [resolver(s) for s in sids]


def scorer_loss(model, out: dict, batch: dict, labeller, resolver) -> tuple[Tensor, dict]:
    """The R10-SCR loss term (UNWEIGHTED); the trainer multiplies by `--r10-scorer-w`. Training forward only."""
    import numpy as np
    lg = out.get("r10_term_logits")
    if lg is None:
        raise SystemExit("[r10] the PDM scorer is built but the forward emitted no `r10_term_logits` (decoder hook not reached)")
    fan = out["anchor_traj"].detach()
    if fan.shape[:2] != lg.shape[:2]:
        raise SystemExit(f"[r10] fan {tuple(fan.shape)} and scorer logits {tuple(lg.shape)} disagree on [B, N]")
    metas = meta_for_batch(batch, resolver)
    knots = fan.to(torch.float64).cpu().numpy()
    labels, mask, info = labeller.label(metas, knots)
    lab = torch.as_tensor(labels, device=lg.device)
    msk = torch.as_tensor(mask, device=lg.device)
    loss, tele = scorer_bce(lg, lab, msk)
    keep = None
    if "reach_keep" in out:
        keep = out["reach_keep"].to(torch.bool)
        if out.get("r8_emit_keep") is not None:
            keep = keep & out["r8_emit_keep"].to(torch.bool)
    tele.update(pick_quality(lg.detach(), lab, msk, keep))
    st = labeller.take_stats(reset=True)
    tele.update(r10_n_labelled=float(st["n_labelled"]), r10_n_failed=float(st["n_failed"]), r10_n_no_parts=float(st["n_no_parts"]),
                r10_label_stall_s=float(st["stall_s"]), r10_label_cpu_s=float(st["cpu_s"]),
                r10_label_latency_s=float(info["latency_s"]))
    tele["r10_scorer"] = loss.detach()
    return loss, tele


# ------------------------------------------------------------------------------------------------------------------ #
# G-DVB: every new argv lever against the BUILT module (SPEC_REFCV7 sec. 2; "a new flag without a G-DVB entry is refused") #
# ------------------------------------------------------------------------------------------------------------------ #
def _register_dvb() -> None:
    from tanitad.train import declared_vs_built as dvb

    def _c_switch(m, a):
        want = bool(dvb._a(a, "online_pdm_scorer", False))
        dec = decoder_of(m)
        built = getattr(dec, "r10_scr", None) is not None
        out = dvb._eq("online_pdm_scorer", want, built, "core.decoder.r10_scr is not None")
        if want and built:
            cfg = getattr(dec, "r10_cfg", None)
            out += dvb._eq("online_pdm_scorer", True, bool(getattr(cfg, "enabled", False)), "core.decoder.r10_cfg.enabled")
            out += dvb._eq("online_pdm_scorer", len(TERMS), int(dec.r10_scr.mlp[-1].out_features),
                           "core.decoder.r10_scr.mlp[-1].out_features (NC, DAC, TTC, C, EP)")
        return out

    def _c_hidden(m, a):
        dec = decoder_of(m)
        want = bool(dvb._a(a, "online_pdm_scorer", False))
        if not want:
            return dvb._eq("r10_scorer_hidden", False, getattr(dec, "r10_scr", None) is not None, "no heads without the switch")
        return dvb._eq("r10_scorer_hidden", int(dvb._a(a, "r10_scorer_hidden", 256)), int(dec.r10_scr.hidden),
                       "core.decoder.r10_scr.hidden")

    def _c_w(m, a):
        if getattr(m, "_r10_eval_build", False):
            return []                      # the eval loader builds the heads only; the labeller is a trainer object
        want_on = bool(dvb._a(a, "online_pdm_scorer", False))
        w = float(dvb._a(a, "w_r10_scorer", 0.0) or 0.0)
        built_w = float(getattr(m, "_w_r10", 0.0) or 0.0) if getattr(m, "_r10_labeller", None) is not None else 0.0
        return (dvb._eq("w_r10_scorer", want_on, w > 0.0, "the weight is positive iff the switch is on")
                + dvb._near("w_r10_scorer", w if want_on else 0.0, built_w, "model._w_r10 (the weight compute_losses_v3 multiplies)"))

    def _c_backend(m, a):
        if getattr(m, "_r10_eval_build", False):
            return []
        want_on = bool(dvb._a(a, "online_pdm_scorer", False))
        lab = getattr(m, "_r10_labeller", None)
        if not want_on:
            return dvb._eq("r10_label_backend", None, None if lab is None else lab.backend, "no labeller without the switch")
        return dvb._eq("r10_label_backend", str(dvb._a(a, "r10_label_backend", "pdm")), None if lab is None else lab.backend,
                       "model._r10_labeller.backend")

    def _c_workers(m, a):
        if getattr(m, "_r10_eval_build", False):
            return []
        want_on = bool(dvb._a(a, "online_pdm_scorer", False))
        lab = getattr(m, "_r10_labeller", None)
        if not want_on:
            return []
        return dvb._eq("r10_label_workers", int(dvb._a(a, "r10_label_workers", 8)), None if lab is None else lab.workers,
                       "model._r10_labeller.workers")

    dvb.register("online_pdm_scorer", "built", _c_switch)
    dvb.register("r10_scorer_hidden", "built", _c_hidden)
    dvb.register("w_r10_scorer", "loss", _c_w)
    dvb.register("r10_label_backend", "built", _c_backend)
    dvb.register("r10_label_workers", "built", _c_workers)
    for _d, _why in (("r10_metric_cache", "the labeller's input path; `_pin_r10` refuses the pdm backend without it and the labeller refuses a token with no "
                                           "metric cache (counted, rate-guarded); G-LIVE shows n_labelled > 0"),
                     ("r10_pdm_code_dir", "the labeller workers' import dir (REFe navsim_pdm_targets + taniteval); a missing module fails the first job loudly"),
                     ("r10_label_python", "the labeller workers' interpreter (NAVSIM v1.1 venv); v1.1 is asserted in the worker init"),
                     ("r10_label_timeout", "a wait bound in the labeller (raises on expiry)")):
        dvb.register(_d, "elsewhere", reason=_why)


_register_dvb()
