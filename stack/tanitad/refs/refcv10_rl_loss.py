"""R10-RL WP-A2 -- the TRAINING LOSS of the R10-RL pilot: REINFORCE over the 2-step chains + beta x KL to A1X-C.  Nothing here trains anything.

    loss = w_rl x RL  +  KL_BETA x KL            (DESIGN_R10RL sec. 5.5; NO imitation term, and the optimiser has weight decay 0)

* **RL** -- REINFORCE, ``gamma 0.8`` over the 2 deployed chain steps (:func:`tanitad.rl.ddv2_rl.discount_weights`: weights ``[0.8, 1.0]``, the final
  step weighs 1), on the existing proposed advantage (:func:`tanitad.rl.ddv2_refcv10.proposed_advantage`: centred, NOT divided by the std, negatives
  cut to 0, the human-plan BAR and the PER-TERM rule against A1X-C's own plan admit positives, ``-1`` where NC, DAC or TTC fails) and the existing exact
  chain log-probability (:func:`tanitad.rl.ddv2_refcv10.chain_logprob`).  The reward is PDMS of the labeller's five terms.
* **KL** -- exact 2-D Gaussian KL of the policy MEAN's slot-mean to A1X-C's, ``0.5 x sum_axis((delta / sigma)^2)`` per step, MEAN over the 2 steps (SPEC_RL_A1 sec. 3, as the code computes; the word "summed" in LITERALS_DECIDED_MM row 6 is SUPERSEDED by the code, seal B1),
  UNIFORM mean over ALL candidates the fan holds (149 on A1X-C), then mean over the clips (LITERALS_DECIDED_MM row 6; LITERALS_PROPOSAL sec. 6).  Both
  policies share sigma (the dose), so ``control_norm`` cancels.  The step inputs ``x_in_k`` come from the REFERENCE chain (the frozen gen copy, zero
  exploration), so at the start ``cur == ref`` bit for bit: KL is exactly 0.0 and so is its gradient (DESIGN sec. 7: why A1X-C is an exact control).
* What trains is the ``gen`` copy only (:mod:`tanitad.refs.refcv10_rl`); the ``rank`` copy is frozen and nothing in this loss reads the confidence.

Evidence class: MEASURED by ``stack/tests/test_refcv10_rl_loss.py`` on the tiny refcv8-type CPU rig; NOT measured on the real A1X-C checkpoint.
Tier: T0 machinery (training loss).
"""
from __future__ import annotations

import contextlib
import math

import torch
from torch import Tensor

from tanitad.rl import ddv2_refcv10 as V
from tanitad.rl import ddv2_rl as D

__all__ = ["KL_BETA", "GAMMA", "N_STEPS", "RlLossError", "GenReference", "chain_cols", "rewards_from_terms", "rl_term", "reference_chain",
           "kl_to_reference", "r10rl_loss"]

#: the KL weight (DESIGN sec. 5.5, the A1 spec; LITERALS_DECIDED_MM row 6) -- a NAMED constant, not a default buried in a signature
KL_BETA = 0.04
#: the discount over the chain steps (DESIGN sec. 5.5); the released DDv2 value (``ddv2_rl.DDV2.gamma``)
GAMMA = 0.8
#: the deployed 2-label ladder (DESIGN sec. 4): a chain of any other length is refused, not silently re-weighted
N_STEPS = 2


class RlLossError(ValueError):
    pass


def _finite(name: str, t: Tensor) -> None:
    if not torch.is_tensor(t):
        raise RlLossError(f"[r10-rl-loss] {name} is not a tensor")
    if not bool(torch.isfinite(t).all()):
        raise RlLossError(f"[r10-rl-loss] {name} has non-finite values ({int((~torch.isfinite(t)).sum())} of {t.numel()})")


class GenReference:
    """A frozen copy of the ``gen`` tensors at A1X-C (the warm start).  ``swapped(model)`` puts them into the model for the duration of a
    ``with`` block (in place, under no_grad) and restores the live values after: the reference chain is the SAME code path as the live one."""

    def __init__(self, model):
        from tanitad.refs import refcv10_rl as RL
        self.names = RL.gen_tensor_names(model)
        params = dict(model.named_parameters())
        self.snap = {n: params[n].detach().clone() for n in self.names}

    @contextlib.contextmanager
    def swapped(self, model):
        params = dict(model.named_parameters())
        live = {n: params[n].detach().clone() for n in self.names}
        with torch.no_grad():
            for n in self.names:
                params[n].copy_(self.snap[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n in self.names:
                    params[n].copy_(live[n])


def chain_cols(cand_idx: Tensor, g: int) -> Tensor:
    """``cand_idx [B, K]`` (candidates picked per clip) -> chain columns ``[B, K*G]``, k-major: chain ``k*G + j`` is sample j of candidate k.
    The layout :func:`rl_term` and :func:`r10rl_loss` assume for ``reward [B, K, G]``."""
    if cand_idx.dim() != 2:
        raise RlLossError(f"cand_idx must be [B, K], got {tuple(cand_idx.shape)}")
    return cand_idx.to(torch.long).repeat_interleave(int(g), dim=1)


def rewards_from_terms(terms: Tensor) -> Tensor:
    """PDMS = NC x DAC x (5 TTC + 5 EP + 2 C) / 12 over the last axis ``(nc, dac, ttc, c, ep)``: the labeller's terms, no new scoring code."""
    return V.pdms_from_terms(terms)


def rl_term(logp: Tensor, advantage_kg: Tensor, gamma: float = GAMMA) -> dict:
    """REINFORCE: ``logp [B, M, T]`` (grad), ``advantage_kg [B, K, G]`` with ``M = K*G`` k-major.  The released arithmetic
    (:func:`ddv2_rl.rl_loss_per_row`: mean over the NON-ZERO-advantage samples of each clip, then over the steps), then the mean over clips.
    A clip with no admitted and no vetoed sample contributes exactly 0."""
    if logp.dim() != 3 or logp.shape[2] != N_STEPS:
        raise RlLossError(f"logp must be [B, M, {N_STEPS}] (the deployed 2-label chain), got {tuple(logp.shape)}")
    b, k, g = advantage_kg.shape
    if logp.shape[:2] != (b, k * g):
        raise RlLossError(f"logp {tuple(logp.shape)} does not match advantage [B={b}, K={k}, G={g}] (M must be K*G)")
    disc = D.discount_weights(N_STEPS, float(gamma), device=logp.device, dtype=logp.dtype)
    out = D.rl_loss_per_row(logp, advantage_kg.reshape(b, k * g).to(logp.dtype), disc)
    return {"rl": out["rl_loss_b"].mean(), "rl_b": out["rl_loss_b"], "n_nonzero_per_row": out["n_nonzero_per_row"], "discount": disc}


@torch.no_grad()
def reference_chain(decoder, inputs: V.SamplerInputsV10, model=None, ref: GenReference | None = None) -> V.ChainRecord:
    """The reference chain over ALL candidates at zero exploration, under A1X-C's gen weights: ``ref=None`` means the live weights ARE the
    reference (the step-0 identity); otherwise ``ref.swapped(model)`` is used.  Its ``x_in`` / ``mean`` are the KL's reference."""
    lay = V.Layout.full_of(inputs)
    if ref is None:
        return V.run_chain(decoder, inputs, lay, None)
    if model is None:
        raise RlLossError("reference_chain: a GenReference needs the model to swap into")
    with ref.swapped(model):
        return V.run_chain(decoder, inputs, lay, None)


def kl_to_reference(decoder, inputs: V.SamplerInputsV10, ref_rec: V.ChainRecord, dose: V.Dose) -> dict:
    """Exact 2-D Gaussian KL(current policy || A1X-C) over EVERY candidate of the fan (grad pass on the reference chain's step inputs).
    ``ref_rec`` must be the zero-exploration chain over the FULL layout.  Returns ``kl`` (scalar), ``kl_b [B]``, ``kl_nc [B, N]``, ``n_cand``."""
    lay = V.Layout.full_of(inputs)
    n = int(inputs.bank.shape[1])
    if ref_rec.offsets_n is not None or len(ref_rec.mean) != len(ref_rec.pairs) or len(ref_rec.pairs) != N_STEPS:
        raise RlLossError("ref_rec must be the zero-exploration 2-step chain")
    if tuple(ref_rec.mean[0].shape[:2]) != (int(inputs.bank.shape[0]), n):
        raise RlLossError(f"ref_rec covers {tuple(ref_rec.mean[0].shape[:2])}, not ALL {n} candidates of the fan")
    dev = inputs.bank.device
    sig = dose.sigma_n(decoder.cfg.control_norm, ref_rec.mean[0])
    kl_nc = 0.0
    kl_steps = []
    with V.bind_state(decoder, inputs, lay) as bound:
        fn = V.make_x0_fn(decoder, inputs, bound)
        for k, (t, t_prev) in enumerate(ref_rec.pairs):
            x0_hat = fn(ref_rec.x_in[k], t)
            last = k == len(ref_rec.pairs) - 1
            mean = x0_hat if last else decoder.sched.step(x0_hat, ref_rec.x_in[k], torch.tensor(t, device=dev), torch.tensor(t_prev, device=dev))
            d = (mean - ref_rec.mean[k]).mean(dim=2)                           # [B, N, 2]: slot-mean of the mean shift, normalised units
            kl_k = 0.5 * ((d / sig) ** 2).sum(-1)                                # [B, N]: this step's KL per candidate
            kl_steps.append(kl_k.mean())
            kl_nc = kl_nc + kl_k
    # MM 2026-12-15: MEAN over the T steps, not the sum -- SPEC_RL_A1 sec. 3 (`ddv2_rl_refcv7.py:394`: kl_beta * mean_{B,M} KL_i / T per step),
    # where KL_BETA = 0.04 comes from; a sum would make the same beta pull T = 2 times harder.
    kl_nc = kl_nc / len(ref_rec.pairs)
    return {"kl": kl_nc.mean(), "kl_b": kl_nc.mean(dim=1), "kl_nc": kl_nc, "n_cand": n, "kl_steps": torch.stack(kl_steps)}


def r10rl_loss(decoder, inputs: V.SamplerInputsV10, layout: V.Layout, rec: V.ChainRecord, dose: V.Dose, *, terms: Tensor, terms_base: Tensor | None,
               reward_bar: Tensor | None, ref_rec: V.ChainRecord, w_rl: float = 1.0, beta: float = KL_BETA, gamma: float = GAMMA,
               use_bar: bool = True, use_terms: bool = True, veto: bool = True, positive: bool = True) -> dict:
    """The R10-RL training loss.  Returns the TOTAL and each term separately.

    * ``layout`` / ``rec``: the sampled chains (``layout.cols [B, K*G]`` from :func:`chain_cols`) and their roll-out record (exploration offsets drawn).
    * ``terms [B, K, G, 5]``: the labeller's (nc, dac, ttc, c, ep) per sample; ``terms_base [B, K, 5]``: A1X-C's own plan for the same candidate
      (the per-term rule); ``reward_bar [B]``: PDMS the sample must reach to be positive -- the human plan's, or A1X-C's pick on a clip whose human plan
      fails NC / DAC (LITERALS_DECIDED_MM row 9; the caller substitutes it).
    * ``ref_rec``: :func:`reference_chain` over all candidates.
    * ``w_rl`` (the RL weight; 0 switches RL off, the KL stays), ``beta`` (default :data:`KL_BETA`), ``gamma``.
    Returns ``{total, rl, kl, kl_term, rl_term, ...stats}``; ``total`` is the only tensor to backward.  There is NO imitation term."""
    for name, t in (("terms", terms), ("terms_base", terms_base), ("reward_bar", reward_bar)):
        if t is not None:
            _finite(name, t)
    if not (math.isfinite(w_rl) and w_rl >= 0.0 and math.isfinite(beta) and beta >= 0.0 and 0.0 < gamma <= 1.0):
        raise RlLossError(f"[r10-rl-loss] w_rl={w_rl} beta={beta} gamma={gamma}: need finite w_rl, beta >= 0 and 0 < gamma <= 1")
    if terms.dim() != 4 or terms.shape[-1] != 5:
        raise RlLossError(f"terms must be [B, K, G, 5], got {tuple(terms.shape)}")
    b, k, g, _ = terms.shape
    if tuple(layout.cols.shape) != (b, k * g):
        raise RlLossError(f"layout.cols {tuple(layout.cols.shape)} != [B={b}, K*G={k * g}]")
    reward = rewards_from_terms(terms)
    adv = V.proposed_advantage(reward, terms, terms_base, reward_bar, use_bar=use_bar, use_terms=use_terms, veto=veto, positive=positive)
    logp = V.chain_logprob(decoder, inputs, layout, rec, dose)
    _finite("logp", logp.detach())
    rl = rl_term(logp, adv["advantage"], gamma)
    klo = kl_to_reference(decoder, inputs, ref_rec, dose)
    rl_t, kl_t = rl["rl"], klo["kl"]
    _finite("rl", rl_t.detach())
    _finite("kl", kl_t.detach())
    total = w_rl * rl_t + beta * kl_t
    _finite("total", total.detach())
    a = adv["advantage"]
    return {"total": total, "rl": rl_t, "rl_term": w_rl * rl_t, "kl": kl_t, "kl_term": beta * kl_t, "kl_b": klo["kl_b"], "n_cand": klo["n_cand"],
            "w_rl": float(w_rl), "beta": float(beta), "gamma": float(gamma),
            "reward_mean": float(reward.mean()), "frac_admitted": adv["frac_admitted"], "frac_admitted_bar": adv["frac_admitted_bar"],
            "frac_admitted_terms": adv["frac_admitted_terms"], "frac_veto": adv["frac_veto"], "frac_nonzero": adv["frac_nonzero"],
            "frac_positive": adv["frac_positive"], "n_nonzero_per_row": rl["n_nonzero_per_row"], "advantage": a.detach(), "reward": reward.detach(),
            # a loss whose only signal is the veto is a VETO-ONLY arm (D-RL-FANSAFE-2): log it as such, never as a null
            "veto_only": bool((a < 0).any()) and not bool((a > 0).any())}
