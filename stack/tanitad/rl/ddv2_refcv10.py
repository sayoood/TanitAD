"""``tanitad.rl.ddv2_refcv10`` -- the sampler binding for refcv8+ / refcv10 models (A1X-C), the additive two-scalar
exploration with its exact log-probability, and the R10-RL advantage rules.  (R10-RL WP1, 2026-12-13.)

Design: ``FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10rl-design/DESIGN_R10RL.md`` sec. 4, 5.1-5.4, 10;
card draft ``PREREG_R10RL_DRAFT.md`` sec. 2, 3, 8.  Nothing here trains anything; the probe (``stack/scripts/r10rl_probe.py``)
and the later loss import it.

WHY A THIRD BINDING.  :mod:`tanitad.rl.ddv2_refcv7` drives a refcv7 residual build.  On a refcv8+ model four hops break
(design sec. 4).  This module fixes them and is the ONE place where they are fixed:

* **H1** the capture hook accepts ``cand_src`` and ``x0_offset`` (``refc.py:3741`` passes both) and replays them;
* **H2** the start state covers EVERY emitted candidate -- on A1X-C 117 base + 32 allocated = 149, not the 117 base anchors
  (``refc.py:3046-3052`` gathers ``x0_n`` by ``cand_src`` and adds ``x0_offset``);
* **H3** (the silent one) the per-forward decoder state is CLEARED at the end of every forward (``refc.py:4090-4093``) and the
  re-drive runs after it.  Everything the decode READS is captured while the forward still holds it and restored by
  :func:`bind_state` for every re-drive; a re-drive that has not been bound RAISES (:func:`make_x0_fn`).
  States a forward clears (read from ``refc.py``): ``_r8_phi`` (read by ``_decode_ctrl`` via ``r8_mod``), ``_r8_split_nb`` (the
  base/extras split index), ``_r10_goal`` (read via ``_r10_goal_apply``) -- these three are INPUTS of the decode and are
  captured/restored -- and ``_r8_last_q`` (the emitting-pass query: an OUTPUT of the decode, read by ``r8_sub`` / the R10-SCR
  heads; captured after the forward as ``inputs.last_q`` because the later forward clears it).  ``_last_layer_conf`` /
  ``_last_layer_du`` / ``_rv6_layer_*`` are rewritten by every decode and never cleared: they are outputs, not conditioning.
* **H4** (data and reward) is the probe's job (``r10rl_probe.py``), not this module's.

THE CHAIN.  The deployed chain is the 2-label ladder (``decoder.sched.infer_timesteps`` + F2's ``dd_step_pairs``), deterministic
DDIM.  Exploration is ADDITIVE: at every step the next state is ``mean + e`` where ``e`` is ONE constant (a_lon, a_lat) offset per
chain and step, broadcast over the S slots (a constant longitudinal and a constant lateral acceleration offset: the plan stays
smooth).  ``e ~ N(0, diag(sigma_n^2))`` in normalised-control units (``sigma / control_norm``).  The log-probability is the EXACT
2-D Gaussian of the slot-mean of ``(sample - mean)`` -- which IS ``e`` at roll-out time -- so it matches the sampler's own density
(DDv2's does not, SPEC A4).  At zero exploration the chain reproduces the model's own fan bit for bit (:func:`parity_report`).
The G samples of one candidate share the deployed start noise (captured, not re-drawn): the start noise is context, the
exploration is the policy, and the density covers the policy only.

Tier: T0 machinery.  Evidence class: MEASURED by ``stack/tests/test_ddv2_refcv10.py`` on a tiny random refcv8-type CPU build with
the conditioning forced open; NOT yet measured on the real A1X-C checkpoint (that is the probe's P0 on Thor).
"""
from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from tanitad.rl import ddv2_rl as D

__all__ = [
    "Ddv2V10Error", "MUTATE_ENV", "MUTATIONS", "Dose", "DOSES", "DecoderState", "SamplerInputsV10", "capture_sampler_inputs",
    "start_state", "Layout", "bind_state", "make_x0_fn", "ChainRecord", "draw_std_normals", "offsets_from_std", "run_chain",
    "chain_logprob", "gaussian2d_logprob", "slot_mean_residual", "dd_pairs", "deployed_fan", "parity_report", "TERMS", "pdms_from_terms",
    "veto_mask", "bar_rule", "terms_rule", "proposed_advantage", "group_signal", "select_candidates", "KNOT_T", "MOVES", "apply_move",
    "rank_key_masked", "rank_key_gaps",
]

MUTATE_ENV = "R10RL_BIND_MUTATE"
#: deliberate regressions (each must turn the parity test RED, silently -- they bypass the guards the way the real defect would)
MUTATIONS = ("drop_phi", "drop_split", "drop_offset", "base_only")
TERMS = ("nc", "dac", "ttc", "c", "ep")                       # == refcv10_labeller.TERMS
KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)             # the labeller's 8 knot times (refcv10_labeller module docstring)
LOG_2PI = math.log(2.0 * math.pi)


class Ddv2V10Error(D.Ddv2ConfigError):
    """A refcv10-binding contract was broken (wrong build, lost decoder state, shape)."""


def _mutation() -> str:
    m = os.environ.get(MUTATE_ENV, "")
    if m and m not in MUTATIONS:
        raise Ddv2V10Error(f"{MUTATE_ENV}={m!r} is not one of {MUTATIONS}")
    return m


# =========================================================================== #
# exploration doses (design sec. 5.2)                                          #
# =========================================================================== #
@dataclass(frozen=True)
class Dose:
    """Std of the constant control offsets, in m/s^2 (a_lon, a_lat).  Alone, sigma moves the plan at 4 s by sigma * t^2 / 2."""
    name: str
    sigma_lon: float
    sigma_lat: float

    def sigma_n(self, control_norm, like: Tensor) -> Tensor:
        """Normalised-state std ``[2]`` = sigma / control_norm (the diffusion state is the residual / control_norm)."""
        return torch.tensor([self.sigma_lon / float(control_norm[0]), self.sigma_lat / float(control_norm[1])],
                            dtype=like.dtype, device=like.device)

    def plan_shift_4s(self) -> tuple[float, float]:
        return (self.sigma_lon * 16.0 / 2.0, self.sigma_lat * 16.0 / 2.0)


#: the three levels fixed in advance (design sec. 5.2; card sec. 3)
DOSES = (Dose("D1", 0.0625, 0.025), Dose("D2", 0.125, 0.05), Dose("D3", 0.25, 0.10))


# =========================================================================== #
# capture                                                                      #
# =========================================================================== #
@dataclass
class DecoderState:
    """What the decode READS that a forward clears at its end (refc.py:4090-4093).  ``None`` is a legal value only when the
    forward itself had none (a build without refcv8 inputs)."""
    phi: Tensor | None
    split_nb: int | None
    goal: dict | None


@dataclass
class SamplerInputsV10:
    """``_sample``'s inputs VERBATIM (refc.py:2990-2999) + the per-forward decoder state + the exact start noise.

    ``x0_n`` / ``eps`` / ``t_noise`` are recorded from the ``add_noise`` call inside the sampler (no RNG replay: the base candidates draw
    from the global stream and the extras from a generator seeded off it, so replaying would have to mirror both)."""
    kv: Tensor
    cond: Tensor
    bank: Tensor
    v_ms: Tensor | None
    steps: int
    agents: Tensor | None
    agent_pad: Tensor | None
    agent_pos: Tensor | None
    bev: Tensor | None
    prior: tuple
    v: Tensor
    cand_src: Tensor | None
    x0_offset: Tensor | None
    state: DecoderState
    x0_n: Tensor
    eps: Tensor
    t_noise: int
    out: tuple | None = None
    last_q: Tensor | None = None

    @property
    def n_total(self) -> int:
        return int(self.bank.shape[1])

    @property
    def n_base(self) -> int | None:
        return self.state.split_nb


def _check_decoder(decoder) -> None:
    if getattr(decoder, "control_head", None) is None or getattr(decoder, "sched", None) is None:
        raise Ddv2V10Error("decoder has no sampler (control_head / sched is None): bind to `--sampler ddim` builds only")
    if str(getattr(decoder.cfg, "sampler_space", "control")) != "control":
        raise Ddv2V10Error("the refcv10 binding is for sampler_space='control'")
    if getattr(decoder.rv6, "f8_flat_waypoint_noise", False):
        raise Ddv2V10Error("F8 (metre waypoint state) is not the refcv8+ sampler; refusing")
    if decoder.training:
        raise Ddv2V10Error("the decoder is in train mode: F1's random-t draw would replace the deployed ladder; call .eval()")


@contextlib.contextmanager
def capture_sampler_inputs(decoder):
    """Record ``decoder._sample``'s inputs (all twelve, H1) and the decoder's per-forward state (H3) for every forward inside the
    block.  -> list of :class:`SamplerInputsV10`.  The original method and ``sched.add_noise`` are restored exactly on exit."""
    _check_decoder(decoder)
    records: list[SamplerInputsV10] = []
    orig = decoder._sample
    had_own = "_sample" in decoder.__dict__

    def hook(kv, cond, bank, v_ms, steps, agents=None, agent_pad=None, agent_pos=None, bev=None, prior=None,
             cand_src=None, x0_offset=None):
        if prior is None:
            raise Ddv2V10Error("a residual build called _sample without `prior`: the chain would roll Delta as if it were the plan")
        state = DecoderState(phi=getattr(decoder, "_r8_phi", None), split_nb=getattr(decoder, "_r8_split_nb", None),
                             goal=getattr(decoder, "_r10_goal", None))
        if cand_src is not None and state.phi is None:
            raise Ddv2V10Error("refcv8 candidates (cand_src) without the per-candidate modulation phi: the decoder would run "
                               "unconditioned (H3)")
        rec_noise: dict = {}
        sched = decoder.sched
        orig_add = sched.add_noise

        def add_noise(x0, noise, t):
            if rec_noise:
                raise Ddv2V10Error("the sampler called add_noise twice: not the deployed single-start chain")
            if int(torch.as_tensor(t).numel()) != 1:
                raise Ddv2V10Error("a per-sample noise level (F1 train path) reached the capture")
            rec_noise.update(x0=x0.detach().clone(), eps=noise.detach().clone(), t=int(t))
            return orig_add(x0, noise, t)

        sched.add_noise = add_noise
        try:
            out = orig(kv, cond, bank, v_ms, steps, agents, agent_pad, agent_pos, bev, prior=prior, cand_src=cand_src,
                       x0_offset=x0_offset)
        finally:
            del sched.add_noise
        if not rec_noise:
            raise Ddv2V10Error("the sampler never called add_noise: the start noise was not captured")
        lq = getattr(decoder, "_r8_last_q", None)
        records.append(SamplerInputsV10(
            kv=kv, cond=cond, bank=bank, v_ms=v_ms, steps=int(steps), agents=agents, agent_pad=agent_pad, agent_pos=agent_pos,
            bev=bev, prior=tuple(prior), v=prior[2], cand_src=cand_src, x0_offset=x0_offset, state=state,
            x0_n=rec_noise["x0"], eps=rec_noise["eps"], t_noise=int(rec_noise["t"]), out=out,
            last_q=None if lq is None else lq.detach().clone()))
        return out

    decoder._sample = hook
    try:
        yield records
    finally:
        if had_own:
            decoder._sample = orig                  # an outer wrapper (or a test shim) stays installed
        else:
            del decoder._sample
            assert decoder._sample.__func__ is orig.__func__


# =========================================================================== #
# the start state (H2)                                                         #
# =========================================================================== #
def start_state(decoder, batch: int, dtype, cand_src: Tensor | None, x0_offset: Tensor | None, n_total: int) -> Tensor:
    """``[B, n_total, S, 2]`` normalised anchored-Gaussian CENTRE of EVERY emitted candidate: the source anchor's control sequence
    (``anchor_control_seq`` / control_norm), gathered by ``cand_src`` and plus the X2b ``x0_offset`` -- ``_sample`` lines 3046-3052,
    then the F7 tile (3059-3066).  Must equal the captured ``x0_n`` bit for bit (test)."""
    mut = _mutation()
    seq = decoder.anchor_control_seq(batch, dtype)
    norm = seq.new_tensor(tuple(decoder.cfg.control_norm))
    x0 = seq / norm
    if cand_src is not None:
        x0 = x0.gather(1, cand_src[:, :, None, None].expand(batch, cand_src.shape[1], x0.shape[2], 2))
        if x0_offset is not None and mut != "drop_offset":
            x0 = x0 + x0_offset.to(x0.dtype)
    if mut == "base_only":                                           # H2 regression: only the base anchors
        x0 = x0[:, :int(decoder.anchors.shape[0])]
    elif x0.shape[1] != n_total:
        g, rem = divmod(n_total, x0.shape[1])
        if rem:
            raise Ddv2V10Error(f"{n_total} candidates is not a whole multiple of the {x0.shape[1]}-anchor control sequence")
        x0 = x0.repeat(1, g, 1, 1)
    return x0


# =========================================================================== #
# which candidates a chain decodes, and the state they need (H3)               #
# =========================================================================== #
@dataclass
class Layout:
    """The chains of one re-drive: ``cols [B, M]`` indexes the FULL candidate set (repeats allowed: the G samples of a candidate).
    ``full`` is the identity layout over all candidates: it keeps the captured split index (bit parity with the deployed forward).
    A subset decodes in one pass (split index None): the same function, the GEMM shapes differ (refc.py:2824-2829)."""
    cols: Tensor
    full: bool = False

    @staticmethod
    def full_of(inputs: SamplerInputsV10) -> "Layout":
        b, n = inputs.bank.shape[:2]
        return Layout(torch.arange(n, device=inputs.bank.device).unsqueeze(0).expand(b, n).contiguous(), True)

    @staticmethod
    def subset(cols: Tensor) -> "Layout":
        if cols.dim() != 2:
            raise Ddv2V10Error(f"cols must be [B, M], got {tuple(cols.shape)}")
        return Layout(cols.to(torch.long), False)


def _gather_cand(t: Tensor, cols: Tensor) -> Tensor:
    idx = cols.reshape(*cols.shape, *([1] * (t.dim() - 2))).expand(*cols.shape, *t.shape[2:])
    return t.gather(1, idx)


@dataclass
class Bound:
    """The decoder state :func:`bind_state` installed -- :func:`make_x0_fn` refuses to run unless the decoder still holds exactly it."""
    phi: Tensor | None
    split_nb: int | None
    goal: dict | None
    want_phi: bool = False                # the captured forward HAD a phi
    want_split: int | None = None         # the split index this layout must carry
    want_goal: bool = False


@contextlib.contextmanager
def bind_state(decoder, inputs: SamplerInputsV10, layout: Layout):
    """Install the captured per-forward decoder state (``_r8_phi`` sliced to the layout's chains, ``_r8_split_nb``, ``_r10_goal``)
    for the duration of a re-drive, then put back what was there (normally ``None``: a forward clears them)."""
    mut = _mutation()
    st = inputs.state
    phi = st.phi
    if phi is not None and not layout.full:
        phi = _gather_cand(phi, layout.cols)
    split = st.split_nb if layout.full else None
    if split is not None and not 0 < split < (layout.cols.shape[1]):
        split = None
    want_split = split
    if mut == "drop_phi":
        phi = None
    if mut == "drop_split":
        split = None
    bound = Bound(phi=phi, split_nb=split, goal=st.goal, want_phi=st.phi is not None, want_split=want_split,
                  want_goal=st.goal is not None)
    saved = (getattr(decoder, "_r8_phi", None), getattr(decoder, "_r8_split_nb", None), getattr(decoder, "_r10_goal", None))
    decoder._r8_phi, decoder._r8_split_nb, decoder._r10_goal = bound.phi, bound.split_nb, bound.goal
    try:
        yield bound
    finally:
        decoder._r8_phi, decoder._r8_split_nb, decoder._r10_goal = saved


def _assert_bound(decoder, inputs: SamplerInputsV10, bound: Bound) -> None:
    """H3: a re-drive without the captured state must RAISE.  The mutations bypass this on purpose (they model the silent defect)."""
    if _mutation():
        return
    if bound.want_phi and (bound.phi is None or decoder._r8_phi is not bound.phi):
        raise Ddv2V10Error("H3: the decoder's per-forward modulation phi is not the captured one (a forward cleared it; re-drive "
                           "inside bind_state): the decode would run without the tactical conditioning and raise nothing")
    if bound.split_nb != bound.want_split or getattr(decoder, "_r8_split_nb", None) != bound.want_split:
        raise Ddv2V10Error("H3: the decoder's base/extras split index is not the captured one")
    if bound.want_goal and (bound.goal is None or getattr(decoder, "_r10_goal", None) is not bound.goal):
        raise Ddv2V10Error("H3: the captured refcv10 goal feed is not the decoder's")


# =========================================================================== #
# one sampler pass, the chain, parity                                          #
# =========================================================================== #
def _norm(decoder, like: Tensor) -> Tensor:
    return like.new_tensor(tuple(decoder.cfg.control_norm))


def make_x0_fn(decoder, inputs: SamplerInputsV10, bound: Bound, *, sink: list | None = None):
    """-> ``x0_fn(x_n [B, M, S, 2], t) -> x0_hat_n``: ONE sampler pass of this decoder with the captured agents / BEV / prior, under
    the bound decoder state.  ``sink`` receives ``(conf, last_q)`` per call.  Raises if the decoder's state is not the bound one."""
    kv, cond, v, prior = inputs.kv, inputs.cond, inputs.v, inputs.prior

    def x0_fn(x_n: Tensor, t: int) -> Tensor:
        _assert_bound(decoder, inputs, bound)
        if x_n.dim() != 4 or x_n.shape[0] != kv.shape[0]:
            raise Ddv2V10Error(f"state {tuple(x_n.shape)} vs captured batch {kv.shape[0]}")
        x_path = decoder._roll_state(x_n * _norm(decoder, x_n), v, False, prior)
        tt = torch.full((x_n.shape[0],), float(t), device=x_n.device, dtype=torch.float32)
        conf, du = decoder._decode_ctrl(kv, cond, x_path, tt, inputs.agents, inputs.agent_pad, inputs.agent_pos, inputs.bev)
        if sink is not None:
            sink.append((conf, getattr(decoder, "_r8_last_q", None)))
        return x_n + du

    return x0_fn


def dd_pairs(decoder, steps: int) -> list[tuple[int, int]]:
    """The deployed ladder's (t, t_prev) pairs: ``sched.infer_timesteps`` + F2's ``dd_step_pairs`` (``_sample`` / ``native_sample``)."""
    from tanitad.models import refcv6_diffusion as _rv6
    t0 = int(decoder.cfg.sampler_infer_t)
    k = int(steps) if int(steps) > 0 else int(decoder.cfg.sampler_steps)
    ladder = decoder.sched.infer_timesteps(t0, max(k, 1))
    return _rv6.dd_step_pairs([int(x) for x in ladder], bool(decoder.rv6.f2_dd_step))


def draw_std_normals(b: int, m: int, t: int, generator: torch.Generator | None = None, device=None,
                     dtype=torch.float32) -> Tensor:
    """``[B, M, T, 2]`` standard normals: one (a_lon, a_lat) pair per chain and step."""
    return torch.randn((b, m, t, 2), generator=generator, device=device, dtype=dtype)


def offsets_from_std(z: Tensor, dose: Dose, control_norm) -> Tensor:
    """standard normals -> normalised-state offsets ``e_n = z * sigma / control_norm``."""
    return z * dose.sigma_n(control_norm, z)


@dataclass
class ChainRecord:
    """Everything the grad pass and the labeller need.  All tensors detached."""
    pairs: list
    x_in: list = field(default_factory=list)       # per step: the state the pass was run on [B, M, S, 2]
    mean: list = field(default_factory=list)       # per step: the policy mean
    sample: list = field(default_factory=list)     # per step: the sampled next state (= mean + e)
    offsets_n: Tensor | None = None                # [B, M, T, 2] or None (zero exploration)
    u_final: Tensor | None = None                  # final normalised state
    fan: Tensor | None = None                      # [B, M, S, 2] metres (ego-frame knots)


def _start(decoder, inputs: SamplerInputsV10, layout: Layout) -> Tensor:
    dev = inputs.bank.device
    x0 = start_state(decoder, inputs.bank.shape[0], inputs.bank.dtype, inputs.cand_src, inputs.x0_offset, inputs.n_total)
    eps = inputs.eps
    if x0.shape[1] != eps.shape[1]:                  # base_only mutation: the start state is narrower than the deployed noise
        eps = eps[:, :x0.shape[1]]
        cols = layout.cols.clamp_max(x0.shape[1] - 1)
    else:
        cols = layout.cols
    x0s, es = _gather_cand(x0, cols), _gather_cand(eps, cols)
    return decoder.sched.add_noise(x0s, es, torch.tensor(int(inputs.t_noise), device=dev))


@torch.no_grad()
def run_chain(decoder, inputs: SamplerInputsV10, layout: Layout, offsets_n: Tensor | None = None, *,
              sink: list | None = None) -> ChainRecord:
    """Roll the chain (no grad): the deployed ladder with ``e`` added to every step's policy mean.  ``offsets_n=None`` is the
    deployed sampler re-driven (parity); the last pass's prediction is the action, as in ``_sample``."""
    pairs = dd_pairs(decoder, inputs.steps)
    dev = inputs.bank.device
    decoder.sched.to(dev)
    rec = ChainRecord(pairs=pairs, offsets_n=offsets_n)
    if offsets_n is not None and offsets_n.shape[2] != len(pairs):
        raise Ddv2V10Error(f"offsets for {offsets_n.shape[2]} steps, the ladder has {len(pairs)}")
    with bind_state(decoder, inputs, layout) as bound:
        fn = make_x0_fn(decoder, inputs, bound, sink=sink)
        x_n = _start(decoder, inputs, layout)
        for k, (t, t_prev) in enumerate(pairs):
            x0_hat = fn(x_n, t)
            last = k == len(pairs) - 1
            mean = x0_hat if last else decoder.sched.step(x0_hat, x_n, torch.tensor(t, device=dev), torch.tensor(t_prev, device=dev))
            sample = mean if offsets_n is None else mean + offsets_n[:, :, k, :][:, :, None, :].to(mean.dtype)
            rec.x_in.append(x_n)
            rec.mean.append(mean)
            rec.sample.append(sample)
            x_n = sample
    u0 = x_n * _norm(decoder, x_n)
    rec.u_final = x_n
    rec.fan = decoder._roll_state(u0, inputs.v, False, inputs.prior)
    return rec


def slot_mean_residual(sample: Tensor, mean: Tensor) -> Tensor:
    """``[B, M, 2]``: the slot-mean of ``(sample - mean)``.  At roll-out time it IS the constant offset ``e``."""
    return (sample.detach() - mean).mean(dim=2)


def gaussian2d_logprob(d: Tensor, sigma_n: Tensor) -> Tensor:
    """Exact ``log N(d; 0, diag(sigma_n^2))`` summed over the 2 axes.  ``d [..., 2]`` -> ``[...]``."""
    return (-0.5 * (d / sigma_n) ** 2).sum(-1) - torch.log(sigma_n).sum() - LOG_2PI


def chain_logprob(decoder, inputs: SamplerInputsV10, layout: Layout, rec: ChainRecord, dose: Dose) -> Tensor:
    """Grad pass: ``logp [B, M, T]`` of the recorded samples under the CURRENT parameters.  The decoder is re-driven on the recorded
    step inputs with gradient; the sample is held fixed.  Shape matches :func:`tanitad.rl.ddv2_rl.rl_loss_per_row`."""
    dev = inputs.bank.device
    sig = dose.sigma_n(decoder.cfg.control_norm, rec.sample[0])
    out = []
    with bind_state(decoder, inputs, layout) as bound:
        fn = make_x0_fn(decoder, inputs, bound)
        for k, (t, t_prev) in enumerate(rec.pairs):
            x0_hat = fn(rec.x_in[k], t)
            last = k == len(rec.pairs) - 1
            mean = x0_hat if last else decoder.sched.step(x0_hat, rec.x_in[k], torch.tensor(t, device=dev),
                                                           torch.tensor(t_prev, device=dev))
            out.append(gaussian2d_logprob(slot_mean_residual(rec.sample[k], mean), sig))
    return torch.stack(out, dim=-1)


def deployed_fan(inputs: SamplerInputsV10) -> Tensor:
    """The fan the deployed ``_sample`` returned for this forward ``[B, n_total, S, 2]`` (the parity reference)."""
    if inputs.out is None:
        raise Ddv2V10Error("no recorded sampler output")
    return inputs.out[0]


def parity_report(decoder, inputs: SamplerInputsV10) -> dict:
    """Zero exploration over the FULL layout vs the deployed fan.  ``ok`` only if shapes agree and every element is bit-identical."""
    ref = deployed_fan(inputs)
    rec = run_chain(decoder, inputs, Layout.full_of(inputs), None)
    if tuple(rec.fan.shape) != tuple(ref.shape):
        return {"ok": False, "reason": f"shape {tuple(rec.fan.shape)} != deployed {tuple(ref.shape)}", "n_wrong": None,
                "max_abs": None, "n_candidates": int(rec.fan.shape[1]), "n_deployed": int(ref.shape[1])}
    bad = (rec.fan != ref).reshape(ref.shape[0], ref.shape[1], -1).any(-1)
    return {"ok": not bool(bad.any()), "reason": None, "n_wrong": int(bad.sum()), "n_total": int(bad.numel()),
            "max_abs": float((rec.fan - ref).abs().max()), "n_candidates": int(ref.shape[1]), "n_deployed": int(ref.shape[1])}


# =========================================================================== #
# rewards, the advantage and the two "who may be positive" rules (design 5.3-5.4)
# =========================================================================== #
def pdms_from_terms(t):
    """NAVSIM v1.1 PDMS = NC x DAC x (5 TTC + 5 EP + 2 C) / 12 over the last axis ``(nc, dac, ttc, c, ep)`` (numpy or torch)."""
    nc, dac, ttc, c, ep = (t[..., i] for i in range(5))
    return nc * dac * (5.0 * ttc + 5.0 * ep + 2.0 * c) / 12.0


def veto_mask(terms: Tensor, tol: float = 1e-6) -> Tensor:
    """True where NC, DAC or TTC fails (< 1).  The released rule vetoes NC and DAC only; a TTC failure was never pushed away."""
    return (terms[..., 0] < 1.0 - tol) | (terms[..., 1] < 1.0 - tol) | (terms[..., 2] < 1.0 - tol)


def bar_rule(reward: Tensor, reward_human: Tensor, eps: float = D.DDV2.bar_eps) -> Tensor:
    """Rule 1: may be positive only if the sample's PDMS is at least the human plan's (``reward > gt - 1e-6``, ddv2_rl.py:231).
    ``reward [B, K, G]``, ``reward_human [B]`` -> bool [B, K, G]."""
    return reward > (reward_human[:, None, None] - eps)


def terms_rule(terms: Tensor, terms_base: Tensor, eps: float = 1e-6) -> Tensor:
    """Rule 2: may be positive only if NC, DAC and TTC are each at least those of A1X-C's own plan for the same candidate.
    ``terms [B, K, G, 5]``, ``terms_base [B, K, 5]`` -> bool [B, K, G]."""
    return ((terms[..., :3] >= terms_base[:, :, None, :3] - eps)).all(-1)


def proposed_advantage(reward: Tensor, terms: Tensor, terms_base: Tensor | None = None, reward_human: Tensor | None = None, *,
                       use_bar: bool = True, use_terms: bool = True, veto: bool = True, positive: bool = True, eps: float = 1e-6) -> dict:
    """The proposed advantage over ``reward [B, K, G]`` (PDMS units): reward minus the group mean, NOT divided by the std;
    negatives set to 0; the two admission rules; ``-1`` where NC, DAC or TTC fails (``veto``).  Order as the card: centre ->
    clamp -> admission -> veto (the veto overrides).  ``adv`` is exactly 0.0 where nothing is admitted and nothing vetoed.
    ``positive=False`` (``--r10-rl-veto-only``, H-RL-VETO-1) switches the positive part off: ``adv`` is 0 or -1 and the admission rules are only logged."""
    if reward.dim() != 3:
        raise Ddv2V10Error(f"reward must be [B, K, G], got {tuple(reward.shape)}")
    b, k, g = reward.shape
    if g < 2:
        raise Ddv2V10Error(f"G={g}: a group of one has no relative signal")
    if terms.shape != (b, k, g, 5):
        raise Ddv2V10Error(f"terms must be [B, K, G, 5], got {tuple(terms.shape)}")
    allowed = torch.ones_like(reward, dtype=torch.bool)
    adm_bar = adm_terms = None
    if use_bar:
        if reward_human is None:
            raise Ddv2V10Error("use_bar needs reward_human")
        adm_bar = bar_rule(reward, reward_human, eps)
        allowed = allowed & adm_bar
    if use_terms:
        if terms_base is None:
            raise Ddv2V10Error("use_terms needs terms_base")
        adm_terms = terms_rule(terms, terms_base, eps)
        allowed = allowed & adm_terms
    centred = reward - reward.mean(dim=-1, keepdim=True)
    pos = centred.clamp(min=0)
    if not positive:
        pos = torch.zeros_like(pos)
    adv = torch.where(allowed, pos, torch.zeros_like(pos))
    fail = veto_mask(terms)
    if veto:
        adv = torch.where(fail, torch.full_like(adv, -1.0), adv)
    return {"advantage": adv, "allowed": allowed, "fail": fail, "centred": centred,
            "frac_admitted_bar": None if adm_bar is None else float(adm_bar.float().mean()),
            "frac_admitted_terms": None if adm_terms is None else float(adm_terms.float().mean()),
            "frac_admitted": float(allowed.float().mean()), "frac_veto": float((fail & veto).float().mean()),
            "frac_nonzero": float((adv != 0).float().mean()), "frac_positive": float((adv > 0).float().mean())}


def group_signal(adv: Tensor) -> Tensor:
    """bool [B, K]: the group carries any non-zero advantage (R1's unit)."""
    return (adv != 0).any(dim=-1)


# =========================================================================== #
# candidate selection (design 5.1) and the plan moves of L1                    #
# =========================================================================== #
def rank_key_masked(score: np.ndarray, keep_masks=()) -> np.ndarray:
    """The rank key with every ``keep`` mask applied (False -> -inf), as the pick is made.  ``score [N]``."""
    s = np.asarray(score, np.float64).copy()
    for k in keep_masks:
        if k is not None:
            s = np.where(np.asarray(k, bool), s, -np.inf)
    return s


def rank_key_gaps(score: np.ndarray, pick: int, n_gaps: int = 4) -> np.ndarray:
    """``score[pick] - score[j]`` for the ``n_gaps`` best OTHER candidates (descending): the L1 'rank-key gaps'.  Missing -> 0."""
    s = np.asarray(score, np.float64).copy()
    s[pick] = -np.inf
    order = np.argsort(-s, kind="stable")[:n_gaps]
    top = float(np.asarray(score, np.float64)[pick])
    out = np.zeros(n_gaps, np.float64)
    for i, j in enumerate(order):
        out[i] = top - float(score[j]) if np.isfinite(s[j]) else 0.0
    return out


def select_candidates(score: np.ndarray, rng: np.random.Generator, k_top: int = 16, k_rand: int = 4) -> np.ndarray:
    """The 20 candidates of a clip: the top ``k_top`` by the (masked) rank key, then ``k_rand`` drawn at random from the rest.
    Masked (-inf) candidates are only eligible for the random draw.  Deterministic given ``rng``.  -> int64 [k_top + k_rand]."""
    s = np.asarray(score, np.float64)
    n = s.shape[0]
    if n < k_top + k_rand:
        raise Ddv2V10Error(f"{n} candidates < {k_top + k_rand}")
    order = np.argsort(-s, kind="stable")
    top = order[:k_top]
    if not np.isfinite(s[top]).all():
        raise Ddv2V10Error("fewer than k_top candidates survive the keep masks")
    rest = order[k_top:]
    pick = rng.choice(rest, size=k_rand, replace=False)
    return np.concatenate([top, pick]).astype(np.int64)


#: the 8 small moves of the pick (card sec. 3): (axis, amplitude in metres AT 4 s)
MOVES = (("lon", 0.75), ("lon", -0.75), ("lon", 1.5), ("lon", -1.5), ("lon", 3.0), ("lon", -3.0), ("lat", 0.4), ("lat", -0.4))


def apply_move(plan: np.ndarray, move: tuple) -> np.ndarray:
    """Shift an ego-frame knot plan ``[8, 2]`` (x forward, y left) by ``A * (t / 4 s)^2`` along ``axis`` (a constant-acceleration
    profile, the same shape the exploration offsets give; the shift at the 4 s knot is exactly ``A``)."""
    axis, amp = move
    p = np.asarray(plan, np.float64).copy()
    prof = amp * (np.asarray(KNOT_T, np.float64) / 4.0) ** 2
    p[:, 0 if axis == "lon" else 1] += prof
    return p


# ---------------------------------------------------------------------------------------------------------------------
# R10-RL WP-B: the K2 statistic and the pilot's kill-switch (LITERALS_DECIDED_MM.md rows 4, 5a-5d).  Nothing above uses it.
# ---------------------------------------------------------------------------------------------------------------------
#: The sampler's box: ``x0_hat`` is clamped to [-clip_sample_range, +clip_sample_range] = [-1, 1] in NORMALISED control units
#: (``ddv2_rl.py:91-96`` declares ``clip_sample=True, clip_sample_range=1.0``; the clamp itself is ``ddv2_rl.py:196-198``).
#: A final normalised ``a_lon`` outside it is a chain that left the box the sampler is built around.
K2_BOX = D.DDV2.clip_sample_range
#: Column of ``a_lon`` in the last axis of a normalised chain state ``[..., (a_lon, a_lat)]`` (``offsets_from_std`` /
#: ``ChainRecord.offsets_n``: "one constant (a_lon, a_lat) offset").
A_LON = 0


def k2_out_of_box_share(u_final: Tensor, box: float | None = None) -> float:
    """The K2 statistic: the share of chains whose FINAL normalised ``a_lon`` exceeds ``box`` (1.0, see :data:`K2_BOX`) in
    magnitude.  ``u_final`` is ``ChainRecord.u_final`` ``[B, M, S, 2]`` (or any ``[..., S, 2]`` / ``[..., 2]``; leading dims are
    chains).  A chain counts when ANY of its S slots has ``|a_lon| > box`` (strict: exactly 1.0 is inside).  Non-finite values
    count as outside (a NaN chain must not read as healthy).  -> a float in [0, 1]; an empty input RAISES (no chains = no
    statistic, never 0.0)."""
    box = K2_BOX if box is None else float(box)
    if not isinstance(u_final, Tensor) or u_final.shape[-1] != 2:
        raise Ddv2V10Error("k2_out_of_box_share needs a tensor with a trailing (a_lon, a_lat) axis of size 2")
    a = u_final.detach()[..., A_LON]
    # [..., S, 2] (dim >= 3): the slot axis is reduced per chain; a bare [N, 2] is one chain per row
    out = (~(a.abs() <= box)).any(dim=-1) if u_final.dim() >= 3 else ~(a.abs() <= box)
    if out.numel() == 0:
        raise Ddv2V10Error("k2_out_of_box_share: no chains")
    return float(out.to(torch.float64).mean().item())


#: Literals fixed by LITERALS_DECIDED_MM.md rows 4 and 5.
K2_FLOOR = 0.02            # row 5b: max(k2, 0.02), so "3 x a zero smoke maximum" cannot switch K2 off
K3_ARM_UPDATE = 40         # row 5c
K3_FACTOR = 3.0            # row 5c
PACE_CAP_S = 8.5           # row 4: seconds per 16-clip micro-step
PACE_FIRST, PACE_LAST = 200, 1200      # row 4: micro-steps 200..1,200 (1-based, inclusive)
HALT_WINDOW = 20           # rows 5a/5b: updates


def _positive_literal(name: str, v) -> float:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise Ddv2V10Error(f"halt literal {name} is missing or not a number ({v!r}): a stop without its literal is OFF, refused")
    v = float(v)
    if not math.isfinite(v) or v <= 0.0:
        raise Ddv2V10Error(f"halt literal {name}={v!r} must be > 0: a stop whose literal is 0 is switched off, refused")
    return v


def k3_lr_ratio(history: list) -> float:
    """``S(t) / S(40)`` for ``t = len(history)``: S = the CUMULATIVE lr factor over updates 1..t (LITERALS row 17).  Each history row carries
    ``lr_factor`` (the lr multiplier its update ran at; 1.0 without a schedule).  ``S(40) <= 0`` (the zero-lr smoke) falls back to ``t / 40``.
    A row WITHOUT ``lr_factor`` is not a fallback case any more (LITERALS row 24): :func:`halt_check_r10` halts it as ``K3-NO-LR`` before this is called,
    and a direct call raises :class:`Ddv2V10Error`."""
    n = len(history)
    fac = [h.get("lr_factor") for h in history[:n]]
    if n >= K3_ARM_UPDATE and any(f is None for f in fac):
        raise Ddv2V10Error("k3_lr_ratio: a history row has no lr_factor (LITERALS row 24: K3-NO-LR); there is no t/40 fallback")
    if n < K3_ARM_UPDATE:
        return n / K3_ARM_UPDATE
    fac = [float(f) for f in fac]
    s40 = sum(fac[:K3_ARM_UPDATE])
    st = sum(fac)
    if not (math.isfinite(s40) and s40 > 0.0 and math.isfinite(st)):
        return n / K3_ARM_UPDATE
    return st / s40


def halt_check_r10(history: list, *, k1: float | None = None, k2: float | None = None, micro_step_s=None,
                   window: int = HALT_WINDOW) -> list | None:
    """The R10-RL pilot kill-switch.  ``history`` = one dict per UPDATE, oldest first (update ``t`` is ``history[t-1]``), carrying
    ``grad_norm`` (pre-clip), ``x0_out_of_box_frac_final_a_lon`` (the :func:`k2_out_of_box_share` of that update) and
    ``param_delta_norm`` (L2 distance to the start checkpoint).  ``micro_step_s`` = seconds of each 16-clip micro-step so far.

    * K1: median over the last ``window`` updates of ``grad_norm`` > ``k1``
    * K2: median over the last ``window`` updates of the K2 statistic > ``max(k2, K2_FLOOR)``
    * K3: armed at update 40 from the run's own distance: at update ``t >= 40`` halt if ``d(t) > 3 * d(40) * S(t) / S(40)``, S = the cumulative lr
      factor (``history[i]["lr_factor"]``; LITERALS row 17: the 100-update warm-up makes a fixed ``t / 40`` envelope fire on healthy coherent drift).
      A history whose rows lack ``lr_factor`` halts as ``K3-NO-LR`` (LITERALS row 24; the old t/40 fallback is gone).
    * PACE: median seconds per micro-step over micro-steps 200..1,200 > 8.5 (judged once micro-step 1,200 exists)

    ``k1`` and ``k2`` are REQUIRED and must be > 0 (and finite): missing, 0, negative, NaN or non-numeric RAISES
    :class:`Ddv2V10Error` -- the ``--halt-* default 0.0 = off`` defect of ``ddv2_rl_refcv7.py:1449-1452`` cannot arise here.
    K1/K2 are silent until ``window`` updates exist.  -> ``None`` or a list of ``{"rule", "value", "threshold", "update",
    "reason"}`` dicts, one per rule that fired."""
    import statistics
    k1 = _positive_literal("k1", k1)
    k2 = _positive_literal("k2", k2)
    if int(window) < 1:
        raise Ddv2V10Error(f"halt window {window} < 1")
    window = int(window)
    fired = []
    n = len(history)
    k2_thr = max(k2, K2_FLOOR)
    if n >= window:
        tail = history[-window:]
        m = statistics.median(float(h["grad_norm"]) for h in tail)
        if m > k1:
            fired.append({"rule": "K1", "value": m, "threshold": k1, "update": n,
                          "reason": f"K1 median{window} grad_norm {m:.4f} > {k1:g}"})
        m = statistics.median(float(h["x0_out_of_box_frac_final_a_lon"]) for h in tail)
        if m > k2_thr:
            fired.append({"rule": "K2", "value": m, "threshold": k2_thr, "update": n,
                          "reason": f"K2 median{window} x0_out_of_box_frac_final_a_lon {m:.4f} > {k2_thr:g}"})
    if n >= K3_ARM_UPDATE and any(h.get("lr_factor") is None for h in history):
        # LITERALS row 24: K3 is armed but the rows carry no lr record; a silent t/40 envelope re-opens the false halt row 17 closed
        n_miss = sum(1 for h in history if h.get("lr_factor") is None)
        fired.append({"rule": "K3-NO-LR", "value": float(n_miss), "threshold": 0.0, "update": n,
                      "reason": f"K3 is armed but {n_miss} of {n} history rows lack lr_factor: no t/{K3_ARM_UPDATE} fallback (build defect)"})
    elif n >= K3_ARM_UPDATE:
        d40 = float(history[K3_ARM_UPDATE - 1]["param_delta_norm"])
        dt = float(history[-1]["param_delta_norm"])
        ratio = k3_lr_ratio(history)
        thr = K3_FACTOR * d40 * ratio
        if not (math.isfinite(d40) and d40 > 0.0):
            # MM 2026-12-15: trained tensors that have not moved after 40 updates are the zero-gradient defect, not a healthy run; with
            # d(40) = 0 the envelope is 0 and K3 would later fire on ANY movement under a misleading reason, so halt now and say why
            fired.append({"rule": "K3-UNARMED", "value": d40, "threshold": 0.0, "update": n,
                          "reason": f"K3 cannot arm: param_delta_norm at update {K3_ARM_UPDATE} is {d40!r} (the trained tensors did not move)"})
        elif dt > thr:
            fired.append({"rule": "K3", "value": dt, "threshold": thr, "update": n,
                          "reason": f"K3 param_delta_norm {dt:.4f} > {thr:.4f} (3 x d(40)={d40:.4f} x S({n})/S(40)={ratio:.4f})"})
    if micro_step_s is not None and len(micro_step_s) >= PACE_LAST:
        m = statistics.median(float(s) for s in list(micro_step_s)[PACE_FIRST - 1:PACE_LAST])
        if m > PACE_CAP_S:
            fired.append({"rule": "PACE", "value": m, "threshold": PACE_CAP_S, "update": n,
                          "reason": f"PACE median s/micro-step over {PACE_FIRST}..{PACE_LAST} {m:.3f} > {PACE_CAP_S:g}"})
    return fired or None
