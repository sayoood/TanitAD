"""R10-RL WP-A2: the training loss (`tanitad.refs.refcv10_rl_loss`) -- REINFORCE (gamma 0.8, 2 steps) + 0.04 x KL to A1X-C, no imitation term.

CPU only, on the REAL tiny refcv8-type `RefCV3Model` with the gen / rank split ON (the rig of `test_refcv10_rl_split.py`; L = 1 here, 3 on A1X-C).  RUN AS A WHOLE FILE.
Controls are PREREG_R10RL_DRAFT sec. 8 / DESIGN sec. 10 numbers 1-8 (the ones reachable without a trainer), each with the control that proves it is not vacuous:

* zero reward, veto off -> RL gradient EXACTLY 0.0 on every gen tensor (control: a spread of rewards gives non-zero); zero reward, veto ON -> non-zero, logged veto-only;
* bar above every reward -> exactly 0.0; bar below every reward -> loss AND every gradient bit-identical to the loss without the bar; a middle bar admits a share in (0, 1);
* KL at the start (gen == reference) < 1e-6 and its gradient exactly 0 (control: a perturbed gen gives KL > 0 and a non-zero gradient), over ALL candidates of the fan;
* the full loss: every gen tensor non-zero, one trunk / one layer-(L-1) / one rank tensor exactly 0.0 WITH EVERY PARAMETER LIVE (structural, not just frozen);
* RL weight 0 for 50 updates -> parameter change exactly 0.0 (control: weight 1 moves them); a plan that leaves the road -> DAC 0, advantage -1;
* non-finite inputs are refused; the RL term equals an independent recomputation (gamma 0.8: weights [0.8, 1.0]); no imitation key, beta is the named 0.04;
* MUTATIONS (a COPY of the source is exec'd in a subprocess; the same check must go RED, the unmutated control GREEN): TTC removed from the veto; the KL term dropped;
  the plan head re-attached to the rank copy's query; an imitation term added.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SPLIT = ["--r10-rl-split"]
TRUNK_FROZEN = "core.decoder.layers.0.mlp.2.weight"            # a layer-(L-1) tensor (per-layer query detach)
RANK_FROZEN = "core.decoder.rl_rank.layer.mlp.2.weight"        # a rank tensor
CAND = [[1, 2, 3, 22]] * 3                                     # K = 4 candidates per clip, B = 3 clips
G = 4


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the rig and the checks (shared by the pytest tests and the mutation subprocess): each check returns FAILURE lines, [] = green                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _perturb(m, names, seed=5, scale=0.02):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            d = scale * torch.randn(p.shape, generator=g)
            if n in names:
                p.add_(d)


class Rig:
    """The split tiny model (eval, conditioning open), one captured forward, the 4 x 4 chains with D1 exploration and the reference chain (gen == A1X-C)."""

    def __init__(self, seed=3):
        import _refcv8_rig as R
        import _r10rl_digest as DG
        from tanitad.refs import refcv10_rl as RL
        from tanitad.refs import refcv10_rl_loss as LS
        from tanitad.rl import ddv2_refcv10 as V
        self.R, self.RL, self.LS, self.V = R, RL, LS, V
        T = R.trainer()
        self.cfg, self.m = R.build(T, True, n_alloc=8, extra_argv=SPLIT)
        DG.open_model(self.m)
        from tanitad.refs import refcv10_rl_resume as RR
        _perturb(self.m, {n for n, _ in self.m.named_parameters()}, seed=5)       # an A1X-C stand-in: every tensor off its init (the zero-init agent gate, ...)
        sd = self.m.state_dict()
        with torch.no_grad():
            for rk, sk in RR.rank_pairs(sd.keys()):                                  # the warm start: rank == gen == the perturbed weights
                sd[rk].copy_(sd[sk])
        self.bt = R.batch(self.cfg)
        self.dec = self.m.core.decoder
        with V.capture_sampler_inputs(self.dec) as recs:
            R.forward(self.cfg, self.m, self.bt)
        self.r = recs[0]
        self.gen = RL.gen_tensor_names(self.m)
        self.ref = LS.GenReference(self.m)                           # A1X-C = the model as built
        self.dose = V.DOSES[0]                                       # D1
        self.cols = LS.chain_cols(torch.tensor(CAND), G)
        self.lay = V.Layout.subset(self.cols)
        self.z = V.draw_std_normals(3, 4 * G, 2, torch.Generator().manual_seed(seed))
        self.e = V.offsets_from_std(self.z, self.dose, self.dec.cfg.control_norm)
        self.rebuild_chains()

    def rebuild_chains(self):
        """Roll the sampled chains and the reference chain under the CURRENT requires_grad configuration.  MEASURED here: the decoder's numerics differ by
        ~2e-7 between an all-live and a frozen-flag configuration even under no_grad, so a reference taken under one and a KL pass under the other
        reads KL ~1e-12 and a non-zero gradient at the start.  The trainer freezes (freeze_all_but_gen) BEFORE its first roll-out; so must a test."""
        self.rec = self.V.run_chain(self.dec, self.r, self.lay, self.e)
        self.ref_rec = self.LS.reference_chain(self.dec, self.r)     # live weights ARE the reference at the start

    def terms(self, kind="spread", seed=0):
        """[B, K, G, 5] labeller terms.  zero: every sample identical; spread: NC/DAC/TTC pass, EP and C vary; ttc0: TTC fails everywhere (reward still equal)."""
        t = torch.ones(3, 4, G, 5)
        if kind == "spread":
            g = torch.Generator().manual_seed(seed)
            t[..., 3] = 0.5 + 0.5 * torch.rand(3, 4, G, generator=g)
            t[..., 4] = 0.2 + 0.8 * torch.rand(3, 4, G, generator=g)
        elif kind == "ttc0":
            t[..., 2] = 0.0
        return t

    def base(self):
        return torch.ones(3, 4, 5)

    def loss(self, terms, bar, **kw):
        kw.setdefault("ref_rec", self.ref_rec)
        return self.LS.r10rl_loss(self.dec, self.r, self.lay, self.rec, self.dose, terms=terms, terms_base=self.base(), reward_bar=bar, **kw)

    def grads(self, out, key="total"):
        self.m.zero_grad(set_to_none=True)
        out[key].backward()
        return {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in self.m.named_parameters()}

    def live(self):
        for p in self.m.parameters():
            p.requires_grad_(True)
        self.rebuild_chains()


def _low(): return torch.full((3,), -1.0)
def _high(): return torch.full((3,), 5.0)


def check_veto_ttc() -> list:
    """A sample whose ONLY failure is TTC must get advantage -1 (the veto) and move the generator.  TTC dropped from the veto -> RED."""
    rg = Rig()
    out = rg.loss(rg.terms("ttc0"), _low(), use_bar=False, use_terms=False)
    f = []
    if out["frac_veto"] != 1.0 or not bool((out["advantage"] == -1.0).all()):
        f.append(f"a TTC-only failure did not get advantage -1 (frac_veto {out['frac_veto']})")
    gr = rg.grads(out, "rl")
    if not all(gr[n] > 0.0 for n in rg.gen):
        f.append("the veto-only arm left a gen tensor at gradient 0")
    return f


def check_kl_active() -> list:
    """With gen moved off the reference and NO RL signal (zero reward, veto off) the total's gradient must be the KL's: non-zero.  KL dropped -> RED."""
    rg = Rig()
    _perturb(rg.m, set(rg.gen), seed=9, scale=0.05)
    out = rg.loss(rg.terms("zero"), _low(), veto=False)
    f = []
    if not float(out["kl"]) > 0.0:
        f.append("KL read 0 with the gen copy moved off the reference")
    gr = rg.grads(out, "total")
    if not sum(gr[n] for n in rg.gen) > 0.0:
        f.append("the total's gradient is 0 with gen off the reference and no reward: the KL is not in the loss")
    return f


def check_frozen_zero() -> list:
    """EVERY parameter live: every gen tensor non-zero, one trunk / one layer-(L-1) / one rank tensor exactly 0.0.  Plan head on the rank query -> RED."""
    rg = Rig()
    rg.live()
    _perturb(rg.m, set(rg.gen), seed=9, scale=0.02)                  # the KL gradient flows too
    out = rg.loss(rg.terms("spread"), _low())
    gr = rg.grads(out, "total")
    trunk = next(n for n, p in rg.m.named_parameters() if n.startswith("core.encoder.") and p.dim() >= 2)
    f = [f"gen tensor with gradient 0: {n}" for n in rg.gen if not gr[n] > 0.0]
    f += [f"frozen tensor read {gr[n]!r}, not exactly 0.0: {n}" for n in (trunk, TRUNK_FROZEN, RANK_FROZEN) if gr[n] != 0.0]
    # time_mlp feeds adaln.L (a gen tensor), so with every parameter live it is reachable like the trunk is through kv; it is held frozen by requires_grad
    f += [f"a non-gen tensor has a gradient: {n}" for n, v in gr.items() if v != 0.0 and n not in set(rg.gen) and not n.startswith("core.decoder.time_mlp.")]
    return f


def check_no_imitation() -> list:
    """At the start, zero reward, veto off: the TOTAL gradient is exactly 0.0 on every tensor (RL 0, KL 0, nothing else).  An imitation term -> RED."""
    rg = Rig()
    rg.live()
    out = rg.loss(rg.terms("zero"), _low(), veto=False)
    gr = rg.grads(out, "total")
    return [f"tensor with a non-zero gradient under zero reward / zero KL: {n} ({v})" for n, v in gr.items() if v != 0.0]


CHECKS = {"veto_ttc": check_veto_ttc, "kl_active": check_kl_active, "frozen_zero": check_frozen_zero, "no_imitation": check_no_imitation}


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the mutation subprocess (same mechanism as test_refcv10_rl_split.py)                                                                          #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _install_mutant(modname: str, path: Path, old: str, new: str) -> None:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, f"{path.name}: the mutated line moved ({text.count(old)} hits): {old!r}"
    mod = type(sys)(modname)
    mod.__file__ = str(path)
    mod.__package__ = modname.rpartition(".")[0]
    sys.modules[modname] = mod
    exec(compile(text.replace(old, new), str(path), "exec"), mod.__dict__)
    setattr(sys.modules[modname.rpartition(".")[0]], modname.rpartition(".")[2], mod)


def _main(spec: dict) -> None:
    import tanitad.refs                                                      # noqa: F401  (the parent packages first)
    import tanitad.models                                                    # noqa: F401
    import tanitad.rl                                                        # noqa: F401
    for ms in spec["mutations"]:
        _install_mutant(ms["module"], STACK / ms["path"], ms["old"], ms["new"])
    print("RESULT:" + json.dumps(CHECKS[spec["check"]]()))


MUT_TTC = {"module": "tanitad.rl.ddv2_refcv10", "path": "tanitad/rl/ddv2_refcv10.py",
           "old": "return (terms[..., 0] < 1.0 - tol) | (terms[..., 1] < 1.0 - tol) | (terms[..., 2] < 1.0 - tol)",
           "new": "return (terms[..., 0] < 1.0 - tol) | (terms[..., 1] < 1.0 - tol)"}
MUT_NO_KL = {"module": "tanitad.refs.refcv10_rl_loss", "path": "tanitad/refs/refcv10_rl_loss.py",
             "old": "total = w_rl * rl_t + beta * kl_t", "new": "total = w_rl * rl_t"}
MUT_IMITATION = {"module": "tanitad.refs.refcv10_rl_loss", "path": "tanitad/refs/refcv10_rl_loss.py",
                 "old": "total = w_rl * rl_t + beta * kl_t", "new": "total = w_rl * rl_t + beta * kl_t + 0.1 * (-logp.mean())"}
MUT_RANK = {"module": "tanitad.refs.refc", "path": "tanitad/refs/refc.py",
            "old": "du_i = self.cascade.control_heads[i](q).reshape(", "new": "du_i = self.cascade.control_heads[i](_q_rank).reshape("}


def _run(check: str, mutations: list) -> list:
    _pp = [str(STACK), str(STACK / "scripts"), str(STACK / "tests")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(_pp))
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps({"check": check, "mutations": mutations})],
                       capture_output=True, text=True, env=env, timeout=900, encoding="utf-8", errors="replace")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT:")]
    assert lines, f"the mutation runner printed no RESULT (rc {p.returncode}):\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][len("RESULT:"):])


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# fixture                                                                                                                                      #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rig():
    return Rig()


@pytest.fixture()
def fresh(rig):
    """A deep copy of the split model's weights restored after the test (the rig's decoder object stays the same, so captured inputs stay valid)."""
    saved = {n: p.detach().clone() for n, p in rig.m.named_parameters()}
    for p in rig.m.parameters():
        p.requires_grad_(False)
    yield rig
    with torch.no_grad():
        for n, p in rig.m.named_parameters():
            p.copy_(saved[n])
    for p in rig.m.parameters():
        p.requires_grad_(False)


def _freeze(rg):
    rg.RL.freeze_all_but_gen(rg.m)
    rg.rebuild_chains()


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 0. constants and shape of the output                                                                                                         #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_constants_are_the_named_literals_and_the_output_has_no_imitation_term(fresh):
    LS = fresh.LS
    assert LS.KL_BETA == 0.04 and LS.GAMMA == 0.8 and LS.N_STEPS == 2
    _freeze(fresh)
    out = fresh.loss(fresh.terms("spread"), _low())
    assert not any("imit" in k or "il_" in k for k in out)
    assert out["beta"] == 0.04 and out["gamma"] == 0.8 and out["w_rl"] == 1.0
    assert float(out["total"].detach()) == float((out["rl_term"] + out["kl_term"]).detach())                  # the total is exactly the two logged terms
    assert out["n_cand"] == fresh.r.n_total == 28                                          # the KL covers EVERY candidate of the fan (149 on A1X-C)


def test_the_rl_term_equals_an_independent_recomputation_with_gamma_0_8(fresh):
    _freeze(fresh)
    terms = fresh.terms("spread", seed=4)
    bar = _low()
    out = fresh.loss(terms, bar)
    adv = out["advantage"].reshape(3, 16)                                                  # [B, M]
    disc = [0.8, 1.0]                                                                      # gamma ** (2 - i - 1), written out, not computed by the code under test
    rows = []
    for b in range(3):
        nz = (adv[b] != 0).float()
        per_step = [-(float((adv[b] * nz).sum()) * w) / max(1.0, float(nz.sum())) for w in disc]
        rows.append(sum(per_step) / 2.0)
    assert abs(float(out["rl"]) - sum(rows) / 3.0) < 1e-6
    assert float(out["rl"]) != 0.0                                                         # the recomputation is not 0 == 0


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 1-5. the zero / bar controls                                                                                                                 #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_control1_zero_reward_veto_off_gives_exactly_zero_on_every_gen_tensor_and_a_spread_of_rewards_does_not(fresh):
    _freeze(fresh)
    out = fresh.loss(fresh.terms("zero"), _low(), veto=False)
    gr = fresh.grads(out, "rl")
    assert len(fresh.gen) == 27
    assert [n for n in fresh.gen if gr[n] != 0.0] == [] and float(out["rl"]) == 0.0
    tot = fresh.grads(fresh.loss(fresh.terms("zero"), _low(), veto=False), "total")        # KL at the start is 0 too
    assert [n for n in fresh.gen if tot[n] != 0.0] == []
    ctl = fresh.grads(fresh.loss(fresh.terms("spread"), _low(), veto=False), "rl")         # the control: rewards differ -> the probe is alive
    assert [n for n in fresh.gen if not ctl[n] > 0.0] == []


def test_control2_zero_reward_veto_on_is_not_zero_and_is_logged_as_veto_only(fresh):
    _freeze(fresh)
    out = fresh.loss(fresh.terms("ttc0"), _low(), veto=True)
    assert out["veto_only"] is True and out["frac_veto"] == 1.0 and out["frac_positive"] == 0.0
    gr = fresh.grads(out, "rl")
    assert [n for n in fresh.gen if not gr[n] > 0.0] == []
    spread = fresh.loss(fresh.terms("spread"), _low())
    assert spread["veto_only"] is False


def test_control3_bar_above_every_reward_veto_off_is_exactly_zero(fresh):
    _freeze(fresh)
    terms = fresh.terms("spread", seed=1)
    out = fresh.loss(terms, _high(), veto=False)
    assert out["frac_admitted_bar"] == 0.0 and out["frac_nonzero"] == 0.0
    gr = fresh.grads(out, "rl")
    assert [n for n in fresh.gen if gr[n] != 0.0] == [] and float(out["rl"]) == 0.0
    ctl = fresh.loss(terms, _low(), veto=False)                                          # the control: the same rewards, bar below, ARE non-zero
    assert ctl["frac_nonzero"] > 0.0 and float(ctl["rl"]) != 0.0


def test_control4_bar_below_every_reward_is_bit_identical_to_the_loss_without_the_bar(fresh):
    _freeze(fresh)
    terms = fresh.terms("spread", seed=2)
    a = fresh.loss(terms, _low(), use_bar=True)
    fresh.m.zero_grad(set_to_none=True)
    a["total"].backward()
    ga = {n: p.grad.clone() for n, p in fresh.m.named_parameters() if p.grad is not None}
    fresh.m.zero_grad(set_to_none=True)
    b = fresh.loss(terms, _low(), use_bar=False)
    b["total"].backward()
    gb = {n: p.grad.clone() for n, p in fresh.m.named_parameters() if p.grad is not None}
    assert torch.equal(a["total"], b["total"]) and torch.equal(a["rl"], b["rl"]) and torch.equal(a["advantage"], b["advantage"])
    assert set(ga) == set(gb) == set(fresh.gen) and all(torch.equal(ga[n], gb[n]) for n in ga)
    assert any(float(v.abs().sum()) > 0.0 for v in ga.values())                           # not an identity of zeros


def test_control5_a_middle_bar_admits_a_share_strictly_between_zero_and_one(fresh):
    _freeze(fresh)
    terms = fresh.terms("spread", seed=3)
    rew = fresh.LS.rewards_from_terms(terms)
    mid = torch.quantile(rew.reshape(3, -1), 0.7, dim=1)                                  # admits only the top ~30 % of each clip's samples
    out = fresh.loss(terms, mid, veto=False)
    assert 0.0 < out["frac_admitted_bar"] < 1.0 and 0.0 < out["frac_admitted"] < 1.0
    lo = fresh.loss(terms, _low(), veto=False)
    assert float(lo["rl"]) != float(out["rl"])                                            # the bar changes the loss, it is not a switch


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 6-7. KL and the full loss                                                                                                                    #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_control7_kl_at_the_start_is_below_1e_6_with_gradient_exactly_zero_and_moves_when_gen_moves(fresh):
    _freeze(fresh)
    kl = fresh.LS.kl_to_reference(fresh.dec, fresh.r, fresh.ref_rec, fresh.dose)
    assert float(kl["kl"]) < 1e-6 and kl["n_cand"] == 28 and tuple(kl["kl_nc"].shape) == (3, 28)
    fresh.m.zero_grad(set_to_none=True)
    kl["kl"].backward()
    assert all((p.grad is None) or float(p.grad.abs().sum()) == 0.0 for p in fresh.m.parameters())
    _perturb(fresh.m, set(fresh.gen), seed=9, scale=0.05)                                 # the control: the same probe on a moved gen copy
    kl2 = fresh.LS.kl_to_reference(fresh.dec, fresh.r, fresh.ref_rec, fresh.dose)
    assert float(kl2["kl"]) > 1e-6
    fresh.m.zero_grad(set_to_none=True)
    kl2["kl"].backward()
    assert sum(float(p.grad.abs().sum()) for p in fresh.m.parameters() if p.grad is not None) > 0.0


def test_the_kl_is_the_MEAN_over_the_two_steps_as_in_spec_rl_a1(fresh):
    """MM 2026-12-15: KL_BETA 0.04 comes from SPEC_RL_A1, whose KL is kl_beta * mean_{B,M} KL_i / T per step (ddv2_rl_refcv7.py:394).
    The total must be the MEAN of the per-step KLs; the SUM would pull 2x harder at the same beta."""
    _freeze(fresh)
    _perturb(fresh.m, set(fresh.gen), seed=9, scale=0.05)
    kl = fresh.LS.kl_to_reference(fresh.dec, fresh.r, fresh.ref_rec, fresh.dose)
    st = kl["kl_steps"].detach()
    assert tuple(st.shape) == (fresh.LS.N_STEPS,) and float(st.min()) > 0.0
    assert abs(float(kl["kl"].detach()) - float(st.mean())) <= 1e-6 * float(st.mean())
    assert abs(float(kl["kl"].detach()) - float(st.sum())) > 0.25 * float(st.sum())     # not the sum


def test_the_reference_swap_reproduces_the_start_and_restores_the_live_weights(fresh):
    _freeze(fresh)
    _perturb(fresh.m, set(fresh.gen), seed=9, scale=0.05)
    live = {n: p.detach().clone() for n, p in fresh.m.named_parameters()}
    ref_rec = fresh.LS.reference_chain(fresh.dec, fresh.r, fresh.m, fresh.ref)
    assert all(torch.equal(live[n], p) for n, p in fresh.m.named_parameters())            # restored
    assert all(torch.equal(a, b) for a, b in zip(ref_rec.fan, fresh.ref_rec.fan))          # same fan as the un-perturbed start, bit for bit
    kl = fresh.LS.kl_to_reference(fresh.dec, fresh.r, ref_rec, fresh.dose)
    assert float(kl["kl"]) > 1e-6                                                          # and the live (moved) policy is away from it


def test_control8_the_full_loss_reaches_every_gen_tensor_and_three_frozen_tensors_read_exactly_zero_with_every_parameter_live():
    assert check_frozen_zero() == []


def test_the_veto_on_ttc_alone_moves_the_generator_in_the_unmutated_tree():
    assert check_veto_ttc() == []


def test_the_kl_gradient_is_in_the_total_in_the_unmutated_tree():
    assert check_kl_active() == []


def test_the_total_has_no_term_besides_rl_and_kl_in_the_unmutated_tree():
    assert check_no_imitation() == []


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 9. the A1X-C control: RL weight 0 for 50 updates                                                                                             #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_rl_weight_zero_for_50_updates_changes_no_parameter_and_weight_one_does(fresh):
    _freeze(fresh)
    gen = fresh.gen
    params = dict(fresh.m.named_parameters())
    p0 = {n: params[n].detach().clone() for n in gen}
    opt = torch.optim.AdamW([params[n] for n in gen], lr=5e-5, weight_decay=0.0)
    terms = fresh.terms("spread", seed=6)
    for _ in range(50):
        out = fresh.loss(terms, _low(), w_rl=0.0)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        opt.step()
    assert max(float((params[n].detach() - p0[n]).abs().max()) for n in gen) == 0.0
    assert all(torch.equal(params[n].detach(), p0[n]) for n in gen)
    for _ in range(2):                                                                     # the control: weight 1 moves them
        out = fresh.loss(terms, _low(), w_rl=1.0)
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        opt.step()
    assert max(float((params[n].detach() - p0[n]).abs().max()) for n in gen) > 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 10. a plan that leaves the road                                                                                                              #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
CORRIDOR_M = 0.1          # the tiny rig saturates a violent lateral offset at 0.24 to 75 m (MEASURED), so the corridor around A1X-C's own plan is narrow


def _road_labeller(fan, centre):
    """A test-local analytic labeller: DAC 0 when any knot is more than CORRIDOR_M off the centre line (here A1X-C's own plan for that candidate) (a stand-in for the drivable-area map; the real
    one is the PDM labeller on Thor).  [..., 8, 2] -> [..., 5] (nc, dac, ttc, c, ep)."""
    off = (fan[..., 1] - centre[..., 1]).abs().amax(dim=-1)
    t = torch.ones(*fan.shape[:-2], 5)
    t[..., 1] = (off < CORRIDOR_M).float()
    t[..., 4] = (0.5 + 0.01 * fan[..., -1, 0].clamp(0, 40)).clamp(0, 1)
    return t


def test_a_plan_known_to_leave_the_road_gets_dac_zero_and_advantage_minus_one(fresh):
    _freeze(fresh)
    V = fresh.V
    leave = torch.zeros(3, 4, G, dtype=torch.bool)
    leave[:, :, 3] = True                                                                  # sample 3 of every candidate: a violent lateral acceleration
    e = torch.zeros(3, 4, G, 2, 2)                                                         # [B, K, G, step, (lon, lat)], normalised units
    e[..., 1] = torch.where(leave[..., None], torch.tensor(8.0), torch.tensor(0.0))       # 8 normalised units = 24 m/s2 lateral at both steps (the roll-out saturates)
    e = e.reshape(3, 16, 2, 2)
    rec = V.run_chain(fresh.dec, fresh.r, fresh.lay, e)
    centre = fresh.ref_rec.fan.gather(1, fresh.cols[:, :, None, None].expand(-1, -1, 8, 2)).reshape(3, 4, G, 8, 2)
    terms = _road_labeller(rec.fan.reshape(3, 4, G, 8, 2), centre)
    assert bool((terms[..., 1][~leave] == 1.0).all()) and bool((terms[..., 1][leave] == 0.0).all())      # control: the on-road ones keep DAC 1
    out = fresh.LS.r10rl_loss(fresh.dec, fresh.r, fresh.lay, rec, fresh.dose, terms=terms, terms_base=fresh.base(), reward_bar=_low(), ref_rec=fresh.ref_rec)
    adv = out["advantage"]
    assert bool((adv[leave] == -1.0).all()) and bool((adv[~leave] >= 0.0).all())
    assert float(fresh.LS.rewards_from_terms(terms)[leave].max()) == 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 11. refusals                                                                                                                                 #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("what", ["terms_nan", "terms_inf", "bar_nan", "base_nan", "w_nan", "beta_neg", "gamma_zero"])
def test_non_finite_or_invalid_inputs_are_refused(fresh, what):
    _freeze(fresh)
    terms, base, bar, kw = fresh.terms("spread"), fresh.base(), _low(), {}
    if what == "terms_nan":
        terms[0, 0, 0, 4] = float("nan")
    elif what == "terms_inf":
        terms[1, 1, 1, 3] = float("inf")
    elif what == "bar_nan":
        bar = bar.clone()
        bar[2] = float("nan")
    elif what == "base_nan":
        base[0, 0, 0] = float("nan")
    elif what == "w_nan":
        kw["w_rl"] = float("nan")
    elif what == "beta_neg":
        kw["beta"] = -0.04
    elif what == "gamma_zero":
        kw["gamma"] = 0.0
    with pytest.raises(fresh.LS.RlLossError):
        fresh.LS.r10rl_loss(fresh.dec, fresh.r, fresh.lay, fresh.rec, fresh.dose, terms=terms, terms_base=base, reward_bar=bar, ref_rec=fresh.ref_rec, **kw)


def test_a_reference_that_does_not_cover_every_candidate_or_a_chain_of_the_wrong_length_is_refused(fresh):
    V = fresh.V
    sub = V.run_chain(fresh.dec, fresh.r, fresh.lay, None)                                 # 16 chains, not the 28 candidates
    with pytest.raises(fresh.LS.RlLossError, match="ALL"):
        fresh.LS.kl_to_reference(fresh.dec, fresh.r, sub, fresh.dose)
    with pytest.raises(fresh.LS.RlLossError, match="zero-exploration"):
        fresh.LS.kl_to_reference(fresh.dec, fresh.r, fresh.rec, fresh.dose)
    with pytest.raises(fresh.LS.RlLossError, match="2-label"):
        fresh.LS.rl_term(torch.zeros(3, 16, 3), torch.zeros(3, 4, 4))


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 12. mutations                                                                                                                                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("check,mut", [("veto_ttc", MUT_TTC), ("kl_active", MUT_NO_KL), ("frozen_zero", MUT_RANK), ("no_imitation", MUT_IMITATION)],
                         ids=["ttc_out_of_veto", "kl_dropped", "plan_head_on_rank_query", "imitation_added"])
def test_mutation_makes_the_check_go_red_and_the_unmutated_control_stays_green(check, mut):
    red = _run(check, [mut])
    assert red != [], f"the mutated tree PASSED {check}: the check cannot see this defect"
    assert _run(check, []) == []                                                           # the control: the same subprocess, no mutation


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
