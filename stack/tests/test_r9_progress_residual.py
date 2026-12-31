"""refcv9 lever PR (joint trained progress residual), in its PR-S form (scalar-only head) -- BUILD_SPEC B1-B3, tests T1-T8
(+ the three PR-S tests).  Spec: `TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e3/
progres/BUILD_SPEC.md`; prereg: `PREREG_R9_PROGRESS_RESIDUAL.md` sec. 4 row V1-M.

THE CLASS THIS FILE EXISTS FOR (CLAUDE.md, "built, tested, unreachable from its caller"): every gradient / reach test here goes
through the TRAINER'S OWN path -- `build_parser()` -> `_pin_trainer_cfg` -> `RefCV3Model` -> `compute_losses_v3` -> `backward()`
-- never through a unit-level `r9_losses` call alone. The hop mutation (T3) re-executes the trainer from SOURCE with the single
B2b line deleted.  Run the WHOLE file (module-level state is shared), never `-k`.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import types

import pytest
import torch
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), os.path.join(os.path.dirname(_HERE), "scripts"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _refcv8_rig as R  # noqa: E402
from tanitad.refs import refcv9_prog_resume as r9res  # noqa: E402
from tanitad.refs import refcv9_progress as r9p  # noqa: E402

HZ = (5, 10, 15, 20, 30, 40, 50, 60)
_TRAINER_PY = os.path.join(os.path.dirname(_HERE), "scripts", "refc_v3_train.py")

# the hop B2b, verbatim as it stands in the trainer (T3 deletes exactly this text)
_HOP = ("        elif cfg.refcv9.joint:                  # refcv9 PR (BUILD_SPEC B2b): the joint residual reaches backward(); T3 mutates THIS line\n"
        "            loss = loss + _l9\n"
        "            extra[\"r9\"] = _l9                   # attached, ALREADY weighted (w_prog is inside `_l9`)\n")

_BASE = ["--arm", "hier", "--sampler", "ddim", "--anchor-v0-conditioned", "--anchor-control-units", "alat", "--n-anchors", "20",
         "--ego-history", "--residual-prior", "ha0_ext_pose", "--opt", "dd", "--w-u0", "0.5", "--out", "_r9pr_unused"]
_PR = ["--r9-progress-head", "--r9-prog-joint", "--r9-decision", "none", "--w-r9-prog", "1.0"]
PRS = _BASE + _PR + ["--r9-prog-scalar-only"]            # PR-S: scalar-only
PRZ = _BASE + _PR                                         # the z_tac form, lambda_z = 0 (detached)
PRZ1 = PRZ + ["--r9-prog-ztac-grad", "1.0"]               # the z_tac form, lambda_z = 1
OFF = _BASE
CALIB = _BASE + ["--r9-progress-head", "--r9-calib-stage", "--w-r9-prog", "1.0", "--w-r9-regime", "1.0"]


@pytest.fixture(scope="module")
def T():
    return R.trainer()


# ------------------------------------------------------------------------------------------------ the trainer's own path
def _real(T, argv, n=6, seed=0):
    """argv -> parser -> `_pin_trainer_cfg` -> model -> a synthetic batch of n rows (>= 6: BatchNorm over fewer rows
    standardises an identical column to exactly 0 and a zero gradient then reads as 'unreachable')."""
    args = T.build_parser().parse_args(argv)
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), args)
    torch.manual_seed(seed)
    m = T.v3.RefCV3Model(cfg)
    ac = m.core.decoder.anchor_controls
    with torch.no_grad():
        k = int(ac.shape[0])
        ac.copy_(torch.stack([torch.linspace(-2.0, 2.0, k), torch.linspace(-1.5, 1.5, k)], dim=-1).to(ac.dtype))
    m.train()
    eps = T._synth_episodes(n, cfg.core, seed=0, min_frames=80)
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=60, channels=cfg.core.encoder.in_channels)
    ds.ego_history = True
    step = max(1, len(ds) // n)
    batch = torch.utils.data.default_collate([ds[i] for i in range(0, len(ds), step)][:n])
    return args, cfg, m, batch


def _head_names(m):
    return [n for n, _ in m.named_parameters() if r9p.is_refcv9_key(n)]


def _reach(T, argv):
    """(problems, info) after the trainer's own loss and ONE backward of the trainer's own total. `problems` is the list of
    violated T2 conditions; empty = the head's every parameter has a non-zero grad, and `_l9` alone sends exactly 0 / None
    to every non-head parameter (lambda_z = 0)."""
    args, cfg, m, batch = _real(T, argv)
    losses = T.compute_losses_v3(m, batch, "cpu", mode="diffusion")
    probs = []
    non_head = [p for n, p in m.named_parameters() if not r9p.is_refcv9_key(n) and p.requires_grad]
    if "r9" not in losses:
        probs.append("the trainer attached no `r9` term (the loss never contains _l9)")
        l9_leak = 0.0
    else:
        gs = torch.autograd.grad(losses["r9"], non_head, allow_unused=True, retain_graph=True)
        l9_leak = max([float(g.abs().max()) for g in gs if g is not None] or [0.0])
        if l9_leak != 0.0 and float(getattr(cfg.refcv9, "ztac_grad", 0.0)) == 0.0:
            probs.append(f"_l9 sends a non-zero gradient ({l9_leak:.3e}) into a non-head parameter at lambda_z = 0")
    losses["loss"].backward()
    for n, p in m.named_parameters():
        if r9p.is_refcv9_key(n):
            g = p.grad
            if g is None or float(g.abs().sum()) == 0.0:
                probs.append(f"head parameter {n}: grad {'None' if g is None else '0.0'}")
    return probs, {"model": m, "losses": losses, "l9_leak": l9_leak}


# ================================================================================================ T1 OFF bit-identity
class _TipHead(nn.Module):
    """The tip's `R9ProgressHead`, VERBATIM (mirror tip 7c575187): the OFF reference the new head must equal bit for bit."""

    def __init__(self, d_lat, n_slots, hidden=128):
        super().__init__()
        self.d_lat, self.n_slots = int(d_lat), int(n_slots)
        d_in = self.d_lat + r9p.N_SCALARS
        self.norm = nn.BatchNorm1d(d_in, affine=False, momentum=None)
        self.body = nn.Sequential(nn.Linear(d_in, int(hidden)), nn.GELU())
        self.regime = nn.Linear(int(hidden), r9p.N_REGIMES)
        self.profile = nn.Linear(int(hidden), r9p.N_REGIMES * self.n_slots)
        with torch.no_grad():
            self.profile.weight.mul_(0.01)
            self.profile.bias.zero_()
            self.regime.bias.zero_()

    def forward(self, z, x):
        h = self.body(self.norm(torch.cat([x.to(z.dtype), z], dim=-1)))
        return {"regime_logits": self.regime(h), "profiles": self.profile(h).reshape(-1, r9p.N_REGIMES, self.n_slots)}


def _seeded(ctor):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261026 + r9p.R9_INIT_SEED_OFFSET)
        return ctor()


def test_T1_OFF_default_head_is_the_tips_head_BIT_FOR_BIT():
    old = _seeded(lambda: _TipHead(512, 8, 128))
    new = _seeded(lambda: r9p.R9ProgressHead(512, 8, 128))
    so, sn = old.state_dict(), new.state_dict()
    assert list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so)
    assert r9p.count_params(new) == 70299
    z, x = torch.randn(5, 512, generator=torch.Generator().manual_seed(1)), torch.randn(5, 9, generator=torch.Generator().manual_seed(2))
    old.train(), new.train()
    o0, o1 = old(z, x), new(z, x)
    assert set(o0) == set(o1) and all(torch.equal(o0[k], o1[k]) for k in o0)


def test_T1_OFF_head_forward_and_loss_are_the_tips_for_the_calibration_form():
    cfg = r9p.R9Config(enable=True, calib_stage=True)
    assert (cfg.joint, cfg.ztac_grad, cfg.scalar_only) == (False, 0.0, False)       # every new default disables its lever
    head = _seeded(lambda: r9p.R9ProgressHead(512, 8, 128))
    g = torch.Generator().manual_seed(3)
    z = torch.randn(4, 512, generator=g, requires_grad=True)
    x = torch.randn(4, 9, generator=g)
    s_p = torch.rand(4, 8, generator=g).cumsum(1)
    out = r9p.head_forward(head, cfg, z, x, s_p, None)
    assert set(out) == {"r9_regime_logits", "r9_profiles", "r9_decision", "r9_s_prior", "r9_s_target", "r9_x"}
    assert out["r9_profiles"].shape == (4, 3, 8)
    # the stop-gradient is still the TODAY path: z_tac receives nothing through the head
    out["r9_profiles"].sum().backward()
    assert z.grad is None
    t = torch.arange(1, 9, dtype=torch.float32)
    tgt = torch.stack([t * 3.0, torch.zeros_like(t)], -1)[None].repeat(4, 1, 1)
    sv = torch.ones(4, 8, dtype=torch.bool)
    tot, tele = r9p.r9_losses(cfg, out, tgt, sv, torch.full((4,), 3.0), (5, 10, 15, 20, 30, 40, 50, 60))
    assert math.isfinite(float(tot)) and tele["r9_l_regime"] > 0.0                    # the CE term IS formed off `none`


def test_T1_OFF_model_builds_no_r9_key_and_the_calibration_build_is_the_tips_key_set(T):
    _a, _c, m_off, _b = _real(T, OFF, n=2)
    assert m_off.r9_prog is None and not [k for k in m_off.state_dict() if r9p.is_refcv9_key(k)]
    _a, _c, m_cal, _b = _real(T, CALIB, n=2)
    keys = sorted(k for k in m_cal.state_dict() if r9p.is_refcv9_key(k))
    assert keys == sorted(["r9_prog.norm.running_mean", "r9_prog.norm.running_var", "r9_prog.norm.num_batches_tracked",
                           "r9_prog.body.0.weight", "r9_prog.body.0.bias", "r9_prog.regime.weight", "r9_prog.regime.bias",
                           "r9_prog.profile.weight", "r9_prog.profile.bias"])
    assert r9p.count_params(m_cal.r9_prog) == 70299 - 0 or r9p.count_params(m_cal.r9_prog) == r9p.count_params(
        r9p.R9ProgressHead(int(m_cal.cfg.d_tac), 8, 128))
    # comparator control: the joint PR-S build DOES differ (so a comparator that reads "identical" is not a dead one)
    _a, _c, m_prs, _b = _real(T, PRS, n=2)
    assert sorted(k for k in m_prs.state_dict() if r9p.is_refcv9_key(k)) != keys


def test_T1_OFF_flags_at_default_in_argv_leave_the_parser_defaults(T):
    a = T.build_parser().parse_args(OFF)
    assert (a.r9_prog_joint, a.r9_prog_ztac_grad, a.r9_prog_scalar_only) == (False, 0.0, False)
    c = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), a)
    assert c.refcv9.enable is False and (c.refcv9.joint, c.refcv9.ztac_grad, c.refcv9.scalar_only) == (False, 0.0, False)
    # and on a head-less run the trainer's loss has no r9 term at all
    _a, _c, m, batch = _real(T, OFF, n=2)
    losses = T.compute_losses_v3(m, batch, "cpu", mode="diffusion")
    assert not [k for k in losses if k.startswith("r9")]


# ================================================================================================ T2 gradient reach (the real caller)
def test_T2_PRS_every_head_param_has_a_nonzero_grad_and_L9_alone_reaches_nothing_else(T):
    probs, info = _reach(T, PRS)
    assert probs == [], probs
    assert info["l9_leak"] == 0.0                                  # the exact-0 control
    assert len(_head_names(info["model"])) == 4                    # body W/b, profile W/b; no regime head, BN has no affine
    assert float(info["losses"]["r9_l_regime"]) == 0.0             # B1a: the CE is not formed -- exactly 0.0, logged


def test_T2_z_form_lambda0_every_head_param_has_a_grad_and_L9_alone_reaches_nothing_else(T):
    probs, info = _reach(T, PRZ)
    assert probs == [], probs
    assert info["l9_leak"] == 0.0


def test_T2_z_form_lambda1_L9_alone_reaches_phi_tac_the_control_that_must_read_nonzero(T):
    args, cfg, m, batch = _real(T, PRZ1)
    assert cfg.refcv9.ztac_grad == 1.0
    losses = T.compute_losses_v3(m, batch, "cpu", mode="diffusion")
    named = [(n, p) for n, p in m.named_parameters() if not r9p.is_refcv9_key(n) and p.requires_grad]
    gs = torch.autograd.grad(losses["r9"], [p for _n, p in named], allow_unused=True)
    hot = sorted({n.split(".")[0] for (n, _p), g in zip(named, gs) if g is not None and float(g.abs().max()) > 0.0})
    assert "phi_tac" in hot, hot


# ================================================================================================ T3 mutation of the hop
def _mutant_trainer():
    """The trainer re-executed from SOURCE with the single B2b hop deleted (nothing on disk is touched)."""
    with open(_TRAINER_PY, encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    lf = src.replace("\r\n", "\n")
    assert lf.count(_HOP) == 1, "the B2b hop text is not in the trainer exactly once -- the mutation cannot be applied"
    mut = lf.replace(_HOP, "")
    mod = types.ModuleType("refc_v3_train_r9pr_hopless")
    mod.__file__ = _TRAINER_PY
    sys.modules[mod.__name__] = mod
    exec(compile(mut, _TRAINER_PY, "exec"), mod.__dict__)
    del crlf
    return mod


def test_T3_MUTATION_deleting_the_B2b_hop_goes_RED_on_the_reach_check(T):
    assert _reach(T, PRS)[0] == []                                  # the real trainer: green
    Tm = _mutant_trainer()
    probs, _info = _reach(Tm, PRS)
    assert probs, "the hop-less trainer still read as reached: the reach check cannot see the B2b line"
    assert any("no `r9` term" in p or "grad None" in p for p in probs), probs


# ================================================================================================ T4 analytic identities
def test_T4a_retime_at_the_own_arc_is_the_path():
    g = torch.Generator().manual_seed(7)
    path = torch.cumsum(torch.rand(3, 8, 2, generator=g) * torch.tensor([3.0, 0.5]), dim=1)
    out = r9p.retime(path, r9p.arc_at_slots(path))
    assert float((out - path).abs().max()) <= 1e-6


def test_T4b_zeroed_profile_is_the_priors_progress_and_the_plan_equals_P():
    head = _seeded(lambda: r9p.R9ProgressHead(512, 8, 128, n_profiles=1, scalar_only=True))
    with torch.no_grad():
        head.profile.weight.zero_()
        head.profile.bias.zero_()
    cfg = r9p.R9Config(enable=True, decision="none", joint=True, scalar_only=True)
    g = torch.Generator().manual_seed(8)
    P = torch.cumsum(torch.rand(4, 8, 2, generator=g) * torch.tensor([3.0, 0.4]), dim=1)
    s_p = r9p.arc_at_slots(P)
    o = r9p.head_forward(head, cfg, None, torch.randn(4, 9, generator=g), s_p, None)
    assert torch.equal(o["r9_s_target"], r9p.monotone_progress(s_p))
    assert float((r9p.retime(P, o["r9_s_target"]) - P).abs().max()) <= 1e-6


def _exact_case(c):
    t = torch.arange(1, 9, dtype=torch.float32)
    tgt = torch.stack([t * 3.0, torch.zeros_like(t)], -1)[None].repeat(2, 1, 1)        # integer arcs: exact in fp32
    s_h = r9p.arc_at_slots(tgt)
    s_p = (s_h * 0.5 + 0.25)                                                           # dyadic: every op below is exact
    prof = (s_h - s_p + c)[:, None, :]
    cfg = r9p.R9Config(enable=True, decision="none", joint=True, w_prog=1.0)
    out = {"r9_profiles": prof, "r9_s_prior": s_p}
    return r9p.r9_losses(cfg, out, tgt, torch.ones(2, 8, dtype=torch.bool), torch.full((2,), 3.0), HZ)


def test_T4c_L_PR_is_exactly_zero_at_the_GT_and_linear_in_the_offset_not_a_switch():
    tot0, tele0 = _exact_case(0.0)
    assert float(tot0) == 0.0 and float(tele0["r9_l_prog"]) == 0.0                     # the exact-0 control
    assert float(_exact_case(0.25)[0]) == 0.25 and float(_exact_case(-0.25)[0]) == 0.25
    assert float(_exact_case(0.5)[0]) == 0.5                                           # linear: 2x offset -> 2x loss
    # a sign flip of the residual is NOT zero (so the identity discriminates): s_P - dS - s_H
    t = torch.arange(1, 9, dtype=torch.float32)
    tgt = torch.stack([t * 3.0, torch.zeros_like(t)], -1)[None].repeat(2, 1, 1)
    s_h = r9p.arc_at_slots(tgt)
    s_p = s_h * 0.5 + 0.25
    cfg = r9p.R9Config(enable=True, decision="none", joint=True)
    bad = r9p.r9_losses(cfg, {"r9_profiles": (-(s_h - s_p))[:, None, :], "r9_s_prior": s_p}, tgt,
                        torch.ones(2, 8, dtype=torch.bool), torch.full((2,), 3.0), HZ)[0]
    assert float(bad) > 0.0


# ================================================================================================ T5 lateral untouched
def _rig_model(T, kind: str | None):
    """kind: None = no head (the OFF plan); "scalar" = PR-S; "zform" = the z_tac head whose body really reads z_tac.
    The profile (and, for "zform", the body) are randomised so the head really moves the speed."""
    cfg, m = R.build(T, True, seed=0)
    if kind is None:
        return cfg, m
    cfgr = copy.deepcopy(cfg)
    cfgr.refcv9 = r9p.R9Config(enable=True, decision="none", joint=True, scalar_only=(kind == "scalar"))
    torch.manual_seed(0)
    m2 = T.v3.RefCV3Model(cfgr)
    m2._perception = R.FakeBranch(R.D_BEV)
    with torch.no_grad():
        m2.core.decoder.anchor_controls.copy_(R.grid())
        gen = torch.Generator().manual_seed(11)
        m2.r9_prog.profile.weight.copy_(torch.randn_like(m2.r9_prog.profile.weight, generator=gen) * 0.3)
        if kind == "zform":
            m2.r9_prog.body[0].weight.copy_(torch.randn_like(m2.r9_prog.body[0].weight, generator=gen) * 0.3)
    return cfgr, m2


def _dist_to_polyline(path, pts):
    import numpy as np
    V = np.vstack([[0.0, 0.0], path])
    out = []
    for p in pts:
        best = 1e18
        for a, b in zip(V[:-1], V[1:]):
            d = b - a
            tt = 0.0 if float(d @ d) == 0.0 else float(np.clip(((p - a) @ d) / (d @ d), 0.0, 1.0))
            best = min(best, float(np.linalg.norm(p - (a + tt * d))))
        # the end ray
        d = V[-1] - V[-2]
        n = float(np.linalg.norm(d))
        if n > 0:
            u = d / n
            tt = max(0.0, float((p - V[-1]) @ u))
            best = min(best, float(np.linalg.norm(p - (V[-1] + tt * u))))
        out.append(best)
    return np.array(out)


def test_T5_lateral_untouched_selection_and_geometry_unchanged_PRS(T):
    c0, m0 = _rig_model(T, None)
    c1, m1 = _rig_model(T, "scalar")
    bt = R.batch(c0, b=3, seed=1)
    ev0 = R.forward(c0, m0, bt, seed=2, train=False)
    ev1 = R.forward(c1, m1, bt, seed=2, train=False)
    assert torch.equal(ev1["traj_preretime"], ev0["traj"])                  # the selected path is the OFF plan, bit for bit
    P, O = ev1["traj"].double().numpy(), ev1["traj_preretime"].double().numpy()
    worst = max(float(_dist_to_polyline(O[i], P[i]).max()) for i in range(P.shape[0]))
    assert worst <= 1e-5
    assert not torch.equal(ev1["traj"], ev1["traj_preretime"])             # powered: the speed DID move
    # control: with PR off the plan is its own selected path (distance 0)
    assert float(_dist_to_polyline(ev0["traj"].double().numpy()[0], ev0["traj"].double().numpy()[0]).max()) == 0.0


def test_T5_MUTATION_a_perturbed_path_in_the_retime_goes_RED(T, monkeypatch):
    c1, m1 = _rig_model(T, "scalar")
    real = r9p.retime
    monkeypatch.setattr(r9p, "retime", lambda path, s: real(path + 0.2, s))          # the re-timed points leave the selected polyline
    bt = R.batch(c1, b=3, seed=1)
    ev = R.forward(c1, m1, bt, seed=2, train=False)
    P, O = ev["traj"].double().numpy(), ev["traj_preretime"].double().numpy()
    assert max(float(_dist_to_polyline(O[i], P[i]).max()) for i in range(P.shape[0])) > 1e-5


# ================================================================================================ T6 leaks (L-1..L-3)
def _eval_target(T, kind, mutate_window=None, ext=None):
    c, m = _rig_model(T, kind)
    bt = R.batch(c, b=3, seed=1)
    ph = bt["pose_hist"]
    if mutate_window is not None:
        ph = mutate_window(ph.clone())
    m.eval()
    torch.manual_seed(2)
    with torch.no_grad():
        n_past = int(ph.shape[1])
        win = ph if ext is None else torch.cat([ph, ext(ph)], dim=1)
        m.core.set_ego_window(win, n_past)
        return m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=c.core.decoder.diffusion_steps)


def _spin(ph):
    ph[:, :, 2] += 0.3 * torch.arange(ph.shape[1], dtype=ph.dtype)[None]
    return ph


def test_T6_future_poses_beyond_n_past_do_not_move_target_or_plan_and_the_observed_window_does(T):
    base = _eval_target(T, "scalar")
    fut = _eval_target(T, "scalar", ext=lambda ph: ph[:, -2:] + 100.0)          # extra frames >= n_past, wildly different
    assert torch.equal(base["r9_s_target"], fut["r9_s_target"]) and torch.equal(base["traj"], fut["traj"])
    obs = _eval_target(T, "scalar", mutate_window=_spin)                       # the OBSERVED window (yaw track): must change them
    assert not torch.equal(base["r9_s_target"], obs["r9_s_target"])


def test_T6_MUTATION_scalars_read_one_future_frame_goes_RED(T, monkeypatch):
    real = r9p.ego_t0
    monkeypatch.setattr(r9p, "ego_t0", lambda poses, n_past, dt: real(poses, int(n_past) + 1, dt))
    base = _eval_target(T, "scalar", ext=lambda ph: ph[:, -2:] + 0.0)
    fut = _eval_target(T, "scalar", ext=lambda ph: ph[:, -2:] + 100.0)
    assert not torch.equal(base["r9_s_target"], fut["r9_s_target"])


def test_T6_lon_logits_do_not_reach_the_none_decision():
    head = _seeded(lambda: r9p.R9ProgressHead(512, 8, 128, n_profiles=1, scalar_only=True))
    cfg = r9p.R9Config(enable=True, decision="none", joint=True, scalar_only=True)
    g = torch.Generator().manual_seed(5)
    x, s_p = torch.randn(3, 9, generator=g), torch.rand(3, 8, generator=g).cumsum(1)
    a = r9p.head_forward(head, cfg, None, x, s_p, torch.randn(3, 40, generator=g))
    b = r9p.head_forward(head, cfg, None, x, s_p, torch.randn(3, 40, generator=g) * 50)
    assert torch.equal(a["r9_s_target"], b["r9_s_target"]) and "r9_regime_logits" not in a


# ================================================================================================ PR-S (a) (b) (c)
def _prs_a_problems(T):
    """(a): the built head's first Linear has in_features 9; r9_s_target is bit-identical under a z_tac perturbation (PR-S)
    and CHANGES under the z_tac form (control)."""
    probs = []
    for kind, must_change in (("scalar", False), ("z", True)):
        c, m = _rig_model(T, "scalar" if kind == "scalar" else "zform")
        if kind == "scalar":
            if int(m.r9_prog.body[0].in_features) != 9:
                probs.append(f"PR-S first Linear in_features {int(m.r9_prog.body[0].in_features)} != 9")
        bt = R.batch(c, b=3, seed=1)
        outs = []
        real = r9p.head_forward

        def spy(head, cf, z, x, s_prior, lon, _o=outs):
            return real(head, cf, None if z is None else z + float(len(_o)) * 5.0, x, s_prior, lon)
        r9p.head_forward = spy
        try:
            for _ in range(2):
                m.eval()
                torch.manual_seed(2)
                with torch.no_grad():
                    ph = bt["pose_hist"]
                    m.core.set_ego_window(ph, int(ph.shape[1]))
                    outs.append(m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=c.core.decoder.diffusion_steps)["r9_s_target"])
        finally:
            r9p.head_forward = real
        changed = not torch.equal(outs[0], outs[1])
        if changed != must_change:
            probs.append(f"{kind}: r9_s_target {'changed' if changed else 'did not change'} under a z_tac perturbation")
    return probs


def test_PRS_a_no_z_tac_reaches_the_head_and_the_z_form_control_does(T):
    assert _prs_a_problems(T) == []


def test_PRS_a_MUTATION_deleting_the_scalar_only_branch_goes_RED(T, monkeypatch):
    real_init = r9p.R9ProgressHead.__init__

    def no_branch(self, d_lat, n_slots, hidden=128, n_profiles=r9p.N_REGIMES, scalar_only=False):
        real_init(self, d_lat, n_slots, hidden, n_profiles, False)          # the flag is ignored: the z_tac column is built
    monkeypatch.setattr(r9p.R9ProgressHead, "__init__", no_branch)
    assert _prs_a_problems(T), "the head with the scalar-only branch deleted still read as scalar-only"


def test_PRS_a_param_counts_are_the_declared_literals():
    assert r9p.count_params(r9p.R9ProgressHead(512, 8, 128, n_profiles=1)) == 67848                # B1a
    assert r9p.count_params(r9p.R9ProgressHead(512, 8, 128, n_profiles=1, scalar_only=True)) == 9 * 128 + 128 + 128 * 8 + 8   # 2,312
    h = r9p.R9ProgressHead(512, 8, 128, n_profiles=1, scalar_only=True)
    assert [type(m).__name__ for m in h.body] == ["Linear", "GELU"] and isinstance(h.norm, nn.BatchNorm1d) and not h.norm.affine
    assert h.regime is None and not hasattr(h, "z_proj")


def test_PRS_b_gradient_reach_under_PRS_head_grads_nonzero_and_L9_leaks_exactly_zero(T):
    probs, info = _reach(T, PRS)                                       # (b): every r9_prog.* grad non-zero; _l9 -> non-head exactly 0 / None
    assert probs == [] and info["l9_leak"] == 0.0
    head = info["model"].r9_prog
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in head.parameters())


# ================================================================================================ pin refusals
@pytest.mark.parametrize("extra, msg", [
    (["--r9-progress-head", "--w-r9-prog", "1.0", "--r9-decision", "none", "--r9-prog-scalar-only"], "--r9-prog-scalar-only without --r9-prog-joint"),
    (PRS[len(_BASE):] + ["--r9-prog-ztac-grad", "0.5"], "--r9-prog-scalar-only with --r9-prog-ztac-grad"),
    (["--r9-progress-head", "--w-r9-prog", "1.0", "--r9-decision", "none", "--r9-prog-ztac-grad", "0.5"], "without --r9-prog-joint"),
    (_PR + ["--r9-prog-ztac-grad", "1.5"], "must lie in [0, 1]"),
    (["--r9-prog-joint", "--r9-decision", "none", "--w-r9-prog", "1.0"], "without --r9-progress-head"),
    (_PR + ["--r9-calib-stage"], "with --r9-calib-stage"),
    (["--r9-progress-head", "--r9-prog-joint", "--w-r9-prog", "1.0"], "needs --r9-decision none"),
    (_PR + ["--w-r9-regime", "1.0"], "--w-r9-regime != 0"),
    (_PR + ["--r9-decel-tau", "0.5"], "--r9-decel-tau"),
])
def test_PIN_refusals_each_name_their_flag(T, extra, msg):
    args = T.build_parser().parse_args(_BASE + extra)
    with pytest.raises(SystemExit) as ei:
        r9p.pin_args(args)
    assert msg in str(ei.value)


def test_PIN_refuses_a_foreign_residual_prior_and_a_non_dd_optimiser(T):
    base = [a for a in _BASE]
    a = T.build_parser().parse_args(["--arm", "hier", "--sampler", "ddim", "--anchor-v0-conditioned", "--anchor-control-units",
                                     "alat", "--n-anchors", "20", "--ego-history", "--opt", "dd", "--w-u0", "0.5", "--out", "_x"] + _PR)
    with pytest.raises(SystemExit) as e1:
        r9p.pin_args(a)
    assert "--residual-prior ha0_ext_pose" in str(e1.value)
    b = T.build_parser().parse_args([x for x in base if x not in ("--opt", "dd")] + _PR)
    with pytest.raises(SystemExit) as e2:
        r9p.pin_args(b)
    assert "--opt dd" in str(e2.value)


def test_PIN_the_existing_calibration_only_refusal_stays_for_every_non_joint_use(T):
    a = T.build_parser().parse_args(_BASE + ["--r9-progress-head", "--w-r9-prog", "1.0", "--w-r9-regime", "1.0"])
    with pytest.raises(SystemExit) as e:
        r9p.pin_args(a)
    assert "trains ONLY in the calibration stage" in str(e.value)


def test_PIN_joint_argv_sets_the_declared_config_and_the_weight_gate_admits_it(T):
    a = T.build_parser().parse_args(PRS)
    r9p.pin_args(a)
    c = r9p.config_from_args(a)
    assert (c.enable, c.joint, c.scalar_only, c.ztac_grad, c.decision, c.w_prog, c.w_regime, c.calib_stage) == \
        (True, True, True, 0.0, "none", 1.0, 0.0, False)
    assert T.REFC_WEIGHT_GATES["w_r9_prog"]["gate"](a)[0] is True
    assert T.REFC_WEIGHT_GATES["w_r9_regime"]["gate"](a)[0] is False           # the regime term is still calibration-only


# ================================================================================================ T7 branch resume
def _opt(T, argv):
    args = T.build_parser().parse_args(argv)
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), args)
    torch.manual_seed(0)
    m = T.v3.RefCV3Model(cfg)
    return args, m, T.build_optimizer(m, args)


def test_T7_branch_resume_admits_exactly_the_head_and_nothing_else(T):
    from tanitad.train import weight_ema as wema
    a0, src, o0 = _opt(T, OFF)
    for p in src.parameters():                                    # one step so the source optimiser carries state
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 1e-3
    o0.step()
    ema0 = wema.WeightEMA(src, 0.9998)
    state = {"model": src.state_dict(), "opt": o0.state_dict(), "ema": ema0.state_dict(), "step": 60500}
    a1, tgt, o1 = _opt(T, PRS)
    assert [g.get("name") for g in o1.param_groups] == [g.get("name") for g in o0.param_groups] + [r9p.JOINT_GROUP_NAME]
    hg = o1.param_groups[-1]
    assert hg["weight_decay"] == r9p.JOINT_HEAD_WD == 0.1 and len(hg["params"]) == 4
    assert r9res.state_has_new_keys(state) is False
    rec = r9res.warm_resume(tgt, o1, state)
    assert rec["n_new_keys"] == 6                       # body W/b, profile W/b, BN running_mean / var (num_batches_tracked is back-filled by BN)
    # every source tensor loaded; the source optimiser's per-tensor state is the target's, tensor for tensor
    s_old = [v for g in o0.param_groups for v in g["params"]]
    s_new = [v for g in o1.param_groups[:-1] for v in g["params"]]
    assert len(s_old) == len(s_new) and all(o0.state[a]["exp_avg"].equal(o1.state[b]["exp_avg"]) for a, b in zip(s_old, s_new))
    assert all(len(o1.state.get(p, {})) == 0 for p in hg["params"])               # the head group is fresh (lazy Adam state)
    # EMA gains the head from the live init; everything else is the checkpoint's
    ema1 = wema.WeightEMA(tgt, 0.9998)
    ext = r9res.extend_ema_state(state["ema"], ema1, tgt)
    assert set(ext["r9_prog_added"]) == {k for k in tgt.state_dict() if r9p.is_refcv9_key(k) and not k.endswith(".num_batches_tracked")}
    ema1.load_state_dict(ext, tgt)
    # one extra MISSING (non-head) key is refused
    bad = dict(state["model"])
    bad.pop(next(k for k in bad if k.startswith("phi_tac")))
    _a2, tgt2, o2 = _opt(T, PRS)
    with pytest.raises(SystemExit, match="REFUSED"):
        r9res.load_model(tgt2, bad)
    # a checkpoint that ALREADY carries the head takes the strict path (the exemption is not used)
    assert r9res.state_has_new_keys({"model": tgt.state_dict()}) is True


def test_T7_branch_preflight_admits_the_PR_delta_only_with_joint_on(T):
    from tanitad.train import lr_schedule as lrs
    parser = T.build_parser()
    src = parser.parse_args(OFF)
    on = parser.parse_args(PRS)
    assert lrs.argv_differences(on, src, r9p.branch_exempt(on)) == []
    off_with_flags = parser.parse_args(OFF + ["--w-r9-prog", "1.0"])               # PR flags in the delta, joint OFF
    assert r9p.branch_exempt(off_with_flags) == frozenset()
    diffs = lrs.argv_differences(off_with_flags, src, r9p.branch_exempt(off_with_flags))
    assert [d[0] for d in diffs] == ["--w-r9-prog"]
    assert lrs.argv_differences(on, src, ()) != []                                 # without the exemption the delta is refused
    other = parser.parse_args(PRS + ["--lr", "2e-4"])                              # an UNRELATED key still must equal the source's
    assert [d[0] for d in lrs.argv_differences(other, src, r9p.branch_exempt(other))] == ["--lr"]


def test_T7_the_recipe_check_accepts_the_joint_group_and_refuses_a_wrong_wd(T):
    args, m, opt = _opt(T, PRS)
    info = T.assert_optimizer_matches_recipe(opt, args, model=m)
    assert info["groups"][-1]["name"] == "r9_prog" and info["groups"][-1]["weight_decay"] == 0.1
    opt.param_groups[-1]["weight_decay"] = 1e-4
    with pytest.raises(SystemExit):
        T.assert_optimizer_matches_recipe(opt, args, model=m)


# ================================================================================================ T8 G-DVB rows + regression arms
def _dvb_model(T, build_argv):
    args = T.build_parser().parse_args(build_argv)
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), args)
    torch.manual_seed(0)
    return T.v3.RefCV3Model(cfg)


def test_T8_the_new_flags_are_registered_with_their_kinds(T):
    from tanitad.train import declared_vs_built as dvb
    got = {d: dvb.REGISTRY[d].kind for d in ("r9_prog_joint", "r9_prog_ztac_grad", "r9_prog_scalar_only", "r9_decision")}
    assert got == {"r9_prog_joint": "built", "r9_prog_ztac_grad": "built", "r9_prog_scalar_only": "built", "r9_decision": "built"}


def test_T8_rows_read_clean_on_the_matching_build_and_each_regression_arm_FAILS(T):
    from tanitad.train import declared_vs_built as dvb
    P = T.build_parser().parse_args
    m_prs = _dvb_model(T, PRS)
    a_prs = P(PRS)
    for d in ("r9_prog_joint", "r9_prog_scalar_only", "r9_prog_ztac_grad", "r9_decision", "r9_progress_head", "w_r9_prog"):
        assert dvb.REGISTRY[d].check(m_prs, a_prs) == [], d
    # arm 1: joint declared, calibration freeze applied (the marker is present)
    m = _dvb_model(T, PRS)
    r9p.apply_calib_freeze(m)
    assert [x.lever for x in dvb.REGISTRY["r9_prog_joint"].check(m, a_prs)] == ["--r9-prog-joint"]
    # arm 2: joint declared, built OFF (the cfg field is False)
    m = _dvb_model(T, PRS)
    m.cfg.refcv9.joint = False
    assert [x.lever for x in dvb.REGISTRY["r9_prog_joint"].check(m, a_prs)] == ["--r9-prog-joint"]
    # arm 3: ztac-grad argv 1.0, built 0.0
    got = dvb.REGISTRY["r9_prog_ztac_grad"].check(_dvb_model(T, PRZ), P(PRZ1))
    assert [x.lever for x in got] == ["--r9-prog-ztac-grad"]
    # arm 4: scalar-only declared, the z_tac head built (cfg AND first Linear in_features both named)
    got = dvb.REGISTRY["r9_prog_scalar_only"].check(_dvb_model(T, PRZ), a_prs)
    assert [x.lever for x in got] == ["--r9-prog-scalar-only"] * 2
    # arm 5: decision `none` declared, the regime head built
    got = dvb.REGISTRY["r9_decision"].check(_dvb_model(T, CALIB), a_prs)
    assert got and {x.lever for x in got} == {"--r9-decision"}
    # arm 6: --w-r9-prog argv 1.0, built 0.0
    m = _dvb_model(T, PRS)
    m.cfg.refcv9.w_prog = 0.0
    assert [x.lever for x in dvb.REGISTRY["w_r9_prog"].check(m, a_prs)] == ["--w-r9-prog"]


def test_T8_flags_OFF_rows_hold_their_defaults(T):
    from tanitad.train import declared_vs_built as dvb
    a = T.build_parser().parse_args(OFF)
    m = _dvb_model(T, OFF)
    for d in ("r9_prog_joint", "r9_prog_ztac_grad", "r9_prog_scalar_only", "r9_decision"):
        assert dvb.REGISTRY[d].check(m, a) == [], d


def test_T8_the_config_stamp_carries_ztac_grad_n_params_and_an_init_hash(T):
    args, _c, m, _b = _real(T, PRS, n=2)
    st = r9p.joint_stamp(m, args)
    assert st["ztac_grad"] == 0.0 and st["scalar_only"] is True and st["n_params"] == 2312 and len(st["init_sha256"]) == 64
    _a, _c, m2, _b = _real(T, PRS, n=2)
    assert r9p.joint_stamp(m2, args)["init_sha256"] == st["init_sha256"]            # the dedicated forked stream: reproducible
