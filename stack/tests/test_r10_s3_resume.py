"""refcv10 S3 WP5 (SPEC_REFCV10_S3.md sec. 2.6): the union warm restart, ``--r10-reseed`` and ``--stop-at-step``.

F-1  union refusal: the exemption admits EXACTLY the declared groups of the admitted levers; an undeclared key REFUSES (RED arm),
     in both directions, and a single-lever union equals the per-lever module bit for bit.
F-2  reseed: the sampler permutation and the RNG draws change, the model and optimiser state stay A1's, the stamp records it;
     OFF changes nothing; refuses without a warm restart. Uses the REAL trainer's ``ResumableEpochSampler`` /
     ``resume_data_position`` / ``rng_state_capture`` / ``rng_state_restore``.
F-3  stop-at-step: the LR and EMA of a stopped run equal a full run's for every k <= K (real ``lr_schedule`` and ``WeightEMA``);
     refuses K past ``--steps``.
Model-side tests use a toy module whose parameter NAMES are the declared ones (the exemption is name-based).
"""
from __future__ import annotations

import argparse
import copy
import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from _p3_rig import load_trainer  # noqa: E402  (also puts stack/ and stack/scripts on sys.path)
from tanitad.refs import refcv10_bev_resume as bev_m  # noqa: E402
from tanitad.refs import refcv10_resume as scr_m  # noqa: E402
from tanitad.refs import refcv10_s3_resume as U  # noqa: E402
from tanitad.refs import refcv10_wpi_resume as wpi_m  # noqa: E402
from tanitad.refs import refcv10_wps_resume as wps_m  # noqa: E402
from tanitad.train import lr_schedule as lrs  # noqa: E402
from tanitad.train import r10_s3_run as R  # noqa: E402
from tanitad.train import weight_ema as wema  # noqa: E402


# --------------------------------------------------------------------------------------------- #
# the toy model: names are the real declared prefixes
# --------------------------------------------------------------------------------------------- #
class Layer(nn.Module):
    def __init__(self, wpi: bool):
        super().__init__()
        self.lin = nn.Linear(3, 3)
        if wpi:
            self.wp_index = nn.Linear(3, 2)


class Toy(nn.Module):
    def __init__(self, levers=(), mystery=False):
        super().__init__()
        self.core = nn.Module()
        self.core.decoder = nn.Module()
        self.core.decoder.base = nn.Linear(4, 4)
        self.core.decoder.layers = nn.ModuleList([Layer("p3_wpi" in levers) for _ in range(2)])
        self._perception = nn.Module()
        self._perception.enc = nn.Linear(4, 4)
        if "r10_scr" in levers:
            self.core.decoder.r10_scr = nn.Linear(4, 2)
        if "r10_bev" in levers:
            self._perception.r10_bev_sem = nn.Linear(4, 2)
        if "r10_wps" in levers:
            self._perception.r10_wps = nn.Linear(4, 2)
        if "r10_tgp" in levers:
            self.r10_tgp = nn.Linear(4, 2)
            self.core.decoder.r10_goal_mod = nn.Linear(2, 2)
            self.core.decoder.r10_goal_sel = nn.Linear(2, 1)
        if mystery:
            self.core.decoder.mystery = nn.Linear(2, 2)

    def forward(self, x):
        y = self.core.decoder.base(self._perception.enc(x))
        for l in self.core.decoder.layers:
            y = y + l.lin(y[:, :3]).sum(-1, keepdim=True)
        for n in ("r10_scr",):
            m = getattr(self.core.decoder, n, None)
            if m is not None:
                y = y + m(y).sum(-1, keepdim=True)
        for m in (getattr(self._perception, "r10_bev_sem", None), getattr(self._perception, "r10_wps", None)):
            if m is not None:
                y = y + m(y).sum(-1, keepdim=True)
        return y


def _opt(model):
    g0 = [p for n, p in model.named_parameters() if n.startswith("core.")]
    g1 = [p for n, p in model.named_parameters() if not n.startswith("core.")]
    return torch.optim.Adam([{"params": g0, "lr": 1e-3}, {"params": g1, "lr": 2e-3}])


def _a1_ckpt(steps=3):
    """A1 stand-in: the base model, real Adam state, a real EMA."""
    torch.manual_seed(0)
    m = Toy()
    opt = _opt(m)
    ema = wema.WeightEMA(m, 0.9)
    for s in range(steps):
        opt.zero_grad()
        m(torch.randn(5, 4)).pow(2).mean().backward()
        opt.step()
        ema.update(m)
    return {"model": {k: v.clone() for k, v in m.state_dict().items()}, "opt": copy.deepcopy(opt.state_dict()),
            "ema": copy.deepcopy(ema.state_dict()), "step": steps}


def _built(levers, mystery=False):
    torch.manual_seed(1)
    m = Toy(levers, mystery)
    return m, _opt(m)


LEVERS3 = ("r10_scr", "r10_wps", "r10_tgp")
ALL5 = ("r10_scr", "r10_bev", "r10_wps", "p3_wpi", "r10_tgp")


# --------------------------------------------------------------------------------------------- #
# F-1
# --------------------------------------------------------------------------------------------- #
def test_f1_union_admits_exactly_the_declared_groups_keeps_old_state_and_extends_ema():
    st = _a1_ckpt()
    for lev in (LEVERS3, ALL5):
        assert U.needs_warm_restart(st, lev)
        m, opt = _built(lev)
        with pytest.raises(RuntimeError, match="Missing key"):        # CONTROL: the strict load cannot take A1's ckpt
            m.load_state_dict(st["model"])
        rec = U.warm_resume(m, opt, st, lev)
        new = set(rec["new_keys"])
        assert new and all(U.is_declared(k, lev) for k in new)
        assert set(rec["n_new_keys_by_lever"]) == set(lev) and all(v > 0 for v in rec["n_new_keys_by_lever"].values())
        assert not (set(m.state_dict()) - new) - set(st["model"])     # every other key came from the checkpoint
        for k, v in st["model"].items():
            assert torch.equal(m.state_dict()[k], v)
        # the old Adam state is bitwise kept, the new parameters are stateless (lazy)
        names = {id(p): n for n, p in m.named_parameters()}
        n_old = 0
        for p, s in opt.state.items():
            assert not U.is_declared(names[id(p)], lev)
            n_old += 1
        assert n_old == len(st["opt"]["state"])
        assert all(not any(U.is_declared(names[id(p)], lev) for p in [p]) for p in opt.state)
        assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in st["opt"]["param_groups"]]
        # EMA gains exactly the new tensors, from the live fresh values
        ema = wema.WeightEMA(m, 0.9)
        sd = U.extend_ema_state(st["ema"], ema, m, lev)
        assert set(sd["r10_s3_added"]) == {k for k in new if k in ema.shadow}
        for k in new:
            if k in ema.shadow:
                assert torch.equal(sd["shadow"][k], ema.shadow[k])
        for k, v in st["ema"]["shadow"].items():
            assert torch.equal(sd["shadow"][k], v)
        ema.load_state_dict({kk: vv for kk, vv in sd.items() if kk != "r10_s3_added"}, m)   # the extended state loads


@pytest.mark.parametrize("lev", [LEVERS3, ALL5])
def test_f1_RED_an_undeclared_key_refuses_and_the_control_passes(lev):
    st = _a1_ckpt()
    m, opt = _built(lev, mystery=True)                                 # one extra head the union does not declare
    with pytest.raises(SystemExit, match=r"outside the declared union .*mystery"):
        U.warm_resume(m, opt, st, lev)
    m2, opt2 = _built(lev, mystery=False)                              # CONTROL: identical but for the key -> passes
    assert U.warm_resume(m2, opt2, st, lev)["n_new_keys"] > 0


def test_f1_RED_an_unexpected_checkpoint_key_refuses():
    st = _a1_ckpt()
    st["model"]["core.decoder.ghost.weight"] = torch.zeros(1)
    m, opt = _built(LEVERS3)
    with pytest.raises(SystemExit, match="unexpected keys .*ghost"):
        U.warm_resume(m, opt, st, LEVERS3)


def test_f1_a_declared_lever_the_model_did_not_build_refuses_and_so_does_a_built_but_undeclared_one():
    st = _a1_ckpt()
    m, opt = _built(("r10_scr",))                                      # declares scr+wps, builds only scr
    with pytest.raises(SystemExit, match=r"lever\(s\) \['r10_wps'\] have no key missing"):
        U.warm_resume(m, opt, st, ("r10_scr", "r10_wps"))
    m, opt = _built(("r10_scr", "r10_bev"))                            # builds bev, declares only scr
    with pytest.raises(SystemExit, match="outside the declared union .*r10_bev_sem"):
        U.warm_resume(m, opt, st, ("r10_scr",))
    for bad in ([], ["nope"], ["r10_scr", "r10_scr"]):
        with pytest.raises(SystemExit):
            U.declared(bad)


def test_f1_partial_and_full_carry():
    a1 = _a1_ckpt()
    own = {"model": _built(LEVERS3)[0].state_dict(), "opt": {}, "step": 1}
    assert U.needs_warm_restart(a1, LEVERS3) is True
    assert U.needs_warm_restart(own, LEVERS3) is False               # the arm's own later resume -> strict path
    with pytest.raises(SystemExit, match="already carries every declared group"):
        U.warm_resume(*_built(LEVERS3), own, LEVERS3)
    half = {"model": _built(("r10_scr",))[0].state_dict(), "step": 1}
    with pytest.raises(SystemExit, match="half-warm"):
        U.needs_warm_restart(half, LEVERS3)


def test_f1_prefixes_are_the_per_lever_modules_and_the_spec_names():
    assert U.LEVERS["r10_scr"].prefixes == (scr_m.NEW_PREFIX,)
    assert U.LEVERS["r10_bev"].prefixes == (bev_m.NEW_PREFIX,)
    assert U.LEVERS["r10_wps"].prefixes == (wps_m.NEW_PREFIX,)
    assert U.LEVERS["p3_wpi"].marks == (wpi_m.MARK,)
    assert U.LEVERS["r10_tgp"].prefixes == ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.")   # SPEC 2.1 line 292


@pytest.mark.parametrize("lever,old", [("r10_scr", scr_m), ("r10_bev", bev_m), ("r10_wps", wps_m), ("p3_wpi", wpi_m)])
def test_f1_single_lever_union_equals_the_per_lever_module_bit_for_bit(lever, old):
    st = _a1_ckpt()
    ma, oa = _built((lever,))
    mb, ob = _built((lever,))
    ra = old.warm_resume(ma, oa, st)
    rb = U.warm_resume(mb, ob, st, (lever,))
    assert ra["new_keys"] == rb["new_keys"]
    for k, v in ma.state_dict().items():
        assert torch.equal(v, mb.state_dict()[k])
    sa, sb = oa.state_dict(), ob.state_dict()
    assert sa["param_groups"] == sb["param_groups"] and set(sa["state"]) == set(sb["state"])
    for i, s in sa["state"].items():
        for kk, vv in s.items():
            assert torch.equal(torch.as_tensor(vv), torch.as_tensor(sb["state"][i][kk]))
    ea, eb = wema.WeightEMA(ma, 0.9), wema.WeightEMA(mb, 0.9)
    xa, xb = old.extend_ema_state(st["ema"], ea, ma), U.extend_ema_state(st["ema"], eb, mb, (lever,))
    assert set(xa["shadow"]) == set(xb["shadow"])


# --------------------------------------------------------------------------------------------- #
# F-2
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def T():
    return load_trainer(name="refc_v3_train_s3wp5")


N, BATCH, SEED, NEW = 96, 4, 7, 13


def _s3_state(T, with_rng=True):
    """An A1-like checkpoint at epoch 3, batch 5 of seed 7 with a real RNG capture."""
    st = _a1_ckpt()
    st["data_pos"] = {"scheme": T.ResumableEpochSampler.SCHEME, "epoch": 3, "batch": 5, "n": N, "seed": SEED, "batch_size": BATCH}
    if with_rng:
        torch.manual_seed(5)
        np.random.seed(5)
        random.seed(5)
        torch.rand(3), np.random.rand(3), random.random()
        st["rng"] = T.rng_state_capture(None)
    return st


def _args(**kw):
    ns = dict(r10_reseed=None, stop_at_step=None, steps=100, warmup=10)
    ns.update(kw)
    return argparse.Namespace(**ns)


def test_f2_reseed_changes_the_permutation_and_the_draws_keeps_a1_state_and_is_recorded(T):
    st = _s3_state(T)
    m, opt = _built(LEVERS3)
    U.warm_resume(m, opt, st, LEVERS3)
    model_before = {k: v.clone() for k, v in m.state_dict().items()}
    opt_before = copy.deepcopy(opt.state_dict())
    # the plain resume (control) keeps the order: seed 7, epoch 3, 5 batches in
    s0 = T.ResumableEpochSampler(N, SEED, BATCH)
    T.resume_data_position(st, s0, N, BATCH)
    plain_perm = s0.permutation(s0.epoch)
    assert (s0.epoch, s0.skip_batches, s0.seed) == (3, 5, SEED)
    # the reseeded run: the trainer's own resume REFUSES a changed seed (the measured blocker, :9464-9468) ...
    s1 = T.ResumableEpochSampler(N, NEW, BATCH)
    with pytest.raises(SystemExit, match="seed 7 -> 13"):
        T.resume_data_position(st, s1, N, BATCH)
    # ... and the declared reseed replaces exactly that check
    stamp = R.reseed_data_position(st, s1, N, BATCH, NEW)
    assert (s1.seed, s1.epoch, s1.skip_batches) == (NEW, 3, 0)
    assert not torch.equal(s1.permutation(3), plain_perm)
    assert stamp["r10_reseed"] == NEW and stamp["from_seed"] == SEED and stamp["from_epoch"] == 3 and stamp["from_batch"] == 5
    assert stamp["perm_head_sha256_16"]["checkpoint"] != stamp["perm_head_sha256_16"]["reseeded"]
    json.dumps(stamp)                                                  # it can be stamped into config.json["data_order"]
    # the RNG: restore the plain state vs the reseeded state -> different draws; same N -> same draws; other N -> other draws
    def draws(rng):
        rep = T.rng_state_restore(rng, None)
        assert not rep["skipped"] and {"numpy", "python", "torch_cpu"} <= set(rep["restored"])
        return (torch.rand(4), torch.tensor(np.random.rand(4)), torch.tensor([random.random() for _ in range(4)]))
    base = draws(st["rng"])
    re1 = draws(R.reseed_rng_state(st["rng"], NEW))
    re1b = draws(R.reseed_rng_state(st["rng"], NEW))
    re2 = draws(R.reseed_rng_state(st["rng"], NEW + 1))
    assert draws(st["rng"])[0].equal(base[0])                         # CONTROL: restoring the checkpoint's own state is repeatable
    for a, b, c, d in zip(base, re1, re1b, re2):
        assert not a.equal(b) and b.equal(c) and not b.equal(d)
    assert R.rng_digest(R.reseed_rng_state(st["rng"], NEW)) != R.rng_digest(st["rng"])
    # the model and optimiser are A1's, untouched by any of it
    for k, v in m.state_dict().items():
        assert torch.equal(v, model_before[k])
    assert json.dumps(str(opt.state_dict()["param_groups"])) == json.dumps(str(opt_before["param_groups"]))
    for i, s in opt.state_dict()["state"].items():
        for kk, vv in s.items():
            assert torch.equal(torch.as_tensor(vv), torch.as_tensor(opt_before["state"][i][kk]))


def test_f2_reseeded_dedicated_streams_are_reseeded_and_unknown_layouts_refuse(T):
    rng = {"schema": "trainer-rng/1", "torch_cpu": torch.get_rng_state(), "torch_cuda": None,
           "numpy": R.reseed_rng_state({"torch_cpu": torch.get_rng_state()}, 1)["numpy"],
           "python": R.reseed_rng_state({"torch_cpu": torch.get_rng_state()}, 1)["python"],
           "dedicated": {"core.x:gen": {"a": torch.Generator().manual_seed(3).get_state(), "b": torch.arange(16, dtype=torch.uint8)}}}
    out = R.reseed_rng_state(rng, 9)
    assert not out["dedicated"]["core.x:gen"]["a"].equal(rng["dedicated"]["core.x:gen"]["a"])
    assert out["dedicated"]["core.x:gen"]["b"].numel() == 16 and not out["dedicated"]["core.x:gen"]["b"].equal(rng["dedicated"]["core.x:gen"]["b"])
    assert out["dedicated"]["core.x:gen"]["a"].equal(R.reseed_rng_state(rng, 9)["dedicated"]["core.x:gen"]["a"])
    rng["dedicated"]["core.x:gen"]["c"] = torch.zeros(7, dtype=torch.uint8)
    with pytest.raises(SystemExit, match="7 bytes"):
        R.reseed_rng_state(rng, 9)


def test_f2_OFF_changes_nothing_and_the_refusals(T):
    st = _s3_state(T)
    a = _args()
    R.check_args(a)
    R.check_context(a, warm_restart=False, state=st)                  # OFF: not even looked at
    assert R.reseed_of(a) is None and R.data_pos_extra(T.ResumableEpochSampler(N, SEED, BATCH)) == {}
    assert R.resume_sampler_seed(st, SEED) == SEED
    ref = copy.deepcopy(st["data_pos"])
    s = T.ResumableEpochSampler(N, SEED, BATCH)
    T.resume_data_position(st, s, N, BATCH)
    assert st["data_pos"] == ref and (s.seed, s.epoch, s.skip_batches) == (SEED, 3, 5)
    on = _args(r10_reseed=NEW)
    with pytest.raises(SystemExit, match="plain resume"):             # the S3 run's own later resume
        R.check_context(on, warm_restart=False, state=st)
    with pytest.raises(SystemExit, match="no checkpoint"):            # a fresh start
        R.check_context(on, warm_restart=True, state=None)
    R.check_context(on, warm_restart=True, state=st)                   # CONTROL: the warm restart passes
    with pytest.raises(SystemExit, match="already records reseed"):
        R.check_context(on, warm_restart=True, state={"data_pos": {**st["data_pos"], "r10_reseed": 5}})
    with pytest.raises(SystemExit, match="equals the checkpoint's seed"):
        R.reseed_data_position(st, T.ResumableEpochSampler(N, SEED, BATCH), N, BATCH, SEED)
    with pytest.raises(SystemExit, match="batch_size"):
        R.reseed_data_position(st, T.ResumableEpochSampler(N, NEW, 8), N, 8, NEW)
    with pytest.raises(SystemExit):
        R.check_args(_args(r10_reseed=-1))


def test_f2_a_reseeded_run_resumes_ordinarily_through_the_trainers_own_check(T):
    """The checkpoint the reseeded run WRITES (data_pos + data_pos_extra) passes ``resume_data_position`` when the sampler is built
    with ``resume_sampler_seed``, and is REFUSED with the plain ``--seed`` (so WP8 cannot forget the wiring silently)."""
    st = _s3_state(T)
    s = T.ResumableEpochSampler(N, NEW, BATCH)
    R.reseed_data_position(st, s, N, BATCH, NEW)
    written = {"scheme": T.ResumableEpochSampler.SCHEME, "epoch": 3, "batch": 9, "n": N, "seed": SEED, "batch_size": BATCH,
               **R.data_pos_extra(s, NEW)}
    assert written["seed"] == NEW and written["r10_reseed"] == NEW
    own = {"data_pos": written}
    ok = T.ResumableEpochSampler(N, R.resume_sampler_seed(own, SEED), BATCH)
    T.resume_data_position(own, ok, N, BATCH)
    assert (ok.seed, ok.epoch, ok.skip_batches) == (NEW, 3, 9)
    with pytest.raises(SystemExit, match="resume REFUSED"):
        T.resume_data_position(own, T.ResumableEpochSampler(N, SEED, BATCH), N, BATCH)


# --------------------------------------------------------------------------------------------- #
# F-3
# --------------------------------------------------------------------------------------------- #
def _run(plan, args, K_trace):
    """A toy loop with the trainer's shape: ``while step < plan.stop_step``; LR from the REAL schedule; the REAL EMA; the final
    checkpoint / EMA written where ``plan.is_final`` says."""
    torch.manual_seed(0)
    m = Toy()
    opt = _opt(m)
    ema = wema.WeightEMA(m, 0.95)
    sched = lrs.make_sched(args)
    gen = torch.Generator().manual_seed(1)
    step, lrs_seen, emas, final = 0, [], {}, None
    while step < plan.stop_step:
        for g in opt.param_groups:
            g.setdefault("initial_lr", g["lr"])
            g["lr"] = g["initial_lr"] * sched(step)
        lrs_seen.append([g["lr"] for g in opt.param_groups])
        opt.zero_grad()
        m(torch.randn(5, 4, generator=gen)).pow(2).mean().backward()
        opt.step()
        ema.update(m)
        step += 1
        emas[step] = {k: v.clone() for k, v in ema.shadow.items()}
        if plan.is_final(step):
            final = {"step": step, "model": {k: v.clone() for k, v in m.state_dict().items()}, "ema": emas[step]}
        if plan.should_stop(step):
            break
    return lrs_seen, emas, final, plan


@pytest.mark.parametrize("sched_name,extra", [("cosine", {}), ("wsd", {"wsd_decay_steps": 20})])
def test_f3_stopped_run_equals_a_full_run_up_to_K(sched_name, extra):
    kw = dict(steps=60, warmup=5, lr_schedule=sched_name, **extra)
    full = _run(R.StopPlan(60), _args(**kw), None)
    K = 37
    args = _args(stop_at_step=K, **kw)
    R.check_args(args)
    plan = R.StopPlan(args.steps, R.stop_of(args))
    cut = _run(plan, args, None)
    assert len(full[0]) == 60 and len(cut[0]) == K and plan.active and args.steps == 60       # --steps untouched
    assert cut[0] == full[0][:K]                                                              # LR(k), k < K, bit-equal
    for k in range(1, K + 1):
        for n, v in full[1][k].items():
            assert torch.equal(cut[1][k][n], v)                                              # EMA(k)
    assert cut[2]["step"] == K and full[2]["step"] == 60
    for n, v in full[1][K].items():
        assert torch.equal(cut[2]["ema"][n], v)                                              # the EMA written at K IS the full run's EMA(K)
    assert plan.stopped_marker(K)["stopped_at_step"] == K
    assert plan.snapshot_steps([10]) == {10, K}


def test_f3_mutation_a_stop_that_rescales_the_schedule_is_caught():
    """RED arm: a stop implemented as ``--steps K`` changes LR(k); the equality above must see it."""
    full = _run(R.StopPlan(60), _args(steps=60, warmup=5), None)
    wrong = _run(R.StopPlan(37), _args(steps=37, warmup=5), None)
    assert wrong[0] != full[0][:37]


def test_f3_off_is_todays_loop_and_refusals():
    p = R.StopPlan(60)
    assert not p.active and p.stop_step == 60 and p.is_final(60) and not p.is_final(59) and not p.should_stop(60)
    assert p.snapshot_steps([5]) == {5}
    q = R.StopPlan(60, 60)                                            # K == --steps: not "active", identical to the full run
    assert not q.active and q.is_final(60)
    with pytest.raises(SystemExit, match="must lie in"):
        R.check_args(_args(steps=60, stop_at_step=61))
    for bad in (0, -3, 61):
        with pytest.raises(SystemExit):
            R.StopPlan(60, bad)
    with pytest.raises(SystemExit, match="nothing to do"):
        R.StopPlan(60, 40, start_step=40)                             # resumed at or past K
    R.StopPlan(60, 40, start_step=12)                                  # CONTROL


def test_tgp_prefixes_are_wp2s_own_constant():
    """MM 2026-12-10 (Q-A): L8-A's union group is WP2's KEY_PREFIXES, imported, not copied."""
    from tanitad.refs import refcv10_s3_resume as R
    from tanitad.refs import refcv10_tgp as T
    assert R._TGP_PREFIXES == tuple(T.KEY_PREFIXES) and len(R._TGP_PREFIXES) == 3


# ---------------------------------------------------------------------------------------------------------------------------------------- F-4
# MM 4a3d05 2026-12-11: what the warm-restart rehearsal on A1's REAL ckpt.pt (md5 ab27768c) found and the toys above never modelled:
# A1 trained under --no-strategic, so the six modules --r10-strategic-tac re-opens are IN its state_dict but in NEITHER its optimiser NOR its
# EMA shadow. They are a DECLARED re-opened set (WP8's R10_STR_TAC_REOPENED): loaded bit-exact, fresh Adam state, EMA from the loaded values.
from tanitad.refs import refcv8_conditioning as r8c  # noqa: E402
from tanitad.train import declared_vs_built as dvb  # noqa: E402


class ToyS(Toy):
    """Toy + the six strategic modules under their REAL names (WP8's constant)."""

    def __init__(self, levers=(), frozen_strategic=False):
        super().__init__(levers)
        self.core.strategic = nn.Module()
        self.core.strategic.gru = nn.Linear(2, 2)
        self.core.strategic.proj = nn.Linear(2, 2)
        self.nav_to_str = nn.Linear(2, 2)
        self.str_goal_head = nn.Linear(2, 2)
        self.gstr_embed = nn.Linear(2, 2)
        self.gstr_film = nn.Linear(2, 2)
        if frozen_strategic:
            for n, q in self.named_parameters():
                if any(n == s or n.startswith(s + ".") for s in dvb.R10_STR_TAC_REOPENED):
                    q.requires_grad_(False)


def _opt_trainable(model):
    g0 = [q for n, q in model.named_parameters() if n.startswith("core.") and q.requires_grad]
    g1 = [q for n, q in model.named_parameters() if not n.startswith("core.") and q.requires_grad]
    return torch.optim.Adam([{"params": g0, "lr": 1e-3}, {"params": g1, "lr": 2e-3}])


def _strategic_names(m):
    return [n for n, _ in m.named_parameters() if any(n == s or n.startswith(s + ".") for s in dvb.R10_STR_TAC_REOPENED)]


def _a1_frozen_ckpt(trained_strategic=False, steps=3):
    """A1's SHAPE: strategic frozen (not in the optimiser, not in the EMA shadow); `trained_strategic` = a source that DID train them."""
    torch.manual_seed(0)
    m = ToyS(frozen_strategic=not trained_strategic)
    opt = _opt_trainable(m)
    ema = wema.WeightEMA(m, 0.9)
    for _ in range(steps):
        opt.zero_grad()
        loss = m(torch.randn(5, 4)).pow(2).mean() + sum(q.pow(2).sum() for n, q in m.named_parameters() if n in _strategic_names(m) and q.requires_grad)
        loss.backward()
        opt.step()
        ema.update(m)
    esd = copy.deepcopy(ema.state_dict())
    if not trained_strategic:
        for n in _strategic_names(m):
            esd["shadow"].pop(n, None)                                       # A1's EMA holds none of them (MEASURED: 1,035 tensors, no strategic)
    return {"model": {k: v.clone() for k, v in m.state_dict().items()}, "opt": copy.deepcopy(opt.state_dict()), "ema": esd, "step": steps}


def _on():
    return argparse.Namespace(r10_strategic_tac=True)


def test_f4_reopened_for_is_wp8s_constant_and_off_is_empty():
    assert U.reopened_for(_on()) == tuple(dvb.R10_STR_TAC_REOPENED) and len(U.reopened_for(_on())) == 6
    assert U.reopened_for(argparse.Namespace()) == () and U.reopened_for(argparse.Namespace(r10_strategic_tac=False)) == ()


def test_f4_the_a1_shape_REFUSES_without_the_declared_set_and_restarts_with_it():
    st = _a1_frozen_ckpt()
    lev = ("r10_tgp",)
    m, opt = (lambda mm: (mm, _opt_trainable(mm)))(ToyS(lev))
    with pytest.raises(SystemExit, match="refusing to re-key by position"):       # the rehearsal's MEASURED refusal, reproduced on the toy
        U.warm_resume(m, opt, st, lev)
    torch.manual_seed(1)
    m, opt = (lambda mm: (mm, _opt_trainable(mm)))(ToyS(lev))
    rec = U.warm_resume(m, opt, st, lev, reopened=U.reopened_for(_on()))
    strat = _strategic_names(m)
    assert rec["reopened"]["n_tensors"] == len(strat) == 12 and rec["reopened"]["prefixes"] == list(dvb.R10_STR_TAC_REOPENED)
    for k, v in st["model"].items():                                           # every A1 tensor bit-exact, the re-opened ones included
        assert torch.equal(m.state_dict()[k], v)
    names = {id(q): n for n, q in m.named_parameters()}
    carried = [names[id(q)] for q in opt.state]
    assert len(carried) == len(st["opt"]["state"]) and not set(carried) & set(strat)    # Adam state for A1's trained params only
    assert not any(U.is_declared(n, lev) for n in carried)
    ema = wema.WeightEMA(m, 0.9)
    with pytest.raises(SystemExit, match="live tensors outside the union are absent"):  # the EMA half without the set: still REFUSES
        U.extend_ema_state(st["ema"], ema, m, lev)
    out = U.extend_ema_state(st["ema"], ema, m, lev, reopened=U.reopened_for(_on()))
    assert sorted(out["r10_s3_added_reopened"]) == sorted(strat)
    for n in strat:                                                            # the re-opened shadow starts from the LOADED (A1) values
        assert torch.equal(out["shadow"][n], st["model"][n])
    assert all(U.is_declared(n, lev) for n in out["r10_s3_added"])


def test_f4_RED_a_source_that_trained_the_modules_or_a_build_that_keeps_them_frozen_refuses():
    lev = ("r10_tgp",)
    st = _a1_frozen_ckpt(trained_strategic=True)                              # they ARE in its optimiser: re-opening them would drop real state
    m = ToyS(lev)
    with pytest.raises(SystemExit, match="refusing to re-key by position"):
        U.warm_resume(m, _opt_trainable(m), st, lev, reopened=U.reopened_for(_on()))
    st = _a1_frozen_ckpt()
    m = ToyS(lev, frozen_strategic=True)                                       # declared re-opened, but the build left them frozen
    with pytest.raises(SystemExit, match="still frozen"):
        U.warm_resume(m, _opt_trainable(m), st, lev, reopened=U.reopened_for(_on()))
    m = ToyS(lev)
    st2 = copy.deepcopy(st)
    st2["model"] = {k: v for k, v in st2["model"].items() if not k.startswith("gstr_film.")}
    with pytest.raises(SystemExit):                                            # a re-opened module absent from the checkpoint is never fresh-initialised
        U.warm_resume(m, _opt_trainable(m), st2, lev, reopened=U.reopened_for(_on()))


def test_f4_the_supervisors_relaunch_of_a_reseeded_run_resumes_and_a_different_n_refuses():
    on = argparse.Namespace(r10_reseed=1)
    st = {"data_pos": {"step": 100, "r10_reseed": 1}}
    assert R.check_context(on, warm_restart=False, state=st) == "resume"     # same gated argv after a crash: resume exactly
    with pytest.raises(SystemExit, match="plain resume"):
        R.check_context(argparse.Namespace(r10_reseed=2), warm_restart=False, state=st)
    with pytest.raises(SystemExit, match="plain resume"):
        R.check_context(on, warm_restart=False, state={"data_pos": {"step": 100}})     # never reseeded
    assert R.check_context(on, warm_restart=True, state={"data_pos": {"step": 0}}) == "warm"
    assert R.check_context(argparse.Namespace(), warm_restart=False, state=st) is None


def test_f4_dedicated_generators_are_reseeded_from_n_when_the_checkpoint_has_no_rng(T):
    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = nn.Linear(2, 2)
            self.dec.r8_gen = r8c.R8Generator(0)

    a, b = Holder(), Holder()
    base = a.dec.r8_gen.rand((4,), "cpu")                                     # the build seed's draws (both pairs, before the fix)
    ow_a, ow_b = T._dedicated_generator_owners(a), T._dedicated_generator_owners(b)
    assert list(ow_a) == ["dec:r8_gen"]
    sa = R.reseed_dedicated_owners(ow_a, 1)
    sb = R.reseed_dedicated_owners(ow_b, 1)
    assert sa == sb and sa["dec:r8_gen"] != 0 and a.dec.r8_gen._g == {}           # the stale per-device generator is dropped
    da, db = a.dec.r8_gen.rand((4,), "cpu"), b.dec.r8_gen.rand((4,), "cpu")
    assert torch.equal(da, db) and not torch.equal(da, base)                   # deterministic in N, and NOT the seed-0 stream
    c = Holder()
    R.reseed_dedicated_owners(T._dedicated_generator_owners(c), 2)
    assert not torch.equal(c.dec.r8_gen.rand((4,), "cpu"), da)                 # another N, another stream
    with pytest.raises(SystemExit, match="no \\(seed, _g\\)"):
        R.reseed_dedicated_owners({"x:y": object()}, 1)
