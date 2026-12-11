"""refcv10 S3 / WP2: the tactical goal point module (`tanitad/refs/refcv10_tgp.py`), tests A-1..A-5 of SPEC_REFCV10_S3.md sec. 2.1 on SYNTHETIC tensors.

The module is not wired into the real model (WP7/WP8), so the tests drive it through a TOY planner whose decoder reproduces the three insertion points of sec. 2.1: the per-layer
modulation after each layer, the selection term in the logits, and the teacher/prediction feed. Every claim carries its control:
  * reachability: a NON-ZERO gradient on every new parameter tensor AND a control that must read EXACTLY 0.0 (the `const` feed);
  * A-3 is a MUTATION: the toy decoder's source has the modulation line deleted (exec'd from text) and the same checks must go RED;
  * OFF (default flags) builds nothing and changes nothing; the TGP's inputs exclude the situation queries (a leaky variant must be caught by the same probe).
"""
from __future__ import annotations

import argparse
import inspect
import math
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tanitad.refs import refcv10_tgp as G  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402

D, NL, N, B = 16, 2, 6, 8
DA, DB = 12, 10


# ------------------------------------------------------------------------------------------------------------------------------ the toy planner
TOY_SRC = '''
class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(D, D) for _ in range(NL))
        self.xout = nn.Linear(D, 2)
        self.d_model = D

    def forward(self, q, base, feed):
        x = self.xout(q) + base
        for i, ly in enumerate(self.layers):
            q = torch.tanh(ly(q))
            if getattr(self, "r10_goal_mod", None) is not None and feed is not None:
                q = self.r10_goal_mod(i, q, x, feed)   # MODLINE
            x = self.xout(q) + base
        logits = -(x - base).pow(2).sum(-1) * 0.1
        if getattr(self, "r10_goal_sel", None) is not None and feed is not None:
            logits = logits + self.r10_goal_sel(x, feed)
        return x, logits
'''


def make_toy_cls(drop_mod_line: bool = False):
    src = TOY_SRC
    if drop_mod_line:
        src = "\n".join((ln[: len(ln) - len(ln.lstrip())] + "pass") if "MODLINE" in ln else ln for ln in src.splitlines())   # the call is DELETED (pass keeps the block valid)
        assert "r10_goal_mod(i" not in src                      # the mutation really deleted the call
    ns = {"nn": nn, "torch": torch, "D": D, "NL": NL}
    exec(textwrap.dedent(src), ns)
    return ns["ToyDecoder"]


class ToyCore(nn.Module):
    def __init__(self, cls):
        super().__init__()
        self.decoder = cls()


class ToyModel(nn.Module):
    def __init__(self, cls):
        super().__init__()
        self.core = ToyCore(cls)
        self.base_param = nn.Parameter(torch.zeros(1))


def args_on(**kw):
    ns = dict(refcv8=True, r10_tgp=True, w_r10_tgp=0.5, r10_tgp_t=4.0, r10_tgp_tf="1.0,0.0", r10_tgp_drop=0.25, seed=0)
    ns.update(kw)
    return argparse.Namespace(**ns)


def args_off(**kw):
    ns = dict(refcv8=True, r10_tgp=False, w_r10_tgp=0.0, r10_tgp_t=None, r10_tgp_tf=None, r10_tgp_drop=None, seed=0)
    ns.update(kw)
    return argparse.Namespace(**ns)


def build(args, cls=None, seed=3):
    cls = cls or make_toy_cls()
    torch.manual_seed(seed)
    m = ToyModel(cls)
    cfg = G.attach(m, args, d_agent=DA, d_bev=DB, d_model=32, n_layers=NL, d_dec=D)
    return m, cfg


def scene(seed=11, b=B):
    g = torch.Generator().manual_seed(seed)
    return dict(agent=torch.randn(b, 5, DA, generator=g), apad=torch.zeros(b, 5, dtype=torch.bool), bev=torch.randn(b, 7, DB, generator=g),
                bpad=torch.zeros(b, 7, dtype=torch.bool), q0=torch.randn(b, N, D, generator=g), base=3.0 * torch.randn(b, N, 2, generator=g),
                nav=torch.eye(4)[torch.arange(b) % 4], traj=torch.randn(b, 8, 2, generator=g) * 4.0, svalid=torch.ones(b, 8, dtype=torch.bool))


def poses(b=B, t=30, seed=5):
    g = torch.Generator().manual_seed(seed)
    v = 5.0 + torch.rand(b, 1, generator=g)
    x = torch.arange(t, dtype=torch.float32).view(1, t) * 0.1 * v
    p = torch.zeros(b, t, 4)
    p[..., 0], p[..., 3] = x, v.expand(b, t)
    return p + 0.01 * torch.randn(b, t, 4, generator=g)


def forward(m, s, teacher=None, n_past=20, ps=None):
    ps = poses() if ps is None else ps
    ego = G.ego_condition(ps, n_past, 0.1)
    cond = G.build_condition(s["nav"], ego)
    mu, b = G.predict(m.r10_tgp, s["agent"], s["apad"], s["bev"], s["bpad"], cond)
    if teacher is not None:
        G.set_teacher(m, teacher)
    feed = G.resolve(m, mu, b)
    x, logits = m.core.decoder(s["q0"], s["base"], feed)
    return mu, b, feed, x, logits


def total_loss(m, s, mu, b, x, logits):
    extra = {}
    nll = G.loss_term(m, mu, b, s["traj"], s["svalid"], extra)
    plan = (x - s["base"]).pow(2).mean() + (x[:, :, 0] - 1.0).pow(2).mean()
    ce = nn.functional.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long))
    return nll + plan + ce, nll


def gt_teacher(s, all_gt=True):
    n = s["agent"].shape[0]
    return G.Teacher(gt=s["traj"][:, G.slot_for(4.0), :2], use_gt=torch.ones(n, dtype=torch.bool) if all_gt else torch.zeros(n, dtype=torch.bool),
                     drop=torch.zeros(n, dtype=torch.bool))


# ------------------------------------------------------------------------------------------------------------------------------ OFF
def test_off_builds_nothing_and_changes_nothing():
    cls = make_toy_cls()
    torch.manual_seed(3)
    ref = ToyModel(cls)
    m, cfg = build(args_off())
    assert not cfg.enabled
    assert not hasattr(m, "r10_tgp") and not hasattr(m.core.decoder, "r10_goal_mod") and not hasattr(m.core.decoder, "r10_goal_sel")
    assert list(m.state_dict()) == list(ref.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), ref.state_dict().values()))
    assert G.stamp(m, args_off()) is None and G.declared_prefixes(args_off()) == ()
    G.pin_args(args_off())
    assert G.dvb_check(m, args_off()) == [] and G.dvb_check_weight(m, args_off()) == [] and G.dvb_check_t(m, args_off()) == []
    assert G.dvb_check_tf(m, args_off()) == [] and G.dvb_check_drop(m, args_off()) == []
    s = scene()
    x, lg = m.core.decoder(s["q0"], s["base"], None)                 # the OFF forward carries no feed and no goal term
    x2, lg2 = ref.core.decoder(s["q0"], s["base"], None)
    assert torch.equal(x, x2) and torch.equal(lg, lg2)


def test_add_arguments_defaults_are_disabled():
    ap = argparse.ArgumentParser()
    G.add_arguments(ap.add_argument_group("g"))
    a = ap.parse_args([])
    assert a.r10_tgp is False and a.w_r10_tgp == 0.0 and a.r10_tgp_t is None and a.r10_tgp_tf is None and a.r10_tgp_drop is None
    a = ap.parse_args(["--r10-tgp", "--w-r10-tgp", "0.3", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.0", "--r10-tgp-drop", "0.2", "--refcv8"] if False else
                      ["--r10-tgp", "--w-r10-tgp", "0.3", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.0", "--r10-tgp-drop", "0.2"])
    assert a.r10_tgp and a.w_r10_tgp == 0.3 and a.r10_tgp_t == 4.0 and a.r10_tgp_tf == "1.0,0.0" and a.r10_tgp_drop == 0.2


def test_pin_args_refuses_both_directions():
    G.pin_args(args_on())
    for kw in (dict(w_r10_tgp=0.0), dict(r10_tgp_t=None), dict(r10_tgp_t=1.0), dict(r10_tgp_t=7.0), dict(r10_tgp_t=3.5), dict(r10_tgp_tf=None), dict(r10_tgp_tf="2,0"),
               dict(r10_tgp_drop=None), dict(r10_tgp_drop=1.0), dict(refcv8=False)):
        with pytest.raises(SystemExit):
            G.pin_args(args_on(**kw))
    for kw in (dict(w_r10_tgp=0.1), dict(r10_tgp_t=4.0), dict(r10_tgp_tf="1,0"), dict(r10_tgp_drop=0.1)):          # an orphan flag without the switch
        with pytest.raises(SystemExit):
            G.pin_args(args_off(**kw))


def test_slot_is_derived_from_the_model_horizons():
    assert G.slot_for(4.0) == 5 and v3.V3_HORIZONS[5] == 40
    assert G.slot_for(3.0) == v3.V3_HORIZONS.index(30)
    with pytest.raises(ValueError):
        G.slot_for(3.5)


# ------------------------------------------------------------------------------------------------------------------------------ A-1
def test_A1_step0_identity_against_the_off_build():
    off_cls = make_toy_cls()
    torch.manual_seed(3)
    off = ToyModel(off_cls).eval()
    on, cfg = build(args_on())
    on.eval()
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(any(k.startswith(p) for p in G.KEY_PREFIXES) for k in missing), missing          # EXACTLY the declared prefixes are new
    assert {k for k in on.state_dict() if any(k.startswith(p) for p in G.KEY_PREFIXES)} == set(missing)
    s = scene()
    _, _, feed, x_on, lg_on = forward(on, s)
    assert float(feed.valid.min()) == 1.0                                                      # the goal is LIVE (eval feeds the prediction), so identity is not vacuous
    x_off, lg_off = off.core.decoder(s["q0"], s["base"], None)
    assert torch.equal(x_on, x_off) and torch.equal(lg_on, lg_off)
    assert float(feed.goal.abs().max()) > 0.0


# ------------------------------------------------------------------------------------------------------------------------------ A-2
def _grads(m):
    return {n: p.grad for n, p in m.named_parameters() if n.startswith(("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel."))}


def _randomise_goal_mod(m, seed=9):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.core.decoder.r10_goal_mod.parameters():
            p.copy_(0.3 * torch.randn(p.shape, generator=g))
        m.core.decoder.r10_goal_sel.gamma.data.fill_(0.7)


def test_A2_every_new_parameter_gets_a_nonzero_gradient_and_const_reads_exactly_zero():
    m, _ = build(args_on())
    m.train()
    s = scene()
    # step-0 (zero-init) reach: the planner term reaches goal_mod and gamma although both are zero
    mu, b, feed, x, lg = forward(m, s, teacher=gt_teacher(s))
    loss, nll = total_loss(m, s, mu, b, x, lg)
    loss.backward()
    gr = _grads(m)
    new = {n for n, _ in m.named_parameters() if n.startswith(("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel."))}
    assert set(gr) == new and len(new) > 20
    dead = [n for n, g in gr.items() if g is None or not float(g.abs().sum()) > 0.0]
    assert not dead, f"new parameters with a zero / missing gradient: {dead}"
    assert float(m.core.decoder.r10_goal_sel.gamma.grad.abs()) > 0.0
    # control: the CONST feed (every row the no-goal row) must read EXACTLY 0.0 on goal_mod (weights AND bias) and gamma, while the planner loss is non-zero and the base trains
    m.zero_grad()
    mu, b, feed, x, lg = forward(m, s, teacher=G.const_teacher(B))
    assert float(feed.valid.sum()) == 0.0
    loss, _ = total_loss(m, s, mu, b, x, lg)
    loss.backward()
    assert float(loss.detach()) != 0.0 and float(m.core.decoder.xout.weight.grad.abs().sum()) > 0.0 and float(m.core.decoder.layers[0].weight.grad.abs().sum()) > 0.0
    for n, p in m.core.decoder.r10_goal_mod.named_parameters():
        assert p.grad is not None and bool((p.grad == 0.0).all()), n
    assert float(m.core.decoder.r10_goal_sel.gamma.grad) == 0.0
    assert float(m.r10_tgp.out.weight.grad.abs().sum()) > 0.0


def test_A2_selection_and_modulation_reach_the_plan_once_gamma_is_nonzero():
    m, _ = build(args_on())
    m.eval()
    _randomise_goal_mod(m)
    s = scene()
    _, _, feed, x0, lg0 = forward(m, s)
    g2 = G.Feed(feed.goal + torch.tensor([5.0, 0.0]), feed.b, feed.valid)                        # perturb the goal by 5 m
    x1, lg1 = m.core.decoder(s["q0"], s["base"], g2)
    assert int(((x1 - x0).abs().amax(dim=(1, 2)) > 1e-6).sum()) >= 1
    assert int(((lg1 - lg0).abs().amax(dim=1) > 1e-6).sum()) >= 1


# ------------------------------------------------------------------------------------------------------------------------------ A-3 (mutation)
def _reach_rows(m, s):
    m.eval()
    _, _, feed, x0, _ = forward(m, s)
    g2 = G.Feed(feed.goal + torch.tensor([5.0, 0.0]), feed.b, feed.valid)
    x1, _ = m.core.decoder(s["q0"], s["base"], g2)
    return int(((x1 - x0).abs().amax(dim=(1, 2)) > 1e-6).sum())


def _mod_grad_abs(m, s):
    m.train()
    m.zero_grad()
    mu, b, feed, x, lg = forward(m, s, teacher=gt_teacher(s))
    # selection off the path (gamma 0), so ONLY the modulation can carry the goal into the plan
    loss = (x - s["base"]).pow(2).mean() + (x[:, :, 0] - 1.0).pow(2).mean()
    loss.backward()
    return float(sum((p.grad.abs().sum() if p.grad is not None else torch.zeros(())) for p in m.core.decoder.r10_goal_mod.parameters()))


def test_A3_deleting_the_modulation_line_goes_red():
    s = scene()
    good, _ = build(args_on(), make_toy_cls())
    _randomise_goal_mod(good)
    good.core.decoder.r10_goal_sel.gamma.data.fill_(0.0)
    assert _reach_rows(good, s) >= 1 and _mod_grad_abs(good, s) > 0.0                           # GREEN control: the real line works
    mut_cls = make_toy_cls(drop_mod_line=True)
    bad, _ = build(args_on(), mut_cls)
    _randomise_goal_mod(bad)
    bad.core.decoder.r10_goal_sel.gamma.data.fill_(0.0)
    assert _reach_rows(bad, s) == 0                                                              # RED: the 5 m goal perturbation moves NO row
    assert _mod_grad_abs(bad, s) == 0.0                                                          # RED: goal_mod receives exactly zero gradient from the plan


# ------------------------------------------------------------------------------------------------------------------------------ A-4
def test_A4_teacher_coin_matches_the_schedule_and_eval_refuses_the_setter():
    steps, n = 1000, 4000
    gen = torch.Generator().manual_seed(123)
    traj, sv = torch.zeros(n, 8, 2), torch.ones(n, 8, dtype=torch.bool)
    for step in (0, 250, 500, 999):
        r = G.tf_ratio(step, steps, 1.0, 0.0)
        t = G.before_forward(gen, traj, sv, step, steps, 1.0, 0.0, 0.25, G.slot_for(4.0))
        k, kd = int(t.use_gt.sum()), int(t.drop.sum())
        sd = math.sqrt(n * r * (1 - r))
        assert abs(k - n * r) <= 3 * sd + 1e-9, (step, k, n * r)
        assert abs(kd - n * 0.25) <= 3 * math.sqrt(n * 0.25 * 0.75)
        if r in (0.0, 1.0):
            assert k == int(n * r)
    t = G.before_forward(gen, traj, sv.clone().fill_(False), 0, steps, 1.0, 1.0, 0.0, 5)         # no GT at the slot -> never the teacher
    assert int(t.use_gt.sum()) == 0
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)                   # the stream advances identically whatever the ratio
    G.before_forward(g1, traj, sv, 0, steps, 1.0, 1.0, 0.0, 5)
    G.before_forward(g2, traj, sv, 0, steps, 0.0, 0.0, 0.5, 5)
    assert torch.equal(torch.rand(3, generator=g1), torch.rand(3, generator=g2))
    m, _ = build(args_on())
    s = scene()
    m.eval()
    with pytest.raises(RuntimeError):
        G.set_teacher(m, gt_teacher(s))
    m.train()
    with pytest.raises(RuntimeError):                                                            # a training forward with no teacher raises, never a silent prediction feed
        forward(m, s)
    G.set_teacher(m, gt_teacher(s))
    m.eval()
    with pytest.raises(RuntimeError):
        G.resolve(m, torch.zeros(B, 2), torch.ones(B, 2))
    G.set_teacher(m, None)
    mu, b = torch.randn(B, 2), torch.ones(B, 2)
    f = G.resolve(m, mu, b)                                                                      # eval: the prediction, always
    assert torch.equal(f.goal, mu) and float(f.valid.min()) == 1.0 and not f.goal.requires_grad


def test_A4_training_feed_mixes_gt_prediction_and_nogoal_rows():
    m, _ = build(args_on())
    m.train()
    mu, b = torch.randn(B, 2) + 100.0, torch.ones(B, 2) * 2.0
    gt = torch.randn(B, 2)
    use = torch.tensor([1, 0, 0, 1, 0, 0, 1, 0], dtype=torch.bool)
    drop = torch.tensor([0, 0, 1, 0, 0, 1, 0, 0], dtype=torch.bool)
    G.set_teacher(m, G.Teacher(gt=gt, use_gt=use, drop=drop))
    f = G.resolve(m, mu.requires_grad_(), b)
    for i in range(B):
        if drop[i]:
            assert float(f.valid[i]) == 0.0 and float(f.goal[i].abs().sum()) == 0.0
        elif use[i]:
            assert torch.equal(f.goal[i], gt[i]) and float(f.valid[i]) == 1.0
        else:
            assert torch.equal(f.goal[i], mu.detach()[i])
    assert not f.goal.requires_grad and not f.b.requires_grad


# ------------------------------------------------------------------------------------------------------------------------------ A-5 + leak rule
def test_A5_future_blindness_of_the_condition_and_the_goal():
    m, _ = build(args_on())
    m.eval()
    s = scene()
    p0 = poses()
    p1 = p0.clone()
    p1[:, 20:] = torch.randn_like(p1[:, 20:]) * 50.0                                              # mutate every FUTURE pose
    assert torch.equal(G.ego_condition(p0, 20, 0.1), G.ego_condition(p1, 20, 0.1))
    mu0, b0, *_ = forward(m, s, ps=p0)
    mu1, b1, *_ = forward(m, s, ps=p1)
    assert torch.equal(mu0, mu1) and torch.equal(b0, b1)
    p2 = p0.clone()
    p2[:, 19] += 1.0                                                                             # control: the LAST OBSERVED frame must matter
    mu2, *_ = forward(m, s, ps=p2)
    assert not torch.equal(mu0, mu2)


def _tgp_out(m, s, sit, leak=False):
    ego = G.ego_condition(poses(), 20, 0.1)
    cond = G.build_condition(s["nav"], ego)
    if leak:                                                                                      # the forbidden variant: a situation tensor folded into the condition
        cond = cond + torch.cat([sit, torch.zeros(sit.shape[0], G.N_COND - sit.shape[1])], 1)
    return torch.cat(G.predict(m.r10_tgp, s["agent"], s["apad"], s["bev"], s["bpad"], cond), 1)


def _disjoint(fn, b=B):
    sit = torch.randn(b, 5)
    return torch.equal(fn(sit), fn(sit + 7.0))


def test_tgp_inputs_exclude_the_situation_queries():
    m, _ = build(args_on())
    m.eval()
    s = scene()
    assert _disjoint(lambda sit: _tgp_out(m, s, sit))                                             # perturbing a situation tensor leaves the TGP bit-identical
    assert not _disjoint(lambda sit: _tgp_out(m, s, sit, leak=True))                              # RED: the same probe catches a head that reads it
    for fn in (G.TacticalGoalPoint.forward, G.predict, G.build_condition, G.ego_condition, G.resolve, G.goal_features):
        names = [p.lower() for p in inspect.signature(fn).parameters]
        assert not [n for n in names if any(bad in n for bad in G.SIT_NAMES)], (fn.__name__, names)
    with pytest.raises(TypeError):
        m.r10_tgp(s["agent"], s["apad"], s["bev"], s["bpad"], torch.zeros(B, G.N_COND), situation=torch.zeros(B, 5))
    src = inspect.getsource(G)
    assert "from tanitad.refs.refcv6_tactical import TacticalBehaviourDecoder" not in src and "TacticalBehaviourDecoder(" not in src
    p = G.TacticalGoalPoint(DA, DB, d_model=32)
    assert p.layers[0] is not p.layers[1] and all(isinstance(ly, G.TAC._DecoderLayer) for ly in p.layers)


def test_head_inputs_are_detached_and_padding_is_nan_free():
    m, _ = build(args_on())
    s = scene()
    for k in ("agent", "bev"):
        s[k] = s[k].clone().requires_grad_()
    ego = G.ego_condition(poses(), 20, 0.1)
    mu, b = G.predict(m.r10_tgp, s["agent"], s["apad"], s["bev"], s["bpad"], G.build_condition(None, ego))
    (mu.sum() + b.sum()).backward()
    assert s["agent"].grad is None and s["bev"].grad is None                                       # perception is read, never trained
    apad = torch.ones(B, 5, dtype=torch.bool)
    mu, b = G.predict(m.r10_tgp, s["agent"], apad, s["bev"], torch.ones(B, 7, dtype=torch.bool), G.build_condition(None, ego))
    assert bool(torch.isfinite(mu).all() and torch.isfinite(b).all()) and float(b.min()) >= G.B_FLOOR_M


# ------------------------------------------------------------------------------------------------------------------------------ pieces
def test_goal_features_no_goal_row_is_exactly_zero():
    x = torch.randn(3, N, 2) * 5
    f = G.goal_features(x, G.Feed(torch.zeros(3, 2), torch.ones(3, 2), torch.tensor([1.0, 0.0, 1.0])))
    assert f.shape == (3, N, G.N_FEAT) and bool((f[1] == 0.0).all()) and bool((f[0, :, -1] == 1.0).all())
    g = torch.tensor([[3.0, 4.0]])
    f2 = G.goal_features(torch.zeros(1, 1, 2), G.Feed(g, torch.ones(1, 2), torch.ones(1)))
    assert abs(float(f2[0, 0, 2]) - 5.0 / G.FEAT_SCALE_M) < 1e-3 and torch.allclose(f2[0, 0, :2], -g[0] / G.FEAT_SCALE_M)


def test_selection_term_analytic():
    sel = G.GoalSelection()
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    feed = G.Feed(torch.zeros(1, 2), torch.full((1, 2), 2.0), torch.ones(1))
    assert bool((sel(x, feed) == 0.0).all())                                                      # zero-init: exactly nothing
    sel.gamma.data.fill_(1.0)
    t = sel(x, feed)
    assert abs(float(t[0, 0]) + 5.0 / 2.0) < 1e-3 and abs(float(t[0, 1])) < 1e-2
    sel.gamma.data.fill_(1.0)
    f_small_b = G.Feed(torch.zeros(1, 2), torch.full((1, 2), 0.1), torch.ones(1))               # b is floored at 0.5 m
    assert abs(float(sel(x, f_small_b)[0, 0]) + 5.0 / 0.5) < 1e-3
    assert bool((sel(x, G.Feed(torch.zeros(1, 2), torch.ones(1, 2), torch.zeros(1))) == 0.0).all())


def test_laplace_nll_analytic_and_masking():
    mu, b = torch.zeros(2, 2), torch.full((2, 2), 2.0)
    tgt = torch.tensor([[2.0, -4.0], [100.0, 100.0]])
    v = torch.tensor([True, False])
    nll = G.laplace_nll(mu, b, tgt, v)
    assert abs(float(nll) - (6.0 / 2.0 + 2 * math.log(4.0))) < 1e-5                                # |2|/2 + |4|/2 + 2 log(2*2)
    assert float(G.laplace_nll(mu, b, tgt, torch.zeros(2, dtype=torch.bool))) == 0.0
    m, _ = build(args_on(w_r10_tgp=0.5))
    extra = {}
    t = G.loss_term(m, mu, b, torch.zeros(2, 8, 2), torch.ones(2, 8, dtype=torch.bool), extra)
    assert abs(float(t) - 0.5 * 2 * math.log(4.0)) < 1e-5 and "r10_tgp_nll" in extra
    off, _ = build(args_off())
    assert G.loss_term(off, mu, b, torch.zeros(2, 8, 2), torch.ones(2, 8, dtype=torch.bool), {}) is None


def test_head_size_is_reported():
    h = G.TacticalGoalPoint(256, 128)                                                              # the real-model widths (d_agent 256, d_bev 128)
    n = sum(p.numel() for p in h.parameters())
    assert 300_000 < n < 1_000_000, n


# ------------------------------------------------------------------------------------------------------------------------------ G-DVB
def test_dvb_checks_and_mutations():
    a = args_on()
    m, _ = build(a)
    for fn in (G.dvb_check, G.dvb_check_weight, G.dvb_check_t, G.dvb_check_tf, G.dvb_check_drop):
        assert fn(m, a) == [], fn.__name__
    st = G.stamp(m, a)
    assert st["slot"] == 5 and st["t_g"] == 4.0 and st["n_layers_mod"] == NL and st["n_params_head"] > 0 and st["key_prefixes"] == list(G.KEY_PREFIXES)
    # each mutation must make exactly its own check fail
    m._w_r10_tgp = 0.0
    assert G.dvb_check_weight(m, a)
    m._w_r10_tgp = 0.5
    m.r10_tgp.t_g = 2.0
    assert G.dvb_check_t(m, a)
    m.r10_tgp.t_g = 4.0
    m._r10_tgp_sched = (0.5, 0.0)
    assert G.dvb_check_tf(m, a)
    m._r10_tgp_sched = (1.0, 0.0)
    m._r10_tgp_drop = 0.0
    assert G.dvb_check_drop(m, a)
    m._r10_tgp_drop = 0.25
    del m.core.decoder.r10_goal_sel
    assert G.dvb_check(m, a)
    m2, _ = build(a)
    del m2.core.decoder.r10_goal_mod
    assert G.dvb_check(m2, a)
    m3, _ = build(args_off())                                                                        # declared but not built
    assert G.dvb_check(m3, a) and G.dvb_check_weight(m3, a)
    m4, _ = build(a)
    m4.r10_tgp.t_g = 7.0                                                                             # outside the PI band and not a knot
    assert G.dvb_check_t(m4, args_on(r10_tgp_t=7.0))
    assert G.declared_prefixes(a) == G.KEY_PREFIXES


def test_register_dvb_levers_records_five_levers():
    seen = []
    G.register_dvb_levers(lambda dest, kind, check=None, reason="": seen.append((dest, kind, check is not None)))
    assert seen == [("r10_tgp", "built", True), ("w_r10_tgp", "loss", True), ("r10_tgp_t", "built", True), ("r10_tgp_tf", "built", True), ("r10_tgp_drop", "built", True)]
    from tanitad.train import declared_vs_built as DVB
    assert all(k in DVB.KINDS for _, k, _ in seen)
