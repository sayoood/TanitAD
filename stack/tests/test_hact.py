"""HAct (tanitad.models.hact): every claim carries a control that must read a known value, and a deliberate regression that must go RED."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
from tanitad.models import hact as H  # noqa: E402

SMALL = dict(d_in=24, grid=(4, 3), d=32, d_act=16, depth=1, heads=2, ff=48, sig_proj=32, sig_max=256)


def cfg(**kw):
    return H.HActConfig(**{**SMALL, **kw})


def batch(c, b=3, k=5, nf=18, seed=0, nlog=16):
    g = torch.Generator().manual_seed(seed)
    n = c.grid[0] * c.grid[1]
    v = 4.0 + 6.0 * torch.rand(b, k + 1, 1, generator=g)
    w = 0.3 * (torch.rand(b, k + 1, 1, generator=g) - 0.5)
    t = torch.arange(1, nlog + 1) * 0.5
    xy = torch.stack([v * t, 0.5 * w * v * t ** 2 / 4], -1)
    sub = {m: torch.rand(b, k, generator=g) for m in H.SUB}
    return dict(x=torch.randn(b, nf, n, c.d_in, generator=g), x_ok=torch.ones(b, nf), log_xy=xy[:, k], log_ok=torch.ones(b, nlog),
                nav=torch.eye(4)[torch.arange(b) % 4], ego=torch.stack([v[:, k, 0] / 10, torch.zeros(b), torch.zeros(b)], -1),
                cand=xy[:, :k, :c.k_knots], base=torch.randn(b, k, generator=g), pdms=torch.rand(b, k, generator=g), sub=sub, cand_ok=torch.ones(b, k),
                lead=torch.stack([20.0 + 5 * torch.arange(7.0), torch.zeros(7)], -1).expand(b, 7, 2), lead_ok=torch.ones(b, 7).index_fill_(0, torch.tensor([b - 1]), 0.0))


def infer(m, b, **kw):
    return m.score(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool(), b["nav"], b["ego"], b["cand"], b["base"], **kw)


def model(seed=0, **kw):
    torch.manual_seed(seed)
    return H.HAct(cfg(**kw))


def kick(m, seed=1):
    """Leave the zero-initialised point, so an effect that a zero layer would hide becomes visible."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


# ---------------------------------------------------------------------------------------------------------------- geometry
def test_resample_reproduces_knots_and_straight_lines():
    w = H.resample_matrix().double()
    assert w.shape == (12, 8)
    knots = torch.tensor([[3.0 * t, -0.5 * t] for t in H.KNOT_T], dtype=torch.float64)
    out = w @ knots
    exp = torch.tensor([[1.5 * (i + 1), -0.25 * (i + 1)] for i in range(12)], dtype=torch.float64)
    assert (out - exp).abs().max() < 1e-5                                  # a constant speed is linear: exact for a spline
    r = torch.randn(8, 2, dtype=torch.float64)
    got = (w @ r)[[int(t * 2) - 1 for t in H.KNOT_T]]
    assert (got - r).abs().max() < 1e-5                                    # the knots themselves are kept


def test_actions_constant_speed_and_standstill():
    t = torch.arange(1, 13) * 0.5
    a = H.plan_actions(torch.stack([8 * t, 0 * t], -1)[None], torch.tensor([8.0]))[0] * torch.tensor(H.ACT_SCALE)
    assert torch.allclose(a, torch.tensor([4.0, 0, 0, 8, 8, 0]).expand(12, 6), atol=1e-4)
    z = H.plan_actions(torch.zeros(1, 12, 2), torch.tensor([0.0]))
    assert z.abs().max() == 0                                              # no heading is invented at standstill


def test_actions_are_rotation_consistent():
    """A circle has the same action at every step after the first: the block lives in the step's own frame."""
    r, w = 20.0, 0.3
    th = w * torch.arange(1, 13) * 0.5
    a = H.plan_actions(torch.stack([r * torch.sin(th), r * (1 - torch.cos(th))], -1)[None], torch.tensor([r * w]))[0]
    assert (a[1:] - a[1]).abs().max() < 1e-4


# ---------------------------------------------------------------------------------------------------------------- identity, admissibility
def test_step0_is_the_base_ranking_exactly():
    m, b = model(), batch(cfg())
    out = infer(m, b)
    assert torch.equal(out["score"], out["base"])
    assert torch.equal(out["score"].argmax(-1), b["base"].argmax(-1))
    assert not torch.equal(infer(kick(m), b)["score"], out["base"])        # control: the identity is the init, not a dead path


def test_inference_reads_no_future_and_no_label():
    m, b = kick(model()), batch(cfg())
    a = infer(m, b)["score"]
    full = m.loss(b)["out"]["score"]
    assert torch.allclose(a, full, atol=1e-6)
    c = {**b, "x": b["x"].clone(), "pdms": b["pdms"] * 0, "log_xy": b["log_xy"] * 7, "lead": b["lead"] * 3}
    c["x"][:, 2:] = 99.0                                                   # every frame after t0
    assert torch.allclose(m.loss(c)["out"]["score"], a, atol=1e-6)
    d = {**b, "x": b["x"].clone()}
    d["x"][:, 1] = torch.randn_like(d["x"][:, 1])                          # control: the present frame does matter (a uniform shift would not: LayerNorm removes it)
    assert not torch.allclose(m.loss(d)["out"]["score"], a, atol=1e-4)


def test_rollout_is_causal_without_plan_init():
    m = kick(model(plan_init=False))
    c = m.cfg
    b = batch(c)
    z = m.states(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool())
    acts = torch.randn(3, 6, c.d_act)
    other = acts.clone()
    other[:, 4:] += 1.0
    p, q = (m.wm[0].rollout(z[0], a, b["ego"]) for a in (acts, other))
    assert torch.equal(p[:, :4], q[:, :4]) and not torch.equal(p[:, 4:], q[:, 4:])


# ---------------------------------------------------------------------------------------------------------------- the matched controls
def test_copy_mode_has_no_candidate_specific_future():
    m, b = kick(model(future="copy")), batch(cfg())
    perm = torch.tensor([1, 2, 3, 4, 0]).expand(3, 5)
    assert torch.equal(infer(m, b)["score"], infer(m, b, swap=perm)["score"])            # nothing to exchange
    m2 = kick(model())
    assert not torch.allclose(infer(m2, b)["score"], infer(m2, b, swap=perm)["score"])   # imagined futures do differ by plan


def test_level_knockout_is_exactly_that_levels_residual():
    m, b = kick(model()), batch(cfg())
    full = infer(m, b)
    for lv, name in enumerate(H.LEVELS):
        off = infer(m, b, off=(name,))["score"]
        assert torch.allclose(full["score"] - off, m.cfg.lam[lv] * full["res"][name], atol=1e-6)
    assert torch.equal(infer(m, b, off=H.LEVELS)["score"], full["base"])


def test_hidden_base_ranking_only_in_training():
    m, b = kick(model(base_drop=1.0)), batch(cfg())
    assert m.loss(b)["out"]["base"].abs().max() == 0
    assert torch.equal(infer(m, b)["base"], H.HAct.standardise(b["base"]))
    torch.manual_seed(0)
    half = kick(model(base_drop=0.5)).loss(batch(cfg(), b=64))["out"]["base"].abs().amax(-1) == 0
    assert 0.25 < float(half.float().mean()) < 0.75


def test_parameter_counts_match_between_arms():
    """The control has the same network plus the one layer that tells its lead head the plan (it has no imagined state that could)."""
    d = SMALL["d"]
    assert model(future="copy").built_levers()["params"] - model().built_levers()["params"] == d * d + d


# ---------------------------------------------------------------------------------------------------------------- kept from v8F
def test_lead_seen_from_the_plan_has_the_right_sign_and_frame():
    t = torch.arange(1, 13) * 0.5
    lead = torch.tensor([30.0, 0.0]).expand(12, 2)
    slow, fast = (torch.stack([v * t, 0 * t], -1) for v in (4.0, 8.0))
    a, b = H.seen_from_plan(slow, lead), H.seen_from_plan(fast, lead)
    assert torch.allclose(a[:, 0], 30 - 4 * t) and torch.allclose(b[:, 0], 30 - 8 * t)     # driving slower leaves a LARGER gap
    left = H.seen_from_plan(torch.stack([0 * t, 2 * t], -1), torch.tensor([10.0, 0.0]).expand(12, 2))
    assert torch.allclose(left[-1], torch.tensor([-12.0, -10.0]), atol=1e-4)               # heading 90 deg left: the object is behind and to the right


def test_plan_response_reads_one_zero_and_minus_one():
    g = torch.randn(4, 9)
    ok = torch.ones(4, 9)
    assert abs(float(H.plan_response(g + 3, g, ok)) - 1) < 1e-5                            # a constant offset per scene is not a response error
    assert float(H.plan_response(torch.zeros(4, 9), g, ok)) == 0.0
    assert abs(float(H.plan_response(-g, g, ok)) + 1) < 1e-5


def test_lead_head_can_only_know_the_plan_through_the_imagined_state():
    m, b = kick(model()), batch(cfg())
    perm = torch.tensor([1, 2, 3, 4, 0]).expand(3, 5)
    a, s = infer(m, b)["lead"], infer(m, b, swap=perm)["lead"]
    assert torch.allclose(s, a.gather(1, perm[..., None, None].expand_as(a)), atol=1e-5)   # another plan's future -> exactly that plan's answer
    assert (a[:, 0] - a[:, 1])[:, 0].abs().max() < 1e-6 and (a[:, 0] - a[:, 1])[:, 1:].abs().max() > 1e-4       # "now" is the same for all plans


@pytest.mark.parametrize("detach", [True, False])
def test_lower_levels_do_not_rewrite_the_upper_goals(detach):
    m, b = kick(model(down_detach=detach, w_sel=0.0, w_sub=0.0)), batch(cfg())
    lo = m.loss(b)
    m.zero_grad(set_to_none=True)
    lo["int_O"].backward()
    got = sum(float(p.grad.abs().sum()) for q in (m.intent[1], m.intent[2]) for p in q.parameters() if p.grad is not None)
    assert got == 0.0 if detach else got > 0.0


def test_slow_level_test_is_logged_and_goals_are_typed():
    b = batch(cfg())
    lo = kick(model()).loss(b)
    assert all(math.isfinite(float(lo[k])) for k in ("m_jump_T", "m_jump_S", "m_response", "lead"))
    assert [tuple(g.shape) for g in lo["out"]["goal"]] == [(3, 4)] * 3
    log = torch.zeros(1, 12, 2)
    stop = H.HAct.goal_loss(torch.tensor([[0.0, 0.0, 0.0, 9.0]]), log, 11)
    go = H.HAct.goal_loss(torch.tensor([[0.0, 0.0, 0.0, -9.0]]), log, 11)
    assert float(stop) < 1e-3 and float(go) > 1.0


# ---------------------------------------------------------------------------------------------------------------- gradients
def _grads(m, b):
    m.zero_grad(set_to_none=True)
    m.loss(b)["total"].backward()
    return {n: 0.0 if p.grad is None else float(p.grad.abs().sum()) for n, p in m.named_parameters()}


def test_every_parameter_gets_a_gradient():
    b = batch(cfg())
    b["x_ok"][0, 0] = 0                                                    # one scene without an earlier frame, so ``no_prev`` is used
    g = _grads(kick(model()), b)
    assert [n for n, v in g.items() if v == 0.0] == []


def test_copy_mode_leaves_exactly_the_dynamics_without_gradient():
    b = batch(cfg())
    b["x_ok"][0, 0] = 0
    g = _grads(kick(model(future="copy")), b)
    dead = {n for n, v in g.items() if v == 0.0}
    assert dead == {n for n in g if n.startswith(("wm.", "route."))}                     # exact zero control


def test_no_future_supervision_still_trains_the_same_network():
    b = batch(cfg())
    b["x_ok"][0, 0] = 0
    m = kick(model(w_fut=(0.0, 0.0, 0.0)))
    lo = m.loss(b)
    assert not [k for k in lo if k in ("fut_O", "fut_T", "fut_S")]
    assert [n for n, v in _grads(m, b).items() if v == 0.0] == []


# ---------------------------------------------------------------------------------------------------------------- masks and collapse
def test_missing_frames_do_not_enter_the_loss():
    b = batch(cfg())
    b["x_ok"][:, 9:] = 0
    b["log_ok"][:, 10:] = 0
    m = kick(model(sig_max=10 ** 6))
    c = {**b, "x": b["x"].clone(), "log_xy": b["log_xy"].clone()}
    c["x"][:, 9:] = 5.0
    r = []
    for q in (b, c):
        torch.manual_seed(3)
        r.append(m.loss(q))
    for k in r[0]:
        if k != "out":
            assert torch.allclose(r[0][k], r[1][k], atol=1e-6), k
    c["x_ok"] = torch.ones_like(b["x_ok"])                                 # control: the same frames DO enter once declared valid
    torch.manual_seed(3)
    assert not torch.allclose(m.loss(c)["fut_T"], r[0]["fut_T"], atol=1e-4)


def test_the_imagined_future_is_compared_with_the_real_one_and_never_pulls_it():
    m, b = kick(model()), batch(cfg())
    x = b["x"].clone().requires_grad_(True)
    lo = m.loss({**b, "x": x})
    g, = torch.autograd.grad(lo["fut_O"] + lo["fut_T"] + lo["fut_S"], x)
    assert g[:, 2:].abs().max() == 0 and g[:, 1].abs().max() > 0           # the real future is a fixed target; the present is what learns
    far = {**b, "x": b["x"].clone()}
    far["x"][:, 13] = torch.randn_like(far["x"][:, 13]) * 2                # the real frame at 6 s: only T and S reach it
    lf = m.loss(far)
    assert torch.equal(lf["fut_O"], lo["fut_O"]) and not torch.allclose(lf["fut_T"], lo["fut_T"]) and not torch.allclose(lf["fut_S"], lo["fut_S"])


def test_imagined_lead_learns_the_true_response_to_the_plan():
    """The answer to v8F's hardest open point: with per-plan labels the imagined lead moves with the plan by the true amount. Zero control: swapped futures."""
    torch.manual_seed(0)
    c = cfg(gamma=(1.0,) * 3)
    m = H.HAct(c)
    opt = torch.optim.AdamW(m.parameters(), 2e-3)
    for i in range(300):
        lo = m.loss(batch(c, b=16, seed=i))
        opt.zero_grad()
        lo["total"].backward()
        opt.step()
    b = batch(c, b=32, seed=10 ** 6)
    with torch.no_grad():
        o = infer(m, b)
        r = float(m.lead_loss(o["lead"], b["cand"], b["cand_ok"], b["lead"], b["lead_ok"])[1])
        sw = infer(m, b, swap=torch.tensor([1, 2, 3, 4, 0]).expand(32, 5))
        r0 = float(m.lead_loss(sw["lead"], b["cand"], b["cand_ok"], b["lead"], b["lead_ok"])[1])
    print(f"response {r:.2f} with swapped futures {r0:.2f}")
    assert r > 0.5 and r0 < 0.3


def _wm_only(**kw):
    """The world model alone on the toy world (no selection, no intent loss) -> (mean spread per level, skill over 'nothing changes' at O and T)."""
    torch.manual_seed(0)
    c = cfg(grid=(4, 8), h_s_route=0, w_sel=0.0, w_sub=0.0, w_intent=0.0, **kw)
    m = H.HAct(c)
    opt = torch.optim.AdamW(m.parameters(), 2e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(120):
        lo = m.loss(_moving_obstacle(c, 32, 7, g))
        opt.zero_grad()
        lo["total"].backward()
        opt.step()
    b = _moving_obstacle(c, 128, 7, torch.Generator().manual_seed(5))
    with torch.no_grad():
        z = m.states(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool())
        lo = m.loss(b)
    return [float(q.flatten(0, 1).std(0).mean()) for q in z], float(lo["m_skill_O"]), float(lo["m_skill_T"])


def test_guards_prevent_collapse_and_without_them_it_collapses():
    """v8F's finding, kept: SIGReg + inverse dynamics hold the spread at every level and prediction beats copying. DELIBERATE REGRESSION: both off."""
    std, so, st = _wm_only(gamma=(1.0,) * 3)
    std0, so0, st0 = _wm_only(gamma=(0.0,) * 3, beta=(0.0,) * 3, act_sigreg=0.0)
    print("guarded", std, so, st, "| off", std0, so0, st0)
    assert min(std) > 0.5 and so > 0.2 and st > 0.2
    assert max(std0) < 0.2 and std0[2] < 0.05


# ---------------------------------------------------------------------------------------------------------------- can it learn what only imagination shows?
def _moving_obstacle(c, b, k, g):
    """A 1-D road: an obstacle at column position p moves with speed u, visible ONLY as the change between two frames. A plan is good iff it is not where the
    obstacle will be at 2 s. Two scenes with the same present frame but another earlier frame need different plans."""
    rows, cols = c.grid
    pos = torch.rand(b, generator=g) * 1.0 + 0.5
    u = (torch.rand(b, generator=g) - 0.5) * 1.0
    nf = 6
    t = (torch.arange(nf) - 1) * 0.5
    col = torch.arange(cols).float() / (cols - 1) * 2
    p = pos[:, None] + u[:, None] * t
    x = torch.exp(-((col[None, None] - p[..., None]) ** 2) / 0.1)
    x = x[:, :, None, :, None].expand(b, nf, rows, cols, c.d_in) * torch.linspace(-1, 1, c.d_in) * 3
    tgt = torch.linspace(0, 2, k)[None].expand(b, k)
    ts = torch.arange(1, c.k_knots + 1) * 0.5
    cand = torch.stack([(4 * ts).expand(b, k, -1), ((tgt - 1)[..., None] * (ts / 2).clamp(max=1))], -1)
    at2 = pos + u * 2.0
    good = ((tgt - at2[:, None]).abs() / 2).clamp(0, 1)
    log = cand[torch.arange(b), good.argmax(-1)]
    return dict(x=x.flatten(2, 3), x_ok=torch.ones(b, nf), log_xy=log, log_ok=torch.ones(b, c.k_knots), nav=torch.eye(4)[torch.zeros(b, dtype=torch.long)],
                ego=torch.tensor([[0.8, 0, 0]]).expand(b, 3), cand=cand, base=torch.randn(b, k, generator=g), pdms=good, sub={n: good for n in H.SUB},
                cand_ok=torch.ones(b, k), lead=torch.zeros(b, 7, 2), lead_ok=torch.zeros(b, 7))


def test_training_beats_the_best_constant_plan_on_a_moving_obstacle():
    """The base key is pure noise here. The control is the best CONSTANT plan: a scorer that ignores the scene reaches it, so only beating it shows scene reading."""
    torch.manual_seed(0)
    c = cfg(grid=(4, 8), gamma=(1.0,) * 3, h_s_route=0, lam=(3.0,) * 3)
    m = H.HAct(c)
    opt = torch.optim.AdamW(m.parameters(), 2e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(300):
        lo = m.loss(_moving_obstacle(c, 32, 7, g))
        opt.zero_grad()
        lo["total"].backward()
        opt.step()
    b = _moving_obstacle(c, 256, 7, torch.Generator().manual_seed(99))
    with torch.no_grad():
        o = infer(m, b)
    got, best = float(b["pdms"].gather(1, o["score"].argmax(-1, keepdim=True)).mean()), float(b["pdms"].amax(-1).mean())
    const = float(b["pdms"].mean(0).max())
    print(f"best constant {const:.3f} hact {got:.3f} best {best:.3f}")
    assert got - const > 0.6 * (best - const)
