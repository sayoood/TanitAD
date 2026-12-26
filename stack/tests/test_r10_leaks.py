"""refcv10 S3 / WP7, L8-E: the leak tests on the REAL tiny `RefCV3Model` with every L8 lever wired (SPEC_REFCV10_S3.md sec. 2.5).

  E-1  goal provenance: the tactical goal point `r10_tgp_mu` and the situation NODES (the five situation logits and their query
       states inside the behaviour decoder) are measured information-disjoint by `goal_provenance.audit_arm` +
       `assert_information_disjoint`, with a per-arm POSITIVE CONTROL. RED: the goal point's condition reads the goal logits.
  E-2  future-blindness: future poses and every label replaced -> the eval forward is bit-identical (live AND const).
       REDs: the ego condition reads the future; the eval feed reads `traj_tgt`.
  E-3  the teacher refusals: no teacher / coin in eval, no training forward without them. RED: the refusal removed -> the GT goal
       reaches an eval plan.
  E-5  (PI Q8, OPEN; measurement only): how much the situation queries move the action queries -- attention mass and the
       perturbation delta, `refc_v3.measure_tac_situation_mixing` -- and the DEFAULT-OFF masking option
       (`set_tac_situation_mask` / `--r10-tac-sit-mask`): ON cuts the path bit for bit, OFF does not, and the action-rows-only
       scope still leaks through a second layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import test_r10_l8_wiring as W  # noqa: E402  (the shared A1-shaped tiny rig)
from tanitad.eval import goal_provenance as gp  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv6_tactical as v6tac  # noqa: E402
from tanitad.refs import refcv10_hier as H  # noqa: E402
from tanitad.refs import refcv10_tgp as G  # noqa: E402


@pytest.fixture(scope="module")
def T():
    return W.trainer()


@pytest.fixture(scope="module")
def base(T):
    cfg, m0 = W.build(T, 0)
    return cfg, m0, {k: v.clone() for k, v in m0.state_dict().items()}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    return W.table_file(tmp_path_factory.mktemp("r10tab_leaks"))


def warm_tac(m, seed: int = 11, scale: float = 0.3) -> None:
    """The behaviour decoder's per-layer condition FiLM is ZERO-INIT, so on a fresh build every window's query states are
    IDENTICAL entering the first self-attention and a swap between windows is a no-op there. A trained A1 is not like that;
    give the FiLM values so a between-window swap is a real intervention at EVERY layer."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for ly in m.tac_decoder_v6.layers:
            for p in ly.film.parameters():
                p.copy_(scale * torch.randn(p.shape, generator=g))


def _model(T, st, mode, table, **kw):
    cfg, m, _ = W.l8_model(T, st, W.l8_args(mode, table, **kw))
    W.warm(m)
    warm_tac(m)
    return cfg, m


# ------------------------------------------------------------------------------------------------------------------------------ E-1
def _runner(cfg, m, bt):
    """`goal_provenance`'s runner contract on the real model (eval, one deterministic forward per call). Nodes:
    goal `r10_tgp_mu` (the head's output), situation `sit_states` (the five situation query rows after the FIRST behaviour-decoder
    layer, so an intervention propagates through the later self-attention) and `sit_logits` (their validity logits), and the
    shared input `frames`."""
    dec = m.tac_decoder_v6
    sit = list(v3.tac_situation_query_index(dec))

    def run(intervention=None):
        tgt, fn = intervention or (None, None)
        seen: dict = {}

        def gen():
            return torch.Generator().manual_seed(20260818)

        def tgp_hook(_m, _i, o):
            mu, b = o
            if tgt == "r10_tgp_mu":
                mu = fn(mu, gen())
            seen["r10_tgp_mu"] = mu
            return (mu, b)

        def layer_hook(_m, _i, o):
            q, w = o
            s = q[:, sit]
            if tgt == "sit_states":
                s = fn(s, gen())
                q = q.clone()
                q[:, sit] = s
            seen["sit_states"] = s
            return (q, w)

        def logit_hook(_m, _i, o):
            s = o[:, sit]
            if tgt == "sit_logits":
                s = fn(s, gen())
                o = o.clone()
                o[:, sit] = s
            seen["sit_logits"] = s
            return o

        bt2 = dict(bt)
        if tgt == "frames":
            bt2["frames"] = fn(bt["frames"], gen())
        seen["frames"] = bt2["frames"]
        hs = [m.r10_tgp.register_forward_hook(tgp_hook), dec.layers[0].register_forward_hook(layer_hook),
              dec.validity_head.register_forward_hook(logit_hook)]
        try:
            W.fwd(cfg, m, bt2)
        finally:
            for h in hs:
                h.remove()
        return seen
    return run


def _leaky_scene_feeds(sit):
    """The E-1 RED arm: the goal point's condition reads the situation logits (through the measured-ego slot)."""
    real = v3.RefCV3Model._r10_scene_feeds

    def leaky(self, cache, feeds, r8_feed, tch, nav_1h, r10_ego, *rest):
        sl = cache["tacv6_goal_logits"][:, sit].detach().to(r10_ego.dtype)
        return real(self, cache, feeds, r8_feed, tch, nav_1h, r10_ego + sl.sum(-1, keepdim=True), *rest)
    return leaky


@pytest.mark.parametrize("mode", ["live", "const"])
def test_E1_goal_point_and_situation_nodes_are_information_disjoint_with_a_powered_control(T, base, table, mode, monkeypatch):
    cfg, _m0, st = base
    cfg, m = _model(T, st, mode, table)
    bt = W.batch(cfg)
    roles = m.provenance_roles()
    v6tac.assert_situation_tokens_are_targets_only(roles)                       # the declaration half
    assert "r10_tgp_mu" in roles["goal"] and roles["r10"]["situation_nodes"]["idx"] == list(v3.tac_situation_query_index(m.tac_decoder_v6))
    sit = list(v3.tac_situation_query_index(m.tac_decoder_v6))
    with monkeypatch.context() as mp:                                            # the positive control on THIS arm's graph
        mp.setattr(v3.RefCV3Model, "_r10_scene_feeds", _leaky_scene_feeds(sit))
        ctrl = gp.probe_dependency(_runner(cfg, m, bt), "sit_logits", ["r10_tgp_mu"])
        leaky = gp.audit_arm(arm=f"r10-{mode}-RED", run=_runner(cfg, m, bt), goal_roles=["r10_tgp_mu"],
                             situation_roles=["sit_logits", "sit_states"], shared_input_role="frames", positive_control=ctrl)
    assert ctrl["any_dependence"]
    assert leaky["verdict"] == "INADMISSIBLE"
    with pytest.raises(gp.ProvenanceViolation, match="sit_logits -> r10_tgp_mu"):
        gp.assert_information_disjoint(leaky)
    rep = gp.audit_arm(arm=f"r10-{mode}", run=_runner(cfg, m, bt), goal_roles=["r10_tgp_mu"],
                       situation_roles=["sit_logits", "sit_states"], shared_input_role="frames", positive_control=ctrl)
    assert rep["status"] == "MEASURED" and rep["verdict"] == "DISJOINT", rep["reason"]
    assert gp.assert_information_disjoint(rep)["ok"]
    assert rep["dead_goal_nodes"] == [] and rep["shared_trunk"] is not None                # frames feed both: disclosed


def test_E1_red_a_declaration_naming_a_situation_token_as_a_goal_input_is_refused(T, base, table):
    cfg, _m0, st = base
    _, m = _model(T, st, "live", table)
    roles = m.provenance_roles()
    roles["inference_inputs_of_goals"] = roles["inference_inputs_of_goals"] + ["r10_tgp_mu <- TRAFFIC_LIGHT_REACT_RED logit"]
    with pytest.raises(v6tac.SituationInputRefused):
        v6tac.assert_situation_tokens_are_targets_only(roles)


# ------------------------------------------------------------------------------------------------------------------------------ E-2
E2_KEYS = W.PLAN_KEYS + ("r10_tgp_mu", "r10_tgp_goal_fed", "tacv6_lat_logits", "goal_point_tac", "g_str")


def _future_and_labels_replaced(bt) -> dict:
    g = torch.Generator().manual_seed(99)
    bt2 = dict(bt)
    ep = bt["ego_poses"].clone()
    n = bt["n_past"]
    ep[:, n:] = torch.randn(ep[:, n:].shape, generator=g) * 40.0
    bt2["ego_poses"] = ep
    bt2["traj_tgt"] = torch.randn(bt["traj_tgt"].shape, generator=g) * 30.0
    bt2["hyp"], bt2["cons"] = bt["hyp"].roll(1, 0), torch.randn(bt["cons"].shape, generator=g)
    bt2["r10_str_tgt"] = -bt["r10_str_tgt"]
    return bt2


@pytest.mark.parametrize("mode", ["live", "const"])
def test_E2_eval_is_bit_identical_under_replaced_future_poses_and_labels(T, base, table, mode):
    cfg, _m0, st = base
    cfg, m = _model(T, st, mode, table)
    bt = W.batch(cfg)
    a, b = W.fwd(cfg, m, bt), W.fwd(cfg, m, _future_and_labels_replaced(bt))
    assert W.same(a, b, E2_KEYS) == []


def test_E2_red_arms_a_future_ego_read_and_an_eval_label_read_both_move_the_eval(T, base, table, monkeypatch):
    cfg, _m0, st = base
    cfg, m = _model(T, st, "live", table)
    bt = W.batch(cfg)
    bt2 = _future_and_labels_replaced(bt)
    with monkeypatch.context() as mp:                                     # RED 1: the ego condition reads the whole window
        real = G.ego_condition
        mp.setattr(G, "ego_condition", lambda poses, n_past, dt: real(poses, poses.shape[1], dt))
        assert "r10_tgp_mu" in W.same(W.fwd(cfg, m, bt), W.fwd(cfg, m, bt2), E2_KEYS)
    holder = {}
    with monkeypatch.context() as mp:                                     # RED 2: the eval feed reads traj_tgt
        mp.setattr(G, "resolve", lambda model, mu, b: G.apply_teacher(
            mu, b, G.Teacher(holder["bt"]["traj_tgt"][:, G.slot_for(4.0), :2], torch.ones(mu.shape[0], dtype=torch.bool),
                             torch.zeros(mu.shape[0], dtype=torch.bool))))
        holder["bt"] = bt
        a = W.fwd(cfg, m, bt)
        holder["bt"] = bt2
        b = W.fwd(cfg, m, bt2)
        assert {"sel_score_v3", "r10_tgp_goal_fed"} <= set(W.same(a, b, E2_KEYS))


# ------------------------------------------------------------------------------------------------------------------------------ E-3
def test_E3_teacher_and_coin_refusals(T, base, table):
    cfg, _m0, st = base
    bt = W.batch(cfg)
    for mode in ("live", "const"):
        cfg, m = _model(T, st, mode, table)
        m.eval()
        with pytest.raises(RuntimeError, match="eval"):
            m.set_r10_tgp_teacher(W.tgp_teacher(bt))
        with pytest.raises(ValueError, match="eval"):
            m.set_r10_man_tf_coin(torch.ones(4, dtype=torch.bool))
        # a training forward with no goal-point teacher RAISES (never a silent prediction feed), in BOTH arms
        with pytest.raises(RuntimeError, match="no teacher"):
            W.fwd(cfg, m, bt, train=True, teacher=None)
        # ... and with man-TF but no coin
        m.train(True)
        m.set_r8_teacher(bt["hyp"], bt["cons"], bt["tf"])
        m.set_r10_tgp_teacher(W.tgp_teacher(bt))
        with pytest.raises(ValueError, match="no coin"):
            with torch.no_grad():
                m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=cfg.core.decoder.diffusion_steps,
                  ego_poses=bt["ego_poses"], ego_n_past=bt["n_past"])
        # a teacher set in training and left for an EVAL forward: refused, not silently used
        m.train(True)
        m.set_r10_tgp_teacher(W.tgp_teacher(bt))
        with pytest.raises(RuntimeError, match="eval"):
            W.fwd(cfg, m, bt)
        assert getattr(m, G.TEACHER_ATTR, None) is None                        # consumed even on the refusal
        # a coin set in training and left for an EVAL forward: refused
        m.train(True)
        m.set_r10_man_tf_coin(torch.ones(4, dtype=torch.bool))
        with pytest.raises(ValueError, match="cannot use it"):
            W.fwd(cfg, m, bt)
    _, m0 = W.build(T, 0)
    with pytest.raises(ValueError, match="without"):
        m0.set_r10_tgp_teacher(W.tgp_teacher(bt))
    with pytest.raises(ValueError, match="without"):
        m0.set_r10_man_tf_coin(torch.ones(4, dtype=torch.bool))


def test_E3_red_with_the_refusal_removed_the_gt_goal_reaches_an_eval_plan(T, base, table, monkeypatch):
    cfg, _m0, st = base
    cfg, m = _model(T, st, "live", table)
    bt = W.batch(cfg)
    clean = W.fwd(cfg, m, bt)
    monkeypatch.setattr(G, "set_teacher", lambda model, t: setattr(model, G.TEACHER_ATTR, t))
    monkeypatch.setattr(G, "resolve", lambda model, mu, b: (
        G.apply_teacher(mu, b, getattr(model, G.TEACHER_ATTR)) if getattr(model, G.TEACHER_ATTR, None) is not None
        else G.Feed(mu.detach(), b.detach(), torch.ones(mu.shape[0]))))
    m.eval()
    m.set_r10_tgp_teacher(G.Teacher(bt["traj_tgt"][:, G.slot_for(4.0), :2] + 25.0, torch.ones(4, dtype=torch.bool),
                                    torch.zeros(4, dtype=torch.bool)))
    leaked = W.fwd(cfg, m, bt)
    assert "sel_score_v3" in W.same(clean, leaked)                            # the label reached the eval plan


# ------------------------------------------------------------------------------------------------------------------------------ E-5 / Q8
def _measure(cfg, m, bt):
    return v3.measure_tac_situation_mixing(m, lambda: W.fwd(cfg, m, bt))


def test_E5_measures_how_much_the_situation_queries_move_the_action_queries(T, base, table):
    """A MEASUREMENT for the PI (Q8 is OPEN), never a gate: on the tiny A1-shaped build the five situation queries carry
    non-zero attention mass from the action queries and their states move the lat/lon logits and the refcv8 posterior."""
    cfg, _m0, st = base
    cfg, m = _model(T, st, "live", table)
    bt = W.batch(cfg)
    before = W.fwd(cfg, m, bt)
    rep = _measure(cfg, m, bt)
    assert rep["n_layers"] == 2 and len(rep["attn_mass"]) == 2 and len(rep["situation_queries"]) == 5
    dec = m.tac_decoder_v6
    assert set(rep["tokens"]) == {t for t in dec.tokens if t in v6tac.SITUATION_OUTPUT_TOKENS}
    assert len(rep["action_queries"]) == 16 and not set(rep["action_queries"]) & set(rep["situation_queries"])
    for a in rep["attn_mass"]:
        assert 0.0 < a["mean"] < 1.0 and abs(a["uniform_share"] - 5 / 38) < 1e-12
    for kind in ("swap", "zero"):
        d = rep["interventions"][kind]
        assert d["tacv6_lat_logits"] > 0.0 and d["tacv6_lon_logits"] > 0.0 and d["r8_logp_lat3"] > 0.0, (kind, d)
    # no hook survives, no parameter moved: the next forward is the one before the measurement, bit for bit
    for ly in m.tac_decoder_v6.layers:
        assert not ly.self_attn._forward_pre_hooks and not ly.self_attn._forward_hooks
    assert W.same(before, W.fwd(cfg, m, bt), W.PLAN_KEYS + ("tacv6_lat_logits",)) == []


def test_Q8_mask_is_default_off_and_flag_bound(T, base, table):
    cfg, _m0, st = base
    _, m, rec = W.l8_model(T, st, W.l8_args("live", table))
    assert "r10_tac_sit_mask" not in rec and getattr(m, "_r10_sit_mask", None) is None
    assert W.parser().parse_args([]).r10_tac_sit_mask is False
    args = W.l8_args("live", table, extra=[v3.R10_SIT_MASK_FLAG])
    _, m, rec = W.l8_model(T, st, args)
    assert rec["r10_tac_sit_mask"]["scope"] == "all" and v3.r10_sit_mask_dvb_check(m, args) == []
    assert m.provenance_roles()["r10"]["q8_shared_edge"]["mask"]["scope"] == "all"
    m.set_tac_situation_mask(False)                                          # RED: argv says ON, the build is OFF
    assert v3.r10_sit_mask_dvb_check(m, args) != []
    _, m0 = W.build(T, 0)
    assert m0.r10_attach(W.parser().parse_args([v3.R10_SIT_MASK_FLAG]))["r10_tac_sit_mask"]["masked_rows"] == 33


def test_Q8_mask_on_cuts_the_situation_path_bit_for_bit_and_the_action_only_scope_leaks_through_layer_two(T, base, table):
    cfg, _m0, st = base
    cfg, m = _model(T, st, "live", table)
    bt = W.batch(cfg)
    off = W.fwd(cfg, m, bt)
    m.set_tac_situation_mask(True, "all")
    on = W.fwd(cfg, m, bt)
    assert all(bool(torch.isfinite(on[k]).all()) for k in ("tacv6_lat_logits", "tacv6_goal_logits", "traj"))
    assert "tacv6_lat_logits" in W.same(off, on, ("tacv6_lat_logits",))        # DISCLOSED: it changes a trained forward
    rep = _measure(cfg, m, bt)
    assert all(a["mean"] == 0.0 and a["max"] == 0.0 for a in rep["attn_mass"])
    for kind in ("swap", "zero"):
        d = rep["interventions"][kind]
        for k in ("tacv6_lat_logits", "tacv6_lon_logits", "r8_logp_lat3", "r8_logp_lon6", "traj"):
            assert d[k] == 0.0, (kind, k, d[k])
        assert d["sel_idx_rows_changed"] == 0
    m.set_tac_situation_mask(True, "action")                                 # one hop only: layer 2 mixes it back in
    rep = _measure(cfg, m, bt)
    assert all(a["mean"] == 0.0 for a in rep["attn_mass"])
    assert rep["interventions"]["swap"]["tacv6_lat_logits"] > 0.0 and rep["interventions"]["zero"]["tacv6_lat_logits"] > 0.0
    m.set_tac_situation_mask(False)
    assert W.same(off, W.fwd(cfg, m, bt), W.PLAN_KEYS + ("tacv6_lat_logits",)) == []      # OFF restores the forward exactly
    # one layer: the action-only scope IS the cut (no second hop)
    cfg1, m1 = W.build(T, 0, tac_layers=1)
    warm_tac(m1)
    bt1 = W.batch(cfg1)
    rep0 = v3.measure_tac_situation_mixing(m1, lambda: W.fwd(cfg1, m1, bt1))
    assert rep0["interventions"]["zero"]["tacv6_lat_logits"] > 0.0                 # unmasked: the one hop is live
    m1.set_tac_situation_mask(True, "action")
    rep1 = v3.measure_tac_situation_mixing(m1, lambda: W.fwd(cfg1, m1, bt1))
    assert rep1["interventions"]["swap"]["tacv6_lat_logits"] == 0.0 and rep1["interventions"]["zero"]["tacv6_lat_logits"] == 0.0


def test_Q8_red_a_mask_that_misses_one_situation_query_leaks(T, base, table, monkeypatch):
    cfg, _m0, st = base
    cfg, m = _model(T, st, "live", table)
    bt = W.batch(cfg)
    real = v3.tac_situation_attn_mask

    def holed(dec, scope="all"):
        mk = real(dec, scope)
        mk[:, list(v3.tac_situation_query_index(dec))[0]] = False               # one situation key un-masked
        return mk
    monkeypatch.setattr(v3, "tac_situation_attn_mask", holed)
    m.set_tac_situation_mask(True, "all")
    rep = _measure(cfg, m, bt)
    assert rep["interventions"]["swap"]["tacv6_lat_logits"] > 0.0
