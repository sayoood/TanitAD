"""tac_probe on a tiny REAL RefCV3Model with the refcv8 seams behind a fake bridge with the banked call structure.  Run the WHOLE file (module fixtures).

Proven here: the pairing proof (+ RED arms), SELF == OWN bit-exact, each arm's edit fires exactly once (+ an unreachable edit is REFUSED), the force is consumed,
GT readbacks are exact, untagged tokens are counted, K-SHUF feeds == the donor's, the K-CUT D-1 check on the tiny build (plan bit-identical under the tactical-head
scaling; LIVE it moves; skipping ONE feed turns it RED), derangement validity (C5) and its RED arm, the CLI's mandatory flag.
NOT proven here: that the real A1 emits these feeds (the pod smoke), and the real bridge's file plumbing (test_real_bridge_smoke.py)."""
import json
import os

import numpy as np
import pytest
import torch

import _tiny as TN
import tac_probe as TP


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("xtac"))
    gt = TN.write_gt(os.path.join(d, "gt.npz"))
    probe, fb, rec = TN.run_arm("OWN", os.path.join(d, "OWN"), gt=gt)
    own = {"outs": fb.outs, "dir": os.path.join(d, "OWN"), "probe": probe}
    tab = TP.table_from_own_dump([os.path.join(d, "OWN", "tac_OWN_s0.npz"), os.path.join(d, "OWN", "tac_OWN_s1.npz")])
    tp = os.path.join(d, "table.json")
    json.dump(tab, open(tp, "w"))
    return {"d": d, "gt": gt, "own": own, "table": tp}


def same_plan(a, b):
    return all(torch.equal(a[k]["traj"], b[k]["traj"]) and torch.equal(a[k]["anchor_traj"], b[k]["anchor_traj"]) and torch.equal(a[k]["sel_idx"], b[k]["sel_idx"])
               for k in a)


def run(env, arm, name=None, **kw):
    return TN.run_arm(arm, os.path.join(env["d"], name or arm), **kw)


# ---- the pairing proof ------------------------------------------------------------------------------------------------------------------
def test_pairing_proof_counts_every_forward(env):
    p = env["own"]["probe"]
    assert p.counts["pairing_checks"] == p.counts["tokens"] == 2 * len(TN.TOKENS)


def test_pairing_broken_seed_is_refused(tmp_path):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    pr = TP.Probe("OWN", str(tmp_path))
    TP.install(fb, pr)
    out = fb.load_refcv8("c", "c")
    s = fb.scene_seed(0, "tok00")
    with pytest.raises(TP.ProbeRefused, match="pairing is broken"):
        fb.run_model8(out[0], None, {"_arm": "R8_LEGAL"}, {}, {}, None, None, None, 2, s + 1, "cpu")


def test_run_without_scene_seed_is_refused(tmp_path):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    TP.install(fb, TP.Probe("OWN", str(tmp_path)))
    out = fb.load_refcv8("c", "c")
    with pytest.raises(TP.ProbeRefused, match="without a preceding scene_seed"):
        fb.run_model8(out[0], None, {"_arm": "R8_LEGAL"}, {}, {}, None, None, None, 2, 5, "cpu")


def test_dump_is_paired_to_the_right_token(env):
    """The dumped g_tac row of a token equals the forward OWN made for THAT token (a swapped pairing would fail)."""
    z = np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz"))
    for i, t in enumerate(z["token"]):
        out = env["own"]["outs"][(0, str(t))]
        assert np.array_equal(z["g_tac"][i], out["g_tac"].float().numpy()[0])
        assert np.array_equal(z["target_latent"][i].shape, (32,))


# ---- SELF == OWN ------------------------------------------------------------------------------------------------------------------------
def test_self_is_bit_identical_to_own_and_the_force_really_fired(env):
    p, fb, _ = run(env, "SELF")
    assert same_plan(env["own"]["outs"], fb.outs)
    assert p.counts["self_forces"] == 2 * len(TN.TOKENS)
    for k in env["own"]["outs"]:                                   # also every dumped feed
        assert torch.equal(env["own"]["outs"][k]["g_tac"], fb.outs[k]["g_tac"])
    # control: the SAME machinery with a real force (a class that is not the model's own) DOES move the allocation
    pf, fbf, _ = run(env, "O-HYP", "O-HYP_ctl", gt=env["gt"])
    assert not all(torch.equal(env["own"]["outs"][k]["r8_hyp_alloc"], fbf.outs[k]["r8_hyp_alloc"]) for k in fbf.outs)


# ---- each arm's edit fires exactly once ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm,kw", [("SELF", {}), ("K-CUT", {"table": True}), ("K-SHUF", {"gt": True, "donor": True}), ("O-SHARP", {"donor": True}),
                                    ("O-HYP", {"gt": True}), ("O-GOAL2", {"gt": True}), ("O-ALL", {"gt": True})])
def test_each_arm_edit_fires_exactly_once_per_forward(env, arm, kw):
    args = {}
    if kw.get("gt"):
        args["gt"] = env["gt"]
    if kw.get("donor"):
        args["donor"] = env["own"]["dir"]
    if kw.get("table"):
        args["table"] = env["table"]
    p, fb, rec = run(env, arm, **args)                              # after_model refuses any count != the arm's declaration
    n = 2 * len(TN.TOKENS)
    c = p.counts
    assert c["tokens"] == n
    assert c["feed_edits"] == {"K-CUT": 9 * n, "K-SHUF": 10 * n}.get(arm, 0)
    assert c["goal_edits"] == (n if arm in ("O-GOAL2", "O-ALL") else 0)
    assert c["forced_lat3"] == (n if arm in ("O-SHARP", "O-HYP", "O-ALL") else 0)
    assert c["self_forces"] == (n if arm == "SELF" else 0)
    assert all(v["n_tokens"] == len(TN.TOKENS) for v in rec.values())
    if arm in ("O-HYP", "O-SHARP", "O-ALL"):
        assert c["readbacks_ok"] >= 2 * n
        assert all(fb.model._r8_force is None for _ in [0])         # C3


def test_an_unreachable_edit_is_refused_not_silent(env):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    pr = TP.Probe("K-CUT", os.path.join(env["d"], "unreach"), table=TP.load_const_table(env["table"]))
    TP.install(fb, pr)
    out = fb.load_refcv8("c", "c")
    del out[0].__dict__["_hook"]                                   # RED arm: the v3 hook shadow is gone -> the wrapper can never fire
    s = fb.scene_seed(0, "tok00")
    with pytest.raises(TP.ProbeRefused, match="fired hook=0"):
        fb.run_model8(out[0], None, {"_arm": "R8_LEGAL"}, {}, {}, None, None, None, 2, s, "cpu")


def test_a_force_that_is_not_consumed_is_refused(env):
    cfg, m = TN.build_model()
    fb = TN.FakeBridge(cfg, m)
    pr = TP.Probe("SELF", os.path.join(env["d"], "c3"))
    TP.install(fb, pr)
    out = fb.load_refcv8("c", "c")
    model = out[0]
    orig = model._r8_apply_force
    model._r8_apply_force = lambda o, b, dev: (o, None)           # RED arm: the consumer never clears the slot
    s = fb.scene_seed(0, "tok00")
    with pytest.raises(TP.ProbeRefused, match="C3"):
        fb.run_model8(model, None, {"_arm": "R8_LEGAL"}, {}, {}, None, None, None, 2, s, "cpu")
    model._r8_apply_force = orig


# ---- GT arms ---------------------------------------------------------------------------------------------------------------------------
def test_goal_oracle_reads_back_exactly_and_forced_class_equals_gt(env):
    p, fb, _ = run(env, "O-ALL", gt=env["gt"])
    g = TP.GT(env["gt"])
    z = np.load(os.path.join(env["d"], "O-ALL", "tac_O-ALL_s0.npz"))
    slot = int(z["slot2s"])
    for i, t in enumerate(z["token"]):
        r = g.row(str(t))
        assert np.array_equal(z["g_tac"][i][slot, :2], g.goal2[r].astype(np.float32))
        assert int(z["logp_lat3"][i].argmax()) == int(g.lat3[r]) and int(z["logp_lon6"][i].argmax()) == int(g.lon6[r])


def test_untagged_tokens_are_not_forced_and_are_counted(env):
    gt = TN.write_gt(os.path.join(env["d"], "gt_untag.npz"), untag=(1, 5))
    p, fb, _ = run(env, "O-ALL", "O-ALL_untag", gt=gt)
    assert p.counts["untagged_lat3"] == 4 and p.counts["untagged_lon6"] == 4 and p.counts["goal_untagged"] == 4
    assert p.counts["forced_lat3"] == 12 and p.counts["goal_edits"] == 12


def test_kshuf_feeds_equal_the_donors_bit_for_bit_and_marginals_are_exact(env):
    p, fb, _ = run(env, "K-SHUF", gt=env["gt"], donor=env["own"]["dir"])
    g = TP.GT(env["gt"])
    z = np.load(os.path.join(env["d"], "K-SHUF", "tac_K-SHUF_s0.npz"))
    o = np.load(os.path.join(env["own"]["dir"], "tac_OWN_s0.npz"))
    io = {str(t): i for i, t in enumerate(o["token"])}
    for i, t in enumerate(z["token"]):
        dt = g.donor[g.row(str(t))]
        for k in TP.FEED_NAMES:
            assert np.array_equal(z[k][i], o[k][io[dt]]), (t, k)
    for k in TP.FEED_NAMES:                                          # the multiset of fed rows == OWN's (a permutation: nothing is out of distribution)
        a = sorted(map(bytes, z[k].reshape(len(z["token"]), -1).astype(np.float32)))
        b = sorted(map(bytes, o[k].reshape(len(o["token"]), -1).astype(np.float32)))
        assert a == b


def test_derangement_is_valid_and_its_red_arm_fails():
    logs = list(TN.LOGS)
    pi = TP.derangement(list(TN.TOKENS), logs, 0)
    assert TP.check_derangement(list(TN.TOKENS), logs, pi)["fixed_points"] == 0
    assert pi == TP.derangement(list(TN.TOKENS), logs, 0)             # fixed (seed 0)
    bad = list(pi)
    bad[0] = TN.TOKENS[0]                                            # RED arm: a fixed point
    with pytest.raises(TP.ProbeRefused, match="C5"):
        TP.check_derangement(list(TN.TOKENS), logs, bad)
    same_log = list(TN.TOKENS)
    same_log[0], same_log[1] = TN.TOKENS[1], TN.TOKENS[0]            # RED arm: swapped within one log
    with pytest.raises(TP.ProbeRefused, match="C5"):
        TP.check_derangement(list(TN.TOKENS), logs, same_log)


# ---- the K-CUT check on the tiny build (D-1) -------------------------------------------------------------------------------------------------
def test_kcut_d1_plan_is_bit_identical_under_tactical_scaling_and_live_it_moves(env):
    _, fb0, _ = run(env, "K-CUT", "kc_d0", table=env["table"])
    p2, fb2, _ = run(env, "K-CUT", "kc_d2", table=env["table"], d1_scale=2.0)
    assert p2.d1 and sum(p2.d1["params_by_prefix"].values()) > 0
    assert same_plan(fb0.outs, fb2.outs)
    # control (LIVE): the same intervention on OWN moves the plan, so the K-CUT identity is not a vacuous truth
    _, fo2, _ = run(env, "OWN", "own_d2", gt=env["gt"], d1_scale=2.0)
    assert not same_plan(env["own"]["outs"], fo2.outs)


def test_kcut_d1_goes_red_when_one_feed_is_skipped(env, monkeypatch):
    """D-2 on the tiny build: leave ONE feed live under K-CUT -> D-1 must fail (for every feed that is live on this build)."""
    _, fb_live, _ = run(env, "OWN", "own_d2b", gt=env["gt"], d1_scale=2.0)
    n_red = 0
    for skip in TP.KCUT_FEEDS:
        orig = TP.Probe._replace

        def replace(self, name, ref, value, _skip=skip, _orig=orig):
            self.fires["feed:" + name] += 1
            self.counts["feed_edits"] += 1
            return ref.clone() if name == _skip else TP._tensor_like(self.torch, value, ref)
        monkeypatch.setattr(TP.Probe, "_replace", replace)
        # skip g_tac at the cache edit as well (it does not go through _replace under K-CUT)
        if skip == "g_tac":
            orig_hook = TP.Probe.on_hook

            def on_hook(self, out, cache, _o=orig_hook):
                keep = cache["g_tac"].clone()
                out = _o(self, out, cache)
                cache["g_tac"] = keep
                return out
            monkeypatch.setattr(TP.Probe, "on_hook", on_hook)
        _, fb_s, _ = run(env, "K-CUT", f"kc_skip_{skip}", table=env["table"], d1_scale=2.0)
        _, fb_0, _ = run(env, "K-CUT", f"kc_skip0_{skip}", table=env["table"])
        if not same_plan(fb_0.outs, fb_s.outs):
            n_red += 1
        monkeypatch.undo()
    assert n_red >= 1, "no skipped feed moved the plan: the D-1 check has no teeth on this build"


# ---- CLI --------------------------------------------------------------------------------------------------------------------------------
def test_cli_flag_is_mandatory_and_has_no_default(capsys):
    assert TP.main(["code_dir", "--", "--out", "x"]) == 2
    assert TP.main(["code_dir", "--xtac-arm", "BOGUS", "--", "--out", "x"]) == 2
    assert "mandatory" in capsys.readouterr().err


def test_arms_refuse_missing_inputs(tmp_path):
    for arm in ("K-SHUF", "O-HYP", "O-GOAL2", "O-ALL"):
        with pytest.raises(TP.ProbeRefused):
            TP.Probe(arm, str(tmp_path))
    with pytest.raises(TP.ProbeRefused):
        TP.Probe("K-CUT", str(tmp_path))
    with pytest.raises(TP.ProbeRefused):
        TP.Probe("O-SHARP", str(tmp_path))


def test_d1_prefixes_equal_wp7s_real_model_list():
    """PREREG_XTAC Amendment 3: the D-1 list IS WP7's TAC_PREFIXES (stack/tests/test_r10_l8_wiring.py), read by AST so the two cannot drift."""
    import ast
    import conftest as CF2
    src = os.path.join(CF2.ROOT, "stack", "tests", "test_r10_l8_wiring.py")
    if not os.path.exists(src):
        pytest.skip(f"WP7's test file is absent under {CF2.ROOT}")
    tree = ast.parse(open(src, encoding="utf-8").read())
    val = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(x, "id", "") == "TAC_PREFIXES" for x in n.targets)]
    assert len(val) == 1 and tuple(val[0]) == tuple(TP.D1_PREFIXES), (val, TP.D1_PREFIXES)


@pytest.mark.parametrize("arm", ["SELF", "O-ALL"])
def test_the_forced_constraint_is_built_on_the_models_device(arm):
    """MM 2026-12-12: the 2026-12-11 pod smoke died with 'cuda:0 and cpu'; every CPU test was blind to it. A model whose parameters sit on the ``meta`` device makes the mismatch visible without a GPU."""
    import types

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, device="meta"))
            self.cfg = types.SimpleNamespace(refcv8=types.SimpleNamespace(alloc_min_each=2))
            self.got = None

        def set_r8_force(self, **kw):
            self.got = kw

    pr = object.__new__(TP.Probe)
    pr.torch, pr.arm, pr.cur = torch, arm, {}
    pr.fires, pr.counts = {"force": 0}, {k: 0 for k in ("self_forces", "untagged_lat3", "untagged_lon6", "forced_lat3", "forced_lon6")}
    pr.gt = types.SimpleNamespace(row=lambda t: 0, lat3=np.array([1]), lon6=np.array([2]), six_s=True, cons4=np.array([[0.1, np.nan, 0.2, 0.3]]))
    m = M()
    pr._arm_force("tok", 0, m)
    assert m.got["cons"].device.type == "meta" and tuple(m.got["cons"].shape) == (1, 4) and m.got["min_alloc"] == 2
