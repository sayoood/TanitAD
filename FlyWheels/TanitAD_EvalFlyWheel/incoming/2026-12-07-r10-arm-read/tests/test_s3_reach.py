"""R10S3-READKIT / card sec. 6.3 C-REACH: code/r10_reach.py CHECKS["r10s3h"] / ["r10s3f"] (check_s3) on the REAL tiny L8-live RefCV3Model of the export (stack/tests/test_r10_l8_wiring.py's own builders),
reading the real decoder / model sources. Each check has a RED arm; A1's config and model FAIL it (the D8(c) pattern). Needs the export's stack (R10_EXPORT) and timm; skipped otherwise. Run the WHOLE file."""
import json
import os
import sys

import pytest

import r10_reach as RR

torch = pytest.importorskip("torch")
EXP = os.environ.get("R10_EXPORT", "")
needs_stack = pytest.mark.skipif(not (EXP and os.path.isfile(os.path.join(EXP, "stack", "tests", "test_r10_l8_wiring.py"))), reason="export stack not found (R10_EXPORT)")
STOP_ARGV = ["--arm", "hier", "--steps", "24956", "--stop-at-step", "21837", "--uplink-grad", "on"]


def _w():
    for p in (os.path.join(EXP, "stack", "tests"), os.path.join(EXP, "stack")):
        if p not in sys.path:
            sys.path.insert(0, p)
    pytest.importorskip("timm")
    import test_r10_l8_wiring as W
    return W


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    W = _w()
    from tanitad.refs import refcv10_hier as H
    from tanitad.refs import refcv10_tgp as G
    T = W.trainer()
    cfg0, m0 = W.build(T, 0)
    base = {k: v.clone() for k, v in m0.state_dict().items()}
    table = W.table_file(tmp_path_factory.mktemp("s3reach"))
    out = {"W": W, "H": H, "G": G, "base": base, "cfg0": cfg0, "m0": m0}
    for mode in ("live", "const"):
        args = W.l8_args(mode, table=table)
        _, m, _rec = W.l8_model(T, base, args)
        m.eval()
        argv = STOP_ARGV + ["--r10-hier-feed", mode] + (["--r10-hier-const", table[0], "--r10-hier-const-md5", table[1]] if mode == "const" else [])
        # the WRITER's layout (refc_v3_train.py `"r10_l8": {"tgp","hier","str"}`; refcv7_loader.py:563), not an invented top level
        out[mode] = (m, {"r10_l8": {"tgp": G.stamp(m, args), "hier": H.stamp(m, args)}, "argv": argv})
    return out


def _tf():
    return os.path.join(EXP, "stack", "tanitad", "__init__.py")


def _checks(arm, m, cfg, tree=None, **kw):
    kw.setdefault("tanitad_file", _tf())
    return RR.evaluate(arm, m, cfg, tree or EXP, **kw)


def _by(cs):
    return {c["name"]: c["ok"] for c in cs}


def _red(cs, *names):
    """exactly ``names`` are red."""
    b = _by(cs)
    return sorted(k for k, v in b.items() if not v) == sorted(names)


def test_s3_arms_have_a_check_registered_and_r10bev_still_refuses():
    assert RR.CHECKS["r10s3h"] is RR.check_s3h and RR.CHECKS["r10s3f"] is RR.check_s3f
    assert RR.CHECKS["r10scr"] is RR.check_scr and RR.CHECKS["r10wps"] is RR.check_wps and set(RR.CHECKS) == {"r10scr", "r10wps", "r10s3h", "r10s3f"}
    assert RR.verdict_of(RR.evaluate("r10bev", object(), {}, "x")) == "FAIL"


@needs_stack
@pytest.mark.parametrize("arm,mode", [("r10s3h", "live"), ("r10s3f", "const")])
def test_GREEN_every_check_passes_on_the_arms_own_built_model_and_config(rig, arm, mode):
    m, cfg = rig[mode]
    cs = _checks(arm, m, cfg)
    assert RR.verdict_of(cs) == "PASS", cs
    assert set(_by(cs)) == {"tree_is_arm_tree", "config_declares", "feed_declared", "uplink_declared", "heads_built", "built_feed_is_arms", "eval_mode", "goal_path_wired", "goal_feed_functional"}
    BATT = "/home/nvidia/r8ns/code/batt_r10_x"
    rem = {"remapped": {f: {"thor": "t", "local": "l", "source": "recorded override"} for f in ("--agent-join", "--join3d")}, "overrides_file": f"{BATT}/refcv8_eval_remap_devbox.json"}
    assert RR.verdict_of(_checks(arm, m, cfg, argv_remap=rem, battery_code=BATT)) == "PASS"


@needs_stack
@pytest.mark.parametrize("arm", ["r10s3h", "r10s3f"])
def test_RED_A1s_config_and_model_fail_the_s3_check(rig, arm):
    W = rig["W"]
    cs = _checks(arm, rig["m0"].eval(), {"argv": STOP_ARGV})                       # A1's build (no L8) with a config that declares nothing of L8
    b = _by(cs)
    assert RR.verdict_of(cs) == "FAIL"
    for k in ("config_declares", "feed_declared", "heads_built", "built_feed_is_arms"):
        assert b[k] is False, (k, cs)
    m, cfg = rig["live"]
    assert RR.verdict_of(_checks(arm, rig["m0"].eval(), cfg)) == "FAIL"           # the L8 config on an A1 model: the heads are not built
    assert RR.verdict_of(_checks(arm, m, {"argv": STOP_ARGV})) == "FAIL"           # an L8 model with A1's config: nothing declared


@needs_stack
def test_RED_each_mutation_turns_exactly_its_check_red_in_H(rig):
    m, cfg = rig["live"]
    sc = lambda **o: {**cfg, **o}      # noqa: E731
    l8 = lambda **o: sc(r10_l8={**cfg["r10_l8"], **o})      # noqa: E731
    # config
    assert _red(_checks("r10s3h", m, l8(tgp={**cfg["r10_l8"]["tgp"], "built": False})), "config_declares")
    assert _red(_checks("r10s3h", m, sc(argv=[t for t in cfg["argv"] if t != "--uplink-grad" and t != "on"])), "uplink_declared")
    assert _red(_checks("r10s3h", m, sc(argv=cfg["argv"][:-1] + ["const"])), "feed_declared")
    assert _red(_checks("r10s3h", m, l8(hier={**cfg["r10_l8"]["hier"], "feed": "const"})), "feed_declared")
    assert _red(_checks("r10s3h", m, l8(tgp={**cfg["r10_l8"]["tgp"], "n_params_head": cfg["r10_l8"]["tgp"]["n_params_head"] + 1})), "heads_built")
    assert _red(_checks("r10s3h", m, l8(tgp={**cfg["r10_l8"]["tgp"], "n_params_mod": cfg["r10_l8"]["tgp"]["n_params_mod"] + 1})), "heads_built")
    # build
    m.train()
    try:
        assert _red(_checks("r10s3h", m, cfg), "eval_mode")
    finally:
        m.eval()
    assert _red(_checks("r10s3h", m, cfg, tree="C:/some/other/tree"), "tree_is_arm_tree")
    old = m._r10_hier_feed
    m._r10_hier_feed = "const"
    try:
        assert _red(_checks("r10s3h", m, cfg), "built_feed_is_arms")
    finally:
        m._r10_hier_feed = old
    saved = m.r10_tgp
    del m.r10_tgp
    try:
        assert _red(_checks("r10s3h", m, cfg), "heads_built")
    finally:
        m.r10_tgp = saved


@needs_stack
def test_RED_source_wiring_each_deletion_turns_goal_path_wired_red(rig):
    m, cfg = rig["live"]
    mf, cf = rig["const"]
    dec = RR._src_of(m.core.decoder)
    mod = RR._src_of(m)
    assert RR.verdict_of(_checks("r10s3h", m, cfg, decoder_src=dec, model_src=mod)) == "PASS"
    muts = [("decoder_src", dec, "self.r10_goal_mod(i, q,", "self.r10_goal_modX(i, q,"), ("decoder_src", dec, "self.r10_goal_sel(x[:, :, int(_g10[\"slot\"])]", "self.r10_goal_selX(x[:, :, int(_g10[\"slot\"])]"),
            ("decoder_src", dec, "self._r10_goal = r8[\"tgp\"]", "self._r10_goal = None"), ("model_src", mod, "r8_feed[\"tgp\"] = {\"feed\": feed, \"slot\": self._r10_fan_slot()}", "pass"),
            ("model_src", mod, "feed = _r10tgp.resolve(self, mu, b_sc)", "feed = None")]
    for key, src, old, new in muts:
        assert src.count(old) == 1, old                         # the mutation targets one real line of the tip's source
        kw = {"decoder_src": dec, "model_src": mod, key: src.replace(old, new)}
        assert _red(_checks("r10s3h", m, cfg, **kw), "goal_path_wired"), old
    cmod = RR._src_of(mf)
    old = "_r10tgp.apply_teacher(mu, b_sc, _r10tgp.const_teacher("
    assert cmod.count(old) == 1
    assert RR.verdict_of(_checks("r10s3f", mf, cf, decoder_src=dec, model_src=cmod)) == "PASS"
    assert _red(_checks("r10s3f", mf, cf, decoder_src=dec, model_src=cmod.replace(old, "_r10tgp.apply_teacherX(mu, b_sc, _r10tgp.const_teacher(")), "goal_path_wired")


@needs_stack
def test_RED_F_must_be_const_and_H_must_be_live(rig):
    mh, ch = rig["live"]
    mf, cf = rig["const"]
    assert RR.verdict_of(_checks("r10s3f", mh, ch)) == "FAIL" and not _by(_checks("r10s3f", mh, ch))["built_feed_is_arms"]       # H's build offered to the F read
    assert RR.verdict_of(_checks("r10s3h", mf, cf)) == "FAIL" and not _by(_checks("r10s3h", mf, cf))["feed_declared"]
    b = _by(_checks("r10s3f", mf, {**cf, "argv": [t for t in cf["argv"] if t not in ("--r10-hier-const-md5",)]}))
    assert not b["built_feed_is_arms"]                           # the const table's md5 must be the argv's


@needs_stack
def test_RED_the_functional_goal_feed_check_has_teeth(rig):
    m, cfg = rig["live"]
    mf, cf = rig["const"]
    real = rig["G"]

    class Fake:
        TEACHER_ATTR = real.TEACHER_ATTR
        const_teacher = staticmethod(real.const_teacher)
        apply_teacher = staticmethod(real.apply_teacher)

        @staticmethod
        def resolve(model, mu, b):
            f = real.resolve(model, mu, b)
            return real.Feed(f.goal, f.b, torch.zeros_like(f.valid))               # an eval selector that feeds the no-goal row

    assert _red(_checks("r10s3h", m, cfg, tgp=Fake), "goal_feed_functional")

    class Fake2(Fake):
        @staticmethod
        def apply_teacher(mu, b, t):
            f = real.apply_teacher(mu, b, real.Teacher(gt=t.gt + 1.0, use_gt=torch.ones_like(t.use_gt), drop=torch.zeros_like(t.drop)))
            return f                                                                  # a "const" feed that is a goal

    assert _red(_checks("r10s3f", mf, cf, tgp=Fake2), "goal_feed_functional")
    assert RR.verdict_of(_checks("r10s3h", m, cfg, tgp=real)) == "PASS"
