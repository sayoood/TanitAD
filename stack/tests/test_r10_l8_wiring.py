"""refcv10 S3 / WP7: the L8 hierarchy wiring on the REAL tiny `RefCV3Model` (SPEC_REFCV10_S3.md sec. 2.1-2.4, sec. 8).

The rig is `_refcv8_rig`'s CPU build (DDIM control-space sampler, residual prior, F1-F6, agent slots + a stand-in BEV branch)
made A1-shaped: `--no-strategic`, `--graft-tac8-prior`, `--graft-behaviour-sel`, refcv8 with allocation + sub-scores, and a
2-layer behaviour decoder (A1's depth). Every L8 lever is attached through `RefCV3Model.r10_attach(args)` from a real argparse
namespace built with the WP2-WP4 modules' own `add_arguments`.

What is proven here, each claim with its control:
  * R10-H step 0 (A-1): an L8-live build loaded from an L8-off state reproduces the L8-off eval AND training forward bit for bit;
    moving ONE new gate goes RED.
  * D-1 on the real model: in `const`, scaling every tactical-head parameter by 2 leaves the planner surface (traj, sel_idx,
    anchor_traj, sel_score, sel_score_v3, u0_hat) bit-identical, in eval AND in training (where the label-derived teacher paths
    F3t / F6 / F7 are permuted too); in `live` the same intervention moves it. D-2: skipping ANY ONE of F1-F7 goes RED and the
    parametrised id names the feed.
  * G-LIVE reach (A-2 / C-3): a non-zero gradient on every new parameter tensor, and exact-0.0 controls (the `const` no-goal row,
    the L8-C-off build, the detached trunk under the strategic loss and the TGP NLL).
  * A mutation per insertion point that must go RED (the modulation line, the selection line, the head call, the ego read, the
    strategic detach, the un-freeze, the coin, every F feed, the bypass split).
  * B-1 / B-2 (man-TF on the real decoder inputs), C-1 / C-2 (the strategic layer reaches the plan only through the tactical
    layer), D-3 / D-4 (H == F parameters and random draws), MM Q-W4-3 (the strategic bearing frame against the E3 supervision).
  * DISCLOSED (measured, not a gate): under A1's `uplink_grad=True` the planner loss reaches the tactical latent through E7 in
    `live` and exactly not in `const`.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import inspect
import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
np = pytest.importorskip("numpy")
_HERE = Path(__file__).resolve().parent
_STACK = _HERE.parent
for _p in (str(_HERE), str(_STACK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _refcv8_rig as R  # noqa: E402
from tanitad.refs import refc  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv6_tactical as v6tac  # noqa: E402
from tanitad.refs import refcv8_conditioning as r8c  # noqa: E402
from tanitad.refs import refcv10_hier as H  # noqa: E402
from tanitad.refs import refcv10_str as S  # noqa: E402
from tanitad.refs import refcv10_tgp as G  # noqa: E402

FUT = 6                                   # future frames appended to the observed window (E-2 / A-5 mutate them)
PLAN_KEYS = ("traj", "sel_idx", "anchor_traj", "sel_score", "sel_score_v3", "u0_hat")
#: the tactical / strategic heads D-1 scales (NOT `tac_latent_proj`: F4's constant is its bias, MM Q-B; NOT the planner-side gates)
TAC_PREFIXES = ("tac_decoder_v6.", "phi_tac.", "lat_head_tac.", "lon_head_tac.", "tac_goal_head.", "tac_goal_tok_head.",
                "r10_tgp.", "str_goal_head.", "gstr_embed.", "gstr_film.", "nav_inj.", "nav_to_tac.", "nav_to_str.",
                "core.strategic.")


# ------------------------------------------------------------------------------------------------------------------------------ the rig
def trainer():
    return R.trainer()


def build(T, seed: int = 0, tac_layers: int = 2, plain_ctrl: bool = False):
    """A1-shaped tiny build (see the module docstring). L8 OFF: nothing of refcv10 is attached. ``plain_ctrl``: without F3 / F4
    (the sampler's plain layer loop, the second of the three modulation sites)."""
    from tanitad.refs.refc_agents import AgentSeamConfig
    fl = [f for f in R.F1_F6 if not (plain_ctrl and f in ("--f3-per-layer", "--f4-adaln"))]
    argv = ["--arm", "hier", "--sampler", "ddim", "--anchor-v0-conditioned", "--anchor-control-units", "alat",
            "--n-anchors", str(len(R.A_LON) * len(R.A_LAT)), "--ego-history", "--residual-prior", "ha0_ext_pose",
            "--no-strategic", "--out", "_r10_l8_rig_unused"] + fl
    args = T.build_parser().parse_args(argv)
    cfg = T._pin_trainer_cfg(T.v3.refc_v3_smoke_config(True), args)
    assert cfg.core.no_strategic
    cfg.tac_vocab_version = "v7.0"
    cfg.core.encoder = dc.replace(cfg.core.encoder, trunk="timm", trunk_name="resnet18.a1_in1k", trunk_pretrained=False,
                                  in_channels=3, image_size=64, image_width=None)
    cfg.core.agents = AgentSeamConfig(enable=True)
    cfg.core.decoder.cross_agent = True
    cfg.core.graft_tac8_prior = True
    cfg.core.graft_behaviour_sel = True
    cfg.tac_decoder_v6 = True
    cfg.tac_decoder_cfg = v6tac.TacticalDecoderConfig(d_model=32, n_layers=tac_layers, n_heads=4, ff_mult=2,
                                                      d_agent=int(cfg.core.decoder.d), d_bev=R.D_BEV, sources=("agent", "bev"))
    cfg.refcv8.enable = True
    cfg.refcv8.n_alloc = 8
    cfg.refcv8.alloc_emit = True
    cfg.refcv8.w_subscore = 0.5
    torch.manual_seed(seed)
    m = T.v3.RefCV3Model(cfg)
    m._perception = R.FakeBranch(R.D_BEV)
    with torch.no_grad():
        m.core.decoder.anchor_controls.copy_(R.grid())
    return cfg, m


def table_file(dirpath) -> tuple[str, str]:
    """A synthetic sealed const table (the pinned schema; values are arbitrary but valid marginals)."""
    lat8 = np.log(np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))
    arr = {"tac8_lat_logp": lat8, "tac8_lon_logp": lat8[::-1].copy(), "behaviour_valid": np.linspace(0.05, 0.9, H.N_BEHAV),
           "logp_lat3": np.log(np.array([0.2, 0.6, 0.2])), "logp_lon6": np.log(np.array([0.1, 0.3, 0.2, 0.2, 0.1, 0.1])),
           "cons_lat8": np.full((8, 2), 0.1), "cons_lon8": np.full((8, 2), -0.2), "goal2s_xy": np.array([11.0, 0.4])}
    b = H.table_bytes(arr, {"schema": H.SCHEMA, "source": "test_r10_l8_wiring synthetic"})
    p = Path(dirpath) / "r10_hier_const.json"
    p.write_bytes(b)
    return str(p), hashlib.md5(b).hexdigest()


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refcv8", action="store_true")
    ap.add_argument("--no-strategic", action="store_true")
    ap.add_argument("--v2-cache", default=None)
    ap.add_argument("--seed", type=int, default=0)
    G.add_arguments(ap)
    H.add_arguments(ap)
    S.add_arguments(ap)
    v3.add_r10_sit_mask_argument(ap)
    return ap


def l8_args(mode="live", table=None, tgp=True, man=True, stac=True, extra=()):
    a = ["--refcv8", "--no-strategic", "--v2-cache", "x"]
    if tgp:
        a += ["--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1"]
    if man:
        a += ["--r10-man-tf", "0.5,0.25"]
    if stac:
        a += ["--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-str-labels", "labels.zip", "--r10-str-labels-md5", "0" * 32]
    if mode is not None:
        a += ["--r10-hier-feed", mode]
    if mode == "const":
        a += ["--r10-hier-const", table[0], "--r10-hier-const-md5", table[1]]
    ns = parser().parse_args(a + list(extra))
    G.pin_args(ns)
    H.pin_args(ns)
    S.pin_args(ns)
    return ns


def l8_model(T, base_state, args, seed: int = 0):
    cfg, m = build(T, seed)
    m.load_state_dict(base_state)
    rec = m.r10_attach(args)
    m._test_args = args
    return cfg, m, rec


def twin(T, src):
    """A second model with ``src``'s build, attaches and EVERY value (a fresh build + load: a model that has run a training
    forward holds non-leaf tensors and cannot be deep-copied)."""
    _, m = build(T, 0)
    m.r10_attach(src._test_args)
    m._test_args = src._test_args
    m.load_state_dict(src.state_dict())
    return m


def batch(cfg, b: int = 4, seed: int = 1) -> dict:
    bt = R.batch(cfg, b=b, seed=seed)
    ph = bt["pose_hist"]
    w = ph.shape[1]
    t = torch.arange(w, w + FUT, dtype=torch.float32)
    fut = torch.zeros(b, FUT, 4)
    v = ph[:, -1, 3]
    fut[..., 3] = v[:, None]
    fut[..., 0] = v[:, None] * 0.1 * t[None]
    fut[..., 2] = ph[:, -1:, 2]
    bt["ego_poses"], bt["n_past"] = torch.cat([ph, fut], 1), w
    g = torch.Generator().manual_seed(seed + 100)
    bt["traj_tgt"] = torch.randn(b, 8, 4, generator=g) * 2.0 + torch.tensor([8.0, 0.0, 0.0, 0.0])
    bt["slot_valid"] = torch.ones(b, 8, dtype=torch.bool)
    bt["hyp"] = torch.tensor([0, 7, 13, -1, 5][:b])                  # joint ids lat3 * 6 + lon6; -1 = no GT hypothesis
    bt["cons"] = torch.randn(b, 4, generator=g) * 0.2
    bt["tf"] = torch.tensor([True, False, True, True, False][:b])
    tg = torch.tensor([[0.8, 0.6, 0.3], [1.0, 0.0, 0.5], [0.6, -0.8, 0.2], [0.0, 1.0, 0.1], [1.0, 0.0, 0.0]][:b])
    bt["r10_str_tgt"], bt["r10_str_bvalid"] = tg, torch.ones(b, dtype=torch.bool)
    bt["r10_str_dvalid"], bt["r10_str_label"] = torch.ones(b, dtype=torch.bool), torch.ones(b, dtype=torch.bool)
    return bt


def tgp_teacher(bt, use_gt=None, drop=None) -> G.Teacher:
    b = bt["traj_tgt"].shape[0]
    return G.Teacher(gt=bt["traj_tgt"][:, G.slot_for(4.0), :2].float(),
                     use_gt=torch.zeros(b, dtype=torch.bool) if use_gt is None else use_gt,
                     drop=torch.zeros(b, dtype=torch.bool) if drop is None else drop)


def fwd(cfg, m, bt, train: bool = False, seed: int = 2, teacher="pred", coin=None, r8t: bool = True, hyp=None, cons=None, tf=None):
    """ONE forward. Training: common random numbers (global seed + a FRESH `r8_gen`), the r8 teacher, the TGP teacher
    (`"pred"` = every row the prediction; a `Teacher`; None = none set) and the man-TF coin (all False when None)."""
    m.train(train)
    torch.manual_seed(seed)
    if train:
        m.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
        if r8t:
            m.set_r8_teacher(bt["hyp"] if hyp is None else hyp, bt["cons"] if cons is None else cons, bt["tf"] if tf is None else tf)
        if getattr(m, "r10_tgp", None) is not None and teacher is not None:
            m.set_r10_tgp_teacher(tgp_teacher(bt) if isinstance(teacher, str) else teacher)
        if getattr(m, "_r10_man_tf", None) is not None:
            m.set_r10_man_tf_coin(torch.zeros(bt["hyp"].shape[0], dtype=torch.bool) if coin is None else coin)
    with (torch.enable_grad() if train else torch.no_grad()):
        return m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=cfg.core.decoder.diffusion_steps,
                 ego_poses=bt["ego_poses"], ego_n_past=bt["n_past"])


def same(a: dict, b: dict, keys=PLAN_KEYS) -> list[str]:
    """-> the keys that DIFFER (bit level)."""
    return [k for k in keys if not torch.equal(a[k], b[k])]


def warm(m, seed: int = 7, scale: float = 0.3) -> None:
    """Give every zero-init PLANNER-side gate (and the strategic FiLM) a non-zero value, so a feed that reaches the plan MOVES it.
    Without this every graft is the identity at init and D-1 / D-2 / C-1 would pass vacuously."""
    g = torch.Generator().manual_seed(seed)
    dec = m.core.decoder
    mods = [dec.tac8_lat_to_anchor, dec.tac8_lon_to_anchor, m.tac_behaviour_gate_v6, dec.r8_mod, dec.r8_sel, dec.tgt_film,
            m.gstr_film, getattr(dec, "r10_goal_mod", None), getattr(dec, "r10_goal_sel", None)]
    with torch.no_grad():
        for mod in mods:
            if mod is None:
                continue
            for p in mod.parameters():
                p.copy_(scale * torch.randn(p.shape, generator=g))
        m.goal_gate.fill_(0.7)


def scale_tactical(m, f: float = 2.0) -> int:
    n = 0
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith(TAC_PREFIXES):
                p.mul_(f)
                n += 1
    return n


@pytest.fixture(scope="module")
def T():
    return trainer()


@pytest.fixture(scope="module")
def base(T):
    cfg, m0 = build(T, 0)
    return cfg, m0, {k: v.clone() for k, v in m0.state_dict().items()}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    return table_file(tmp_path_factory.mktemp("r10tab"))


# ------------------------------------------------------------------------------------------------------------------------------ build / OFF
def test_import_cycle_resolves_in_either_order():
    """`refcv10_tgp` imports `refc_v3` and `refc_v3` imports it back: a fresh interpreter must import them in BOTH orders."""
    for first, second in (("refcv10_tgp", "refc_v3"), ("refc_v3", "refcv10_tgp")):
        code = (f"import sys; sys.path.insert(0, {str(_STACK)!r}); "
                f"import tanitad.refs.{first}; import tanitad.refs.{second} as M; "
                "from tanitad.refs import refc_v3 as v; assert v._r10tgp.HEAD_ATTR == 'r10_tgp'; print('ok')")
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=300,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
        assert r.returncode == 0 and r.stdout.strip().endswith("ok"), (first, r.stderr[-2000:])


def test_off_args_attach_nothing_and_change_nothing(T, base):
    cfg, m0, st = base
    _, m = build(T, 0)
    m.load_state_dict(st)
    ns = parser().parse_args([])
    assert m.r10_attach(ns) == {}
    assert getattr(m, "r10_tgp", None) is None and getattr(m.core.decoder, "r10_goal_mod", None) is None
    assert not any(hasattr(m, a) for a in (H.FEED_ATTR, H.TF_ATTR, S.FLAG_ATTR)) and getattr(m, "_r10_sit_mask", None) is None
    assert "r10" not in m.provenance_roles() and "r10_tgp" not in v3.param_breakdown_v3(m)
    assert set(m.state_dict()) == set(st)
    bt = batch(cfg)
    assert same(fwd(cfg, m0, bt), fwd(cfg, m, bt)) == []
    assert "r10_tgp_mu" not in fwd(cfg, m, bt) and "r10_goal2s_fed" not in fwd(cfg, m, bt)


def test_attach_builds_every_declared_module_and_the_gdvb_checks_pass(T, base, table):
    cfg, _m0, st = base
    for mode in ("live", "const"):
        args = l8_args(mode, table)
        _, m, rec = l8_model(T, st, args)
        assert set(rec) == {"r10_tgp", "r10_hier", "r10_str"}
        dec = m.core.decoder
        assert isinstance(m.r10_tgp, G.TacticalGoalPoint) and len(dec.r10_goal_mod.proj) == len(dec.layers)
        assert m._r10_fan_slot() == list(dec.anchor_horizons).index(40) == G.slot_for(4.0)
        for chk in (G.dvb_check, G.dvb_check_weight, G.dvb_check_t, G.dvb_check_tf, G.dvb_check_drop, H.dvb_check, H.dvb_check_tf,
                    S.dvb_check, S.dvb_check_weight, v3.r10_sit_mask_dvb_check):
            assert chk(m, args) == [], (mode, chk.__name__, chk(m, args))
        new = sorted(set(m.state_dict()) - set(st))
        assert new and all(k.startswith(G.KEY_PREFIXES) for k in new), new[:5]       # the WP5 union exemption's declared prefixes
        assert set(st) <= set(m.state_dict())                                          # L8-C adds NO key (sec. 2.3)
        roles = m.provenance_roles()
        v6tac.assert_situation_tokens_are_targets_only(roles)
        assert "r10_tgp_mu" in roles["goal"] and roles["r10"]["hier_feed"] == mode and roles["r10"]["strategic_tac"]
        assert v3.param_breakdown_v3(m)["r10_tgp"] == sum(p.numel() for p in m.r10_tgp.parameters())
        bd = v3.param_breakdown_v3(m)
        assert sum(v for k, v in bd.items() if k != "total") <= bd["total"]


def test_attach_refusals(T, base, table):
    cfg, _m0, st = base
    _, m = build(T, 0)
    m.r8_enabled = False                                                   # a build without the refcv8 seams
    with pytest.raises(ValueError, match="refcv8"):
        m.r10_attach(l8_args("live", table, man=False, stac=False))
    _, m, _ = l8_model(T, st, l8_args("const", table))
    m.core.decoder.anchor_withheld_bank = "pred"                           # an unlisted tactical road into the plan
    with pytest.raises(ValueError, match="withheld"):
        fwd(cfg, m, batch(cfg))
    _, m, _ = l8_model(T, st, l8_args("live", table))
    bt = batch(cfg)
    m.eval()
    with pytest.raises(ValueError, match="pose window"):
        with torch.no_grad():
            m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=cfg.core.decoder.diffusion_steps)


# ------------------------------------------------------------------------------------------------------------------------------ A-1: R10-H step 0
def test_R10H_step0_is_the_L8_off_forward_bit_for_bit_and_one_moved_gate_goes_red(T, base, table):
    cfg, m0, st = base
    _, m1, _ = l8_model(T, st, l8_args("live", table))
    bt = batch(cfg)
    assert same(fwd(cfg, m0, bt), fwd(cfg, m1, bt)) == []
    assert same(fwd(cfg, m0, bt, train=True), fwd(cfg, m1, bt, train=True, teacher="pred")) == []
    # teacher-forced GT goals and dropped rows are ALSO the identity at step 0 (the modulation and gamma_goal are zero-init)
    tch = tgp_teacher(bt, use_gt=torch.tensor([True, False, True, False]), drop=torch.tensor([False, False, True, False]))
    assert same(fwd(cfg, m0, bt, train=True), fwd(cfg, m1, bt, train=True, teacher=tch)) == []
    for gate in ("gamma", "mod"):                                         # RED: one new gate moved
        m2 = twin(T, m1)
        with torch.no_grad():
            if gate == "gamma":
                m2.core.decoder.r10_goal_sel.gamma.fill_(0.5)
            else:
                m2.core.decoder.r10_goal_mod.proj[0].weight.normal_(0.0, 0.5)
        assert same(fwd(cfg, m0, bt), fwd(cfg, m2, bt)) != [], gate


# ------------------------------------------------------------------------------------------------------------------------------ D-1 / D-2
def _pair(T, st, mode, table):
    cfg, m, _ = l8_model(T, st, l8_args(mode, table))
    warm(m)
    m2 = twin(T, m)
    assert scale_tactical(m2) > 20
    return cfg, m, m2


def test_D1_const_ignores_every_tactical_head_and_live_does_not_eval(T, base, table):
    cfg, _m0, st = base
    bt = batch(cfg)
    cfg, m, m2 = _pair(T, st, "const", table)
    a, b = fwd(cfg, m, bt), fwd(cfg, m2, bt)
    assert same(a, b) == []
    assert not torch.equal(a["r10_tgp_mu"], b["r10_tgp_mu"]) and not torch.equal(a["tacv6_lat_logits"], b["tacv6_lat_logits"])
    assert "r10_goal2s_fed" in a and not torch.equal(a["goal_point_tac"], b["goal_point_tac"])     # the goal node still moves
    cfg, m, m2 = _pair(T, st, "live", table)
    assert {"sel_score", "sel_score_v3", "anchor_traj"} <= set(same(fwd(cfg, m, bt), fwd(cfg, m2, bt)))


def test_D1_const_ignores_the_tactical_heads_and_every_hierarchy_label_path_in_training(T, base, table):
    """Training adds the label-derived feeds: the r8 teacher (F3t), the man-TF GT posterior (F7) and the TGP teacher (F6).
    In const, scaling the tactical heads AND permuting every teacher leaves the planner bit-identical; in live it does not."""
    cfg, _m0, st = base
    bt = batch(cfg)
    coin = torch.tensor([True, True, False, True])
    t1 = tgp_teacher(bt, use_gt=torch.tensor([True, False, True, True]))
    hyp2, cons2 = bt["hyp"].roll(1, 0), bt["cons"].roll(1, 0)
    t2 = G.Teacher(gt=t1.gt.roll(1, 0) + 3.0, use_gt=~t1.use_gt, drop=torch.tensor([False, True, False, False]))
    for mode, want_same in (("const", True), ("live", False)):
        cfg, m, m2 = _pair(T, st, mode, table)
        a = fwd(cfg, m, bt, train=True, teacher=t1, coin=coin)
        b = fwd(cfg, m2, bt, train=True, teacher=t2, coin=~coin, hyp=hyp2, cons=cons2, tf=~bt["tf"])
        assert (same(a, b) == []) is want_same, (mode, same(a, b))


def _identity_mutation(name, mp, training: bool = False):
    if name == "F6" and training:
        store = {}
        real_set = v3.RefCV3Model.set_r10_tgp_teacher

        def set_and_keep(self, t):
            store["t"] = t
            real_set(self, t)
        mp.setattr(v3.RefCV3Model, "set_r10_tgp_teacher", set_and_keep)
        mp.setattr(G, "const_teacher", lambda b, device="cpu": store["t"])
        return
    if name == "F1":
        mp.setattr(H, "feed_tac8", lambda la, lo, mode, table: (la, lo))
    elif name == "F2":
        mp.setattr(H, "feed_behaviour", lambda v, mode, table: v)
    elif name == "F3":
        mp.setattr(H, "feed_r8", lambda r8, mode, table: r8)
    elif name == "F4":
        mp.setattr(H, "feed_target_latent", lambda lat, mode, const: lat)
    elif name == "F5":
        mp.setattr(H, "feed_goal2s", lambda g2, mode, table: g2)
    elif name == "F6":
        mp.setattr(G, "const_teacher", lambda b, device="cpu": G.Teacher(torch.zeros(b, 2), torch.zeros(b, dtype=torch.bool),
                                                                       torch.zeros(b, dtype=torch.bool)))
    elif name == "F3t":
        real = H.feed_r8

        def keep_teacher(r8, mode, table):
            out = real(r8, mode, table)
            if out is not r8 and r8 is not None:
                out = dict(out, **{k: r8[k] for k in H.TEACHER_KEYS if k in r8})
            return out
        mp.setattr(H, "feed_r8", keep_teacher)
    elif name == "F7":
        real = H.man_tf_posterior
        mp.setattr(H, "man_tf_posterior", lambda r8, hyp, coin, *, training, mode=None, tac8=None:
                   real(r8, hyp, coin, training=training, mode=None, tac8=tac8))
    else:
        raise KeyError(name)


@pytest.mark.parametrize("feed", ["F1", "F2", "F3", "F4", "F5", "F6"])
def test_D2_red_skipping_one_feed_breaks_D1_in_eval(T, base, table, feed, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    cfg, m, m2 = _pair(T, st, "const", table)
    assert same(fwd(cfg, m, bt), fwd(cfg, m2, bt)) == []                 # the unmutated control passes on the SAME pair
    with monkeypatch.context() as mp:
        _identity_mutation(feed, mp)
        moved = same(fwd(cfg, m, bt), fwd(cfg, m2, bt))
    assert moved, f"{feed} skipped and D-1 still passes: the mutation did not reach the plan"


@pytest.mark.parametrize("feed", ["F3t", "F6", "F7"])
def test_D2_red_skipping_a_label_path_breaks_D1_in_training(T, base, table, feed, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    coin = torch.tensor([True, True, False, True])
    t1 = tgp_teacher(bt, use_gt=torch.tensor([True, True, True, False]))
    t2 = G.Teacher(gt=t1.gt.roll(1, 0) + 3.0, use_gt=t1.use_gt, drop=t1.drop)
    cfg, m, _m2 = _pair(T, st, "const", table)
    kw2 = dict(teacher=t2, coin=coin, hyp=bt["hyp"].roll(1, 0), cons=bt["cons"].roll(1, 0))
    assert same(fwd(cfg, m, bt, train=True, teacher=t1, coin=coin), fwd(cfg, m, bt, train=True, **kw2)) == []
    with monkeypatch.context() as mp:
        _identity_mutation(feed, mp, training=True)
        moved = same(fwd(cfg, m, bt, train=True, teacher=t1, coin=coin), fwd(cfg, m, bt, train=True, **kw2))
    assert moved, f"{feed} skipped and the training plan still ignores the label paths"


def test_D3_D4_parameters_and_random_draws_identical_H_vs_F(T, base, table):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, mh, _ = l8_model(T, st, l8_args("live", table))
    _, mf, _ = l8_model(T, st, l8_args("const", table))
    assert v3.param_breakdown_v3(mh) == v3.param_breakdown_v3(mf)
    assert [(n, tuple(p.shape)) for n, p in mh.named_parameters()] == [(n, tuple(p.shape)) for n, p in mf.named_parameters()]
    assert all(torch.equal(a, b) for a, b in zip(mh.state_dict().values(), mf.state_dict().values()))      # same init, same values
    states = []
    for m in (mh, mf):
        fwd(cfg, m, bt, train=True, teacher=tgp_teacher(bt, use_gt=torch.tensor([True, False, True, True])),
            coin=torch.tensor([True, False, True, True]))
        states.append((torch.get_rng_state(), m.core.decoder.r8_gen.get("cpu").get_state()))
    assert torch.equal(states[0][0], states[1][0]) and torch.equal(states[0][1], states[1][1])


# ------------------------------------------------------------------------------------------------------------------------------ A-2 / C-3: gradient reach
def _losses(m, out, bt, which=("nll", "str", "plan", "tac")) -> torch.Tensor:
    extra, tot = {}, out["traj"].new_zeros(())
    if "nll" in which:
        tot = tot + G.loss_term(m, out["r10_tgp_mu"], out["r10_tgp_b"], bt["traj_tgt"], bt["slot_valid"], extra)
    if "str" in which:
        tot = tot + S.loss_term(m, out, bt, torch.device("cpu"), extra)
    if "tac" in which:
        # the trainer's tactical CE on z_tac (lat head; a fixed class as the stand-in label): the road by which the E4 FiLM
        # (gstr_film) trains -- the planner alone cannot reach it at step 0, E7's tgt_film being zero-init
        lat = m.lat_head_tac(out["z_tac"])
        tot = tot + torch.nn.functional.cross_entropy(lat, torch.zeros(lat.shape[0], dtype=torch.long))
    if "plan" in which:
        tgt = bt["traj_tgt"][:, :, :2]
        fan_err = (out["anchor_traj"] - tgt[:, None]).norm(dim=-1).mean(-1)
        tot = tot + (out["traj"] - tgt).abs().mean() + fan_err.mean() * 0.1 + v3.selection_ce(out["sel_score_v3"], fan_err.detach())
        # F3 cascade (`--f3-per-layer`): each stage emits its own (conf, du) and the hand-off between stages is DETACHED, so the
        # earlier layers train ONLY through their own stage loss -- the trainer's per-layer term, mirrored here.
        dec = m.core.decoder
        for c in getattr(dec, "_last_layer_conf", None) or ():
            tot = tot + c.float().mean() * 0.01
        for d in getattr(dec, "_last_layer_du", None) or ():
            tot = tot + d.float().abs().mean() * 0.1
    return tot


def _grad_abs(m, prefix: str) -> dict[str, float]:
    return {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in m.named_parameters() if n.startswith(prefix)}


def test_A2_C3_every_new_parameter_gets_a_nonzero_gradient_and_the_controls_read_exactly_zero(T, base, table):
    cfg, _m0, st = base
    bt = batch(cfg)
    tch = tgp_teacher(bt, use_gt=torch.tensor([True, False, True, False]), drop=torch.tensor([False, False, False, True]))
    _, m, _ = l8_model(T, st, l8_args("live", table))
    out = fwd(cfg, m, bt, train=True, teacher=tch, coin=torch.tensor([True, False, True, True]))
    _losses(m, out, bt).backward()
    for pre in ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.", "str_goal_head.", "gstr_film.",
                "core.strategic.", "nav_to_str."):
        g = _grad_abs(m, pre)
        assert g and all(v > 0.0 for v in g.values()), (pre, {k: v for k, v in g.items() if v == 0.0})
    # ⚠ gstr_embed reads EXACTLY 0.0 at step 0 by construction (gstr_film is zero-init, so d(z_tac)/d(gcond) = 0): structural, not dead
    assert set(_grad_abs(m, "gstr_embed.").values()) == {0.0}
    assert out["r10_man_tf_frac"] > 0 and 0.0 < float(out["r10_tgp_valid_frac"]) < 1.0
    # ... and it goes live as soon as the FiLM is non-zero
    _, m, _ = l8_model(T, st, l8_args("live", table))
    with torch.no_grad():
        m.gstr_film.weight.normal_(0.0, 0.3)
    _losses(m, fwd(cfg, m, bt, train=True, teacher=tch), bt).backward()
    assert all(v > 0.0 for v in _grad_abs(m, "gstr_embed.").values())
    # EXACT-ZERO control 1: const = the no-goal row on every row -> the modulation and gamma_goal receive exactly 0.0
    _, m, _ = l8_model(T, st, l8_args("const", table))
    _losses(m, fwd(cfg, m, bt, train=True, teacher=tch), bt).backward()
    assert set(_grad_abs(m, "core.decoder.r10_goal_mod.").values()) == {0.0}
    assert set(_grad_abs(m, "core.decoder.r10_goal_sel.").values()) == {0.0}
    assert all(v > 0.0 for v in _grad_abs(m, "r10_tgp.").values())                  # the head still trains in R10-F (losses kept)
    # EXACT-ZERO control 2: L8-C off -> the strategic modules stay declared, frozen, gradient-free
    _, m, _ = l8_model(T, st, l8_args("live", table, stac=False))
    _losses(m, fwd(cfg, m, bt, train=True, teacher=tch), bt, which=("nll", "plan", "tac")).backward()
    for pre in ("str_goal_head.", "gstr_film.", "gstr_embed.", "core.strategic."):
        assert set(_grad_abs(m, pre).values()) == {0.0}, pre
    assert "str_goal_head" in m._bypass_declared


def test_the_strategic_loss_and_the_tgp_nll_never_reach_the_trunk_and_the_detach_mutation_goes_red(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    for which, detach_on in ((("str",), True), (("nll",), True), (("str",), False)):
        _, m, _ = l8_model(T, st, l8_args("live", table))
        if not detach_on:
            m.core._r10_str_detach = False                                  # RED: the strategic context reads the trunk attached
        _losses(m, fwd(cfg, m, bt, train=True), bt, which=which).backward()
        trunk = _grad_abs(m, "core.encoder.")
        assert trunk
        assert (set(trunk.values()) == {0.0}) is detach_on, (which, detach_on)


def test_RED_reopen_mutation_the_strategic_modules_stay_frozen(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    monkeypatch.setattr(v3.RefCV3Model, "r10_open_strategic_tac", lambda self: ())       # the un-freeze deleted
    _, m, _ = l8_model(T, st, l8_args("live", table))
    _losses(m, fwd(cfg, m, bt, train=True), bt).backward()
    assert set(_grad_abs(m, "str_goal_head.").values()) == {0.0}                 # C-3 would read RED


# ------------------------------------------------------------------------------------------------------------------------------ A-3: mutations of the insertion points
def _shift_goal_rows(cfg, m, bt, dmu: float = 5.0, keys=("sel_score_v3", "anchor_traj")) -> int:
    """The reach intervention: the head's goal +5 m (a forward hook on the TGP) -> rows whose ``keys`` (default: the ranked score
    and the emitted fan) moved."""
    a = fwd(cfg, m, bt)
    h = m.r10_tgp.register_forward_hook(lambda _m, _i, o: (o[0] + dmu, o[1]))
    try:
        b = fwd(cfg, m, bt)
    finally:
        h.remove()
    moved = torch.zeros(a["traj"].shape[0], dtype=torch.bool)
    for k in keys:
        moved |= (a[k].float() - b[k].float()).abs().flatten(1).amax(1) > 0
    return int(moved.sum())


def test_A3_red_the_modulation_line_the_selection_line_and_the_head_call(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    tch = tgp_teacher(bt, use_gt=torch.tensor([True, False, True, False]))

    def grads():
        _, m, _ = l8_model(T, st, l8_args("live", table))
        _losses(m, fwd(cfg, m, bt, train=True, teacher=tch), bt).backward()
        return (sum(_grad_abs(m, "core.decoder.r10_goal_mod.").values()), sum(_grad_abs(m, "core.decoder.r10_goal_sel.").values()),
                sum(_grad_abs(m, "r10_tgp.").values()))

    def reach():
        _, m, _ = l8_model(T, st, l8_args("live", table))
        warm(m)
        return _shift_goal_rows(cfg, m, bt)

    g_mod, g_sel, g_head = grads()
    assert g_mod > 0 and g_sel > 0 and g_head > 0 and reach() >= 1                       # the unmutated control
    with monkeypatch.context() as mp:                                                     # delete the modulation line
        mp.setattr(refc.AnchoredDiffusionDecoder, "_r10_goal_apply", lambda self, i, q, x: q)
        assert grads()[0] == 0.0
    with monkeypatch.context() as mp:                                                     # delete the selection append
        mp.setattr(G.GoalSelection, "forward", lambda self, x_tg, feed: torch.zeros(x_tg.shape[:2]) * self.gamma.detach())
        assert grads()[1] == 0.0
    with monkeypatch.context() as mp:                                                     # both: the goal reaches nothing
        mp.setattr(refc.AnchoredDiffusionDecoder, "_r10_goal_apply", lambda self, i, q, x: q)
        mp.setattr(G.GoalSelection, "forward", lambda self, x_tg, feed: torch.zeros(x_tg.shape[:2]))
        assert reach() == 0
    with monkeypatch.context() as mp:                                                     # the head call replaced by a constant
        mp.setattr(G, "predict", lambda head, a, ap, bv, bp, cond: (torch.zeros(a.shape[0], 2), torch.ones(a.shape[0], 2)))
        assert grads()[2] == 0.0 and reach() == 0


def _site_lines() -> dict[str, int]:
    """The three `q = self._r10_goal_apply(` lines of refc.py, by the function that holds them (read off the source)."""
    out = {}
    for fn, names in ((refc.AnchoredDiffusionDecoder._decode, ("decode",)),
                      (refc.AnchoredDiffusionDecoder._decode_ctrl, ("ctrl_plain", "ctrl_cascade"))):
        src, start = inspect.getsourcelines(fn)
        hits = [start + k for k, ln in enumerate(src) if "q = self._r10_goal_apply(" in ln]
        assert len(hits) == len(names), (fn.__name__, hits)
        out.update(zip(names, hits))
    return out


def _only_sites(mp, keep: set) -> dict:
    """Mutation: the modulation runs ONLY at the call sites in ``keep`` (a deleted line everywhere else). -> per-site call counts."""
    real = refc.AnchoredDiffusionDecoder._r10_goal_apply
    calls: dict = {}

    def gated(self, i, q, x):
        ln = sys._getframe(1).f_lineno
        calls[ln] = calls.get(ln, 0) + 1
        return real(self, i, q, x) if ln in keep else q
    mp.setattr(refc.AnchoredDiffusionDecoder, "_r10_goal_apply", gated)
    return calls


@pytest.mark.parametrize("plain", [False, True], ids=["A1_cascade_adaln", "plain_ctrl"])
def test_A3_each_modulation_site_alone_carries_the_goal_and_deleting_it_goes_red(T, table, plain, monkeypatch):
    """Per INSERTION POINT (sec. 2.1): with the selection term zeroed and every OTHER site deleted, the goal shift still moves
    this site's output; deleting this site too -> nothing moves (RED). The A1 build runs the classifier pass (`_decode`) and
    the F3/F4 sampler loop; the plain build runs `_decode` and the plain sampler loop. ⚠ MEASURED: on these DDIM builds the
    classifier pass's outputs (`anchor_logits`, `offset`) are NOT read by the emitted plan; the sampler sites carry the goal
    into the plan and the ranked score."""
    cfg, m = build(T, 0, plain_ctrl=plain)
    m.r10_attach(l8_args("live", table, man=False, stac=False))
    warm(m)
    with torch.no_grad():
        m.core.decoder.r10_goal_sel.gamma.zero_()
    bt = batch(cfg)
    lines = _site_lines()
    want = ("decode", "ctrl_plain") if plain else ("decode", "ctrl_cascade")
    absent = "ctrl_cascade" if plain else "ctrl_plain"
    obs = {"decode": ("anchor_logits", "offset"), "ctrl_plain": ("sel_score_v3", "anchor_traj"),
           "ctrl_cascade": ("sel_score_v3", "anchor_traj")}
    every = ("anchor_logits", "offset", "sel_score_v3", "anchor_traj", "traj")
    with monkeypatch.context() as mp:                                      # census: which sites this build runs
        calls = _only_sites(mp, set(lines.values()))
        assert _shift_goal_rows(cfg, m, bt) >= 1
    assert all(calls.get(lines[w], 0) > 0 for w in want) and calls.get(lines[absent], 0) == 0, (calls, lines)
    for site in want:
        with monkeypatch.context() as mp:
            _only_sites(mp, {lines[site]})
            assert _shift_goal_rows(cfg, m, bt, keys=obs[site]) >= 1, f"site {site} alone does not carry the goal"
        with monkeypatch.context() as mp:                                    # RED: this site deleted, the other kept
            _only_sites(mp, {lines[w] for w in want if w != site})
            assert _shift_goal_rows(cfg, m, bt, keys=obs[site]) == 0, f"deleting site {site} left its output moving"
    with monkeypatch.context() as mp:
        _only_sites(mp, set())                                               # RED: every site deleted
        assert _shift_goal_rows(cfg, m, bt, keys=every) == 0


def test_A3_red_the_feed_key_and_the_silent_drop_guard(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("live", table, man=False, stac=False))
    warm(m)
    assert _shift_goal_rows(cfg, m, bt) >= 1
    real = v3.RefCV3Model._r10_scene_feeds

    def no_key(self, *a, **k):
        lat, lon, vb, r8 = real(self, *a, **k)
        return lat, lon, vb, {kk: vv for kk, vv in r8.items() if kk != "tgp"}
    with monkeypatch.context() as mp:                                       # RED: the feed key never set -> the goal reaches nothing
        mp.setattr(v3.RefCV3Model, "_r10_scene_feeds", no_key)
        assert _shift_goal_rows(cfg, m, bt) == 0
    with monkeypatch.context() as mp:                                       # a goal feed with no module to read it: REFUSED, not dropped
        mp.setattr(m.core.decoder, "r10_goal_mod", None)
        with pytest.raises(ValueError, match="SILENTLY DROPPED"):
            fwd(cfg, m, bt)


def test_A4_the_fed_goal_follows_the_teacher_rows_and_eval_feeds_the_prediction(T, base, table):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("live", table))
    use, drop = torch.tensor([True, False, True, False]), torch.tensor([False, False, True, True])
    out = fwd(cfg, m, bt, train=True, teacher=tgp_teacher(bt, use_gt=use, drop=drop))
    fed, gt, mu = out["r10_tgp_goal_fed"], bt["traj_tgt"][:, G.slot_for(4.0), :2], out["r10_tgp_mu"].detach()
    assert torch.equal(fed[0], gt[0]) and torch.equal(fed[1], mu[1]) and torch.equal(fed[2], torch.zeros(2)) and torch.equal(fed[3], torch.zeros(2))
    assert abs(float(out["r10_tgp_tf_frac"]) - 0.25) < 1e-9 and abs(float(out["r10_tgp_valid_frac"]) - 0.5) < 1e-9
    ev = fwd(cfg, m, bt)
    assert torch.equal(ev["r10_tgp_goal_fed"], ev["r10_tgp_mu"]) and float(ev["r10_tgp_valid_frac"]) == 1.0
    # the coin itself (the module's binomial schedule test is test_r10_tgp.py A-4); here: the realised rate reaches the model
    tch = G.before_forward(torch.Generator().manual_seed(3), bt["traj_tgt"].repeat(64, 1, 1), bt["slot_valid"].repeat(64, 1), 0, 10,
                           1.0, 0.5, 0.1, G.slot_for(4.0))
    assert abs(float(tch.use_gt.float().mean()) - 1.0) < 1e-9 and 0.0 < float(tch.drop.float().mean()) < 0.3


def test_A5_the_ego_read_is_future_blind_and_its_mutation_goes_red(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("live", table))
    bt2 = dict(bt)
    ep = bt["ego_poses"].clone()
    ep[:, bt["n_past"]:] = torch.randn(ep[:, bt["n_past"]:].shape) * 50.0
    bt2["ego_poses"] = ep
    keys = PLAN_KEYS + ("r10_tgp_mu",)
    assert same(fwd(cfg, m, bt), fwd(cfg, m, bt2), keys) == []
    real = G.ego_condition
    monkeypatch.setattr(G, "ego_condition", lambda poses, n_past, dt: real(poses, poses.shape[1], dt))   # RED: reads the whole window
    assert "r10_tgp_mu" in same(fwd(cfg, m, bt), fwd(cfg, m, bt2), keys)


# ------------------------------------------------------------------------------------------------------------------------------ B-1 / B-2 / B-3 (L8-B on the real decoder)
def _decoder_inputs(cfg, m, bt, **kw):
    seen = {}

    def pre(_mod, args, kwargs):
        seen["r8"], seen["lat"], seen["lon"] = kwargs.get("r8"), kwargs.get("tac_lat_prior"), kwargs.get("tac_lon_prior")
    h = m.core.decoder.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        fwd(cfg, m, bt, **kw)
    finally:
        h.remove()
    return seen


def _b1(cfg, m, bt) -> list[str]:
    coin = torch.tensor([True, False, True, True])                     # row 3 has hyp -1: no GT -> the prediction stays
    on = _decoder_inputs(cfg, m, bt, train=True, coin=coin)
    off = _decoder_inputs(cfg, m, bt, train=True, coin=torch.zeros(4, dtype=torch.bool))
    bad = []
    gl, go = r8c.split_joint(bt["hyp"].clamp_min(0))
    for i in range(4):
        use = bool(coin[i]) and int(bt["hyp"][i]) >= 0
        if use:
            want_l = torch.full((r8c.N_LAT3,), r8c.LOGP_FLOOR).index_fill(0, gl[i:i + 1], 0.0)
            want_o = torch.full((r8c.N_LON6,), r8c.LOGP_FLOOR).index_fill(0, go[i:i + 1], 0.0)
            want_t8 = torch.full((8,), r8c.LOGP_FLOOR).index_fill(0, torch.tensor([r8c.LAT3_V7_IDS[int(gl[i])]]), 0.0)
            ok = (torch.equal(on["r8"]["logp_lat3"][i], want_l) and torch.equal(on["r8"]["logp_lon6"][i], want_o)
                  and torch.equal(on["lat"][i], want_t8))
        else:
            ok = (torch.equal(on["r8"]["logp_lat3"][i], off["r8"]["logp_lat3"][i].float())
                  and torch.equal(on["lat"][i], off["lat"][i].float()))
        if not ok:
            bad.append(f"row {i} use={use}")
    return bad


def test_B1_coin_rows_reach_the_decoder_as_the_gt_one_hot_and_B2_a_coin_ignoring_mutation_goes_red(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("live", table))
    assert _b1(cfg, m, bt) == []
    with monkeypatch.context() as mp:
        mp.setattr(H, "_rows", lambda mask, a, b: b)                     # B-2: the coin is ignored
        assert _b1(cfg, m, bt) != []
    # eval: man-TF is inert (the setter refuses; the decoder sees the prediction)
    ev = _decoder_inputs(cfg, m, bt)
    assert torch.equal(ev["r8"]["logp_lat3"], fwd(cfg, m, bt)["r8_logp_lat3"])


def test_B3_const_overrides_man_tf_while_the_coin_is_still_consumed(T, base, table):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("const", table))
    on = _decoder_inputs(cfg, m, bt, train=True, coin=torch.ones(4, dtype=torch.bool))
    tab = m._r10_hier_table
    assert torch.equal(on["r8"]["logp_lat3"], tab.expand("logp_lat3", on["r8"]["logp_lat3"]).clamp_min(r8c.LOGP_FLOOR))
    assert torch.equal(on["lat"], tab.expand("tac8_lat_logp", on["lat"]))
    assert not any(k in on["r8"] for k in H.TEACHER_KEYS)                # F3t: the GT allocation floor is NOT applied
    assert getattr(m, "_r10_man_tf_coin", None) is None                  # consumed (one shot)


# ------------------------------------------------------------------------------------------------------------------------------ C-1 / C-2 (L8-C on the real model)
def _str_run(cfg, m, bt, seed=5):
    g = torch.Generator().manual_seed(seed)
    noise = None

    def run(ctx_delta, ztac_override):
        nonlocal noise
        hs = []

        def ctx_hook(_mod, _inp, out):
            nonlocal noise
            if noise is None:
                noise = torch.randn(out.shape, generator=g)
            return out + ctx_delta * 3.0 * noise
        hs.append(m.core.strategic.register_forward_hook(ctx_hook))
        if ztac_override is not None:
            z_pin, tgp_pin = ztac_override
            for mod in (m.lat_head_tac, m.lon_head_tac, m.tac_goal_head, m.tac_latent_proj):
                hs.append(mod.register_forward_pre_hook(lambda _m, args, _z=z_pin: (_z,) + tuple(args[1:])))
            if tgp_pin is not None:
                hs.append(m.r10_tgp.register_forward_hook(lambda _m, _i, _o, _t=tgp_pin: _t))
        tgp_out = {"o": None}
        if getattr(m, "r10_tgp", None) is not None:
            hs.append(m.r10_tgp.register_forward_hook(lambda _m, _i, o: tgp_out.__setitem__("o", (o[0].clone(), o[1].clone()))))
        try:
            out = fwd(cfg, m, bt)
        finally:
            for h in hs:
                h.remove()
        plan = torch.cat([out["anchor_traj"].flatten(1), out["sel_score_v3"]], 1)
        return {"z_tac": (out["z_tac"], tgp_out["o"]), "plan": plan}

    def run_flat(ctx_delta, ztac_override):
        r = run(ctx_delta, ztac_override)
        return {"z_tac": r["z_tac"], "plan": r["plan"]}
    return run_flat


class _Pair(tuple):
    """(z_tac, (mu, b)) with the arithmetic `assert_strategic_via_tactical_only` applies to `z_tac` (max |difference|)."""

    def __sub__(self, other):
        parts = [(self[0] - other[0]).flatten()]
        if self[1] is not None:
            parts.append((self[1][0] - other[1][0]).flatten())
        return torch.cat(parts)


def _probe(cfg, m, bt):
    run = _str_run(cfg, m, bt)

    def wrapped(ctx_delta, ztac_override):
        r = run(ctx_delta, ztac_override)
        return {"z_tac": _Pair(r["z_tac"]), "plan": r["plan"]}
    return S.assert_strategic_via_tactical_only(wrapped)


def test_C1_the_strategic_layer_reaches_the_plan_only_through_the_tactical_layer_and_C2_reds(T, base, table, monkeypatch):
    cfg, _m0, st = base
    bt = batch(cfg)
    _, m, _ = l8_model(T, st, l8_args("live", table))
    warm(m)
    rep = _probe(cfg, m, bt)
    assert rep["z_tac_moved"] > 0 and rep["plan_moved"] > 0 and rep["plan_leak_with_ztac_pinned"] == 0.0
    # C-2 RED (a): re-open ctx_dec -> the strategic context reaches the operative condition directly
    m2 = twin(T, m)
    with torch.no_grad():
        m2.core.decoder.ctx_to_cond.weight.normal_(0.0, 0.3)
    with monkeypatch.context() as mp:
        mp.setattr(m2.core.cfg, "no_strategic", False)
        mp.setattr(S, "bypass_split", lambda ns, flag: (False, False))
        with pytest.raises(S.StrategicLeakError):
            _probe(cfg, m2, bt)
    # C-2 RED (b): re-bypass the E4 FiLM -> the edge is dead and the probe says so. ⚠ On a build WITHOUT the goal point: with
    # L8-A on, g_str ALSO reaches the tactical layer through the TGP condition (`build_condition`'s g_str slot), so closing E4
    # alone does not close strategic -> tactical -- measured below as the second, declared road.
    _, m3, _ = l8_model(T, st, l8_args("live", table, tgp=False))
    warm(m3)
    assert _probe(cfg, m3, bt)["z_tac_moved"] > 0
    with monkeypatch.context() as mp:
        mp.setattr(S, "bypass_split", lambda ns, flag: (True, True))
        with pytest.raises(AssertionError, match="E4 FiLM edge is closed"):
            _probe(cfg, m3, bt)
        rep_tgp = _probe(cfg, m, bt)                                     # E4 closed, the TGP road still open: still tactical-only
    assert rep_tgp["z_tac_moved"] > 0 and rep_tgp["plan_leak_with_ztac_pinned"] == 0.0


# ------------------------------------------------------------------------------------------------------------------------------ MM Q-W4-3: the bearing frame
def test_QW43_the_strategic_label_frame_is_the_E3_supervision_frame(T, base, table):
    """VERIFY (MM Q-W4-3) on the real code paths: the L8-C label (`refcv10_str`) and the existing E3 strategic supervision
    (`tanitad.data.lan` -> `RefCModel.goal_targets` -> `refc_v3.strategic_goal_loss`) use ONE frame -- t0 ego, x forward, y LEFT,
    CCW-positive heading -- and ONE g_str layout (cos, sin, tanh distance)."""
    from tanitad.data import lan
    rng = np.random.default_rng(0)
    for _ in range(20):                                                       # the rotation itself, point by point
        p0 = (float(rng.normal() * 50), float(rng.normal() * 50), float(rng.uniform(-math.pi, math.pi)))
        pf = (float(rng.normal() * 50), float(rng.normal() * 50))
        a = S.rel_xy((pf[0], pf[1], 0.0), p0)
        b = lan.to_ego_frame(np.array([pf]), np.array(p0[:2]), p0[2])[0]
        assert abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9

    def track(yaw_rate, psi0=0.9, v=8.0, n=30, dt=0.5):
        x, y, psi, out = 3.0, -7.0, psi0, []
        for _ in range(n):
            out.append((x, y, psi, v))
            x, y, psi = x + v * dt * math.cos(psi), y + v * dt * math.sin(psi), psi + yaw_rate * dt
        return np.array(out)

    k = lan.LanConfig().k
    for yaw_rate, sign in ((0.08, 1.0), (-0.08, -1.0), (0.0, 0.0)):
        tr = track(yaw_rate)
        (lx, ly), ok = S.label_from_poses(tr[:, :3], 0)
        tgt, bv, dv = S.derive_targets([[lx, ly]], [ok])
        lanf = torch.tensor(lan.lan_window_features(tr, 0), dtype=torch.float32)[None]
        bearing, _dist, valid = refc.RefCModel.goal_targets(lanf, k)
        assert ok and bool(bv[0]) and bool(valid[0])
        assert tgt[0, 0] > 0 and float(bearing[0, 0]) > 0                      # ahead in both
        if sign == 0.0:
            assert abs(tgt[0, 1]) < 1e-6 and abs(float(bearing[0, 1])) < 1e-6 and abs(tgt[0, 0] - 1.0) < 1e-6
        else:
            assert np.sign(tgt[0, 1]) == sign and np.sign(float(bearing[0, 1])) == sign          # LEFT turn -> +y in both
    # the layout on the real model's own g_str: the L8-C loss == the E3 loss form when the masks agree
    cfg, _m0, st = base
    _, m, _ = l8_model(T, st, l8_args("live", table))
    out = fwd(cfg, m, batch(cfg))
    bt = batch(cfg)
    msk = torch.tensor([True, True, False, True])
    a, _, _ = S.strategic_loss(out["g_str"], bt["r10_str_tgt"], msk, msk)
    b = v3.strategic_goal_loss(out["g_str"], bt["r10_str_tgt"][:, :2], bt["r10_str_tgt"][:, 2], msk)
    assert torch.allclose(a, b, rtol=0, atol=1e-7)


# ------------------------------------------------------------------------------------------------------------------------------ DISCLOSED (measured, not a gate)
def test_DISCLOSED_under_uplink_grad_the_planner_loss_reaches_the_tactical_latent_in_live_and_not_in_const(T, base, table):
    """SPEC sec. 1.4 (2) says the planner loss never reaches a tactical head in either arm. MEASURED here on A1's config
    (`RefCV3Config.uplink_grad` defaults True and the trainer has no flag for it): E7 hands `tac_latent_proj(z_tac)` to the decoder
    ATTACHED, so in `live` the planner loss reaches `phi_tac`; F4's constant cuts it in `const`. An H-vs-F asymmetry in the
    TACTICAL layer's own training signal -- an MM question (WP7 Q-W7-1), not changed here."""
    cfg, _m0, st = base
    bt = batch(cfg)
    assert cfg.uplink_grad is True
    reads = {}
    for mode in ("live", "const"):
        _, m, _ = l8_model(T, st, l8_args(mode, table))
        warm(m)
        _losses(m, fwd(cfg, m, bt, train=True), bt, which=("plan",)).backward()
        reads[mode] = sum(_grad_abs(m, "phi_tac.").values())
    assert reads["live"] > 0.0 and reads["const"] == 0.0, reads
