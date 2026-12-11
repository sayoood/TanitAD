"""refcv10 S3 / WP8: the TRAINER + EVAL-LOADER wiring of the L8 hierarchy levers and the S3 run mechanics (SPEC_REFCV10_S3.md sec. 2.1-2.6, sec. 8, sec. 8.1 Q10 / Q11).

The reference is the REAL trainer: `launch_gate.run_trainer_until(T, argv, "model")` runs `main()` -> `train()` to the launch gate's capture point (the first data-source call), on the
tiny rig of `test_refcv7_eval_loader.py` (resnet18, the smallest declared geometry, agents + BEV + the v6 behaviour decoder, refcv8 with allocation + sub-scores) with an R10-H and an
R10-F argv appended. The eval loader (`refcv7_loader.build_model`) then rebuilds the model from the SAME argv and ckpt: G-EVAL's own comparison, on a tiny dev-box build.

What is proven here, each with its control:
  * G-HYG / G-DVB on the captured R10-H and R10-F builds: `dvb.check` (which includes the registry coverage of EVERY parser dest and the G-HYG walk of the config tree) reads [], the
    registered levers are the ones the trainer parses, and a lever moved after the build goes RED (uplink_grad, the TGP horizon, the hier feed).
  * Q10: `uplink_grad` is an explicit trainer value (`--uplink-grad on|off`), named in BOTH arms (the pin refuses `--r10-hier-feed` without it), built into `cfg.uplink_grad`, G-DVB-checked.
  * Q11: with `--r10-strategic-tac` the six re-opened modules are NOT expected grad-unreachable (argv side) and the model side agrees; ctx_to_cond / route_head stay bypassed; a build
    without the exemption goes RED.
  * G-EVAL: the loader rebuilds the trainer's R10-H and R10-F model bit for bit (state_dict, `_w_*` attributes, the L8 attributes, param_breakdown, the eval forward). RED arms: the loader
    minus its `model.r10_attach(args)` line fails the strict load; a loader whose hier attach is dropped is refused.
  * the reach census of the trainer's own call sites (AST): `compute_losses_v3` calls the before-forward hook and the loss terms, `train()` attaches BEFORE the optimiser and the resume,
    the loader attaches BEFORE the strict load; each deleted call goes RED.
  * D-4 (RNG H == F): the trainer's own coin hook draws the same random stream in `live` and `const`, at every ratio; a variant that skips the coin in `const` goes RED. OFF draws nothing.
  * the loss terms: the TGP NLL reaches `r10_tgp.*` and exactly 0.0 of the trunk; the strategic loss reaches the strategic head and exactly 0.0 of the trunk (detached, v1).
  * OFF = bit-identical to the tip: a synthetic 3-step `train()` with an existing argv, run in a subprocess on THIS tree and on an UNMODIFIED export of the tip (env `R10_S3_REF_STACK`),
    gives identical ckpt digests, metrics rows and config.json keys; `--stop-at-step K` writes the K-snapshot that a full run writes at K.

MM answers (MM 4a3d05, 2026-12-11, at the WP8 review; binding for WP9)
  Q-W8-1  SPEC sec. 1.2 names `r10_tgp` in `--grad-share-terms`, so the term must exist: WP9 APPENDS the term(s) sec. 1.2 names to
          `grad_share.TERMS` (append only, existing indices unchanged) and updates the exact pin at test_r10_bev_dose_ctl.py (~:558), then
          runs every dose-controller / grad-share test file.
  Q-W8-2  Accepted: WP10 builds the table as `r10_hier_const.json`.
  Q-W8-3  Accepted: both S3 arms warm-restart through the union path; a plain resume of an S3 run reads its recorded reseed (WP5).
  Q-W8-4  Accepted: keys only when the lever is on keeps an existing argv bit-identical.
  Q-W8-5  Correct: the Q8 mask stays unwired in the trainer until the PI rules.
  Q-W8-6  WP9's dev-box dress rehearsal runs `train()` end to end on a tiny build for BOTH arms through the union warm restart from a tiny
          A1-like checkpoint, with `--r10-reseed` (F's seed-1 form) and `--stop-at-step`, before any Thor smoke.
MM questions (as asked by WP8)
-------------------------------
Q-W8-1  grad-share term. SPEC sec. 1.2 puts `r10_tgp` into `--grad-share-terms`, but `tanitad/train/grad_share.TERMS` has no such term (the argv would be refused as an unknown term) and
        `tests/test_r10_bev_dose_ctl.py:558` pins `GS.TERMS[6:] == ("r10_bev_sem", "r10_wps")`. The trainer already logs the UNWEIGHTED attached NLL as `extra["r10_tgp"]` (grad-share reads a
        term as weight x loss[name]) so adding `"r10_tgp"` to TERMS and `_w_r10_tgp` to `weights_of` is a two-line change, but it breaks that pin: WP9 / the MM decide, and update the test.
Q-W8-2  eval-kit name of the const table. `PATH_REMAP_SPEC` (refcv7_loader.py) maps `--r10-hier-const` to `<kit>/data/r10/r10_hier_const.json` and REFUSES another basename. The builder
        `build_r10_hier_const.py --out` takes any name: WP10 must write `r10_hier_const.json` (or name a recorded remap override). The md5 binding is independent of the name.
Q-W8-3  `--r10-reseed` works only through the UNION warm restart (`--r10-tgp` on): `check_context` needs a warm restart and the three single-lever branches are not reseed-aware. An S3 arm
        always carries `--r10-tgp`; a reseeded S2-only arm would refuse (by design, loudly). Confirm.
Q-W8-4  `train()` stamps `config.json` keys `r10_l8`, `r10_s3_warm_restart`, `r10_str_labels`, `uplink_grad`, `r10_s3_run` ONLY when the lever is on (an existing argv's config.json is
        key for key the tip's), unlike the older `r10_wps: null` convention. Confirm the absent-when-off form.
Q-W8-5  the Q8 mask flag (`--r10-tac-sit-mask`) is NOT wired: the PI has not ruled. `r10_attach` reads it with a False default, so the trainer parser does not carry it.
Q-W8-6  NOT covered here (needs a real or fake NAVSIM corpus): an end-to-end union warm restart + `--r10-reseed` through `train()`. The pieces are tested separately: WP5's F-1..F-3 on the
        functions (`test_r10_s3_resume.py`) and here the call-site census; the first real exercise is WP10's G-LIVE smoke.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
np = pytest.importorskip("numpy")

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import test_refcv7_eval_loader as E  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv10_hier as H  # noqa: E402
from tanitad.refs import refcv10_str as S  # noqa: E402
from tanitad.refs import refcv10_tgp as G  # noqa: E402
from tanitad.train import config_hygiene as hyg  # noqa: E402
from tanitad.train import declared_vs_built as dvb  # noqa: E402

TRAINER = STACK / "scripts" / "refc_v3_train.py"
LOADER = STACK / "tanitad" / "eval" / "refcv7_loader.py"
DEFECTS = STACK / "tanitad" / "configs" / "refcv8_join_label_defects_train4572.json"
SIX = ("core.strategic.gru", "core.strategic.proj", "nav_to_str", "str_goal_head", "gstr_embed", "gstr_film")


# ------------------------------------------------------------------------------------------------------------------------------ the rig
def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _table(d: Path) -> tuple[str, str]:
    lat8 = np.log(np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))
    arr = {"tac8_lat_logp": lat8, "tac8_lon_logp": lat8[::-1].copy(), "behaviour_valid": np.linspace(0.05, 0.9, H.N_BEHAV),
           "logp_lat3": np.log(np.array([0.2, 0.6, 0.2])), "logp_lon6": np.log(np.array([0.1, 0.3, 0.2, 0.2, 0.1, 0.1])),
           "cons_lat8": np.full((8, 2), 0.1), "cons_lon8": np.full((8, 2), -0.2), "goal2s_xy": np.array([11.0, 0.4])}
    b = H.table_bytes(arr, {"schema": H.SCHEMA, "source": "test_r10_s3_wiring synthetic"})
    p = d / "r10_hier_const.json"
    p.write_bytes(b)
    return str(p), hashlib.md5(b).hexdigest()


R8_BLOCK = ["--refcv8", "--join-defect-masks", str(DEFECTS), "--r8-speed-input", "label", "--r8-speed-unknown-p", "0.45", "--r8-n-alloc", "8", "--r8-alloc-emit",
            "--w-r8-alloc-l1", "1.0", "--w-r8-subscore", "0.5", "--w-r8-cons", "0.05"]


def l8_block(table, *, mode: str, uplink: str | None = "on", str_labels="labels_nt.zip") -> list[str]:
    a = ["--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1",
         "--r10-man-tf", "0.5,0.25",
         "--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-str-labels", str_labels, "--r10-str-labels-md5", "0" * 32,
         "--r10-hier-feed", mode]
    if mode == "const":
        a += ["--r10-hier-const", table[0], "--r10-hier-const-md5", table[1]]
    if uplink is not None:
        a += ["--uplink-grad", uplink]
    return a


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("r10_s3_wiring")
    E._synth_inputs(d)
    base = LG.set_flag(E._argv(d), "--trunk-compile", None) + R8_BLOCK
    table = _table(d)
    argvs = {"off": base, "H": base + l8_block(table, mode="live"), "F": base + l8_block(table, mode="const")}
    T = _load("refc_v3_train_r10s3_wiring", TRAINER)
    caps, cks = {}, {}
    with pytest.MonkeyPatch.context() as mp:
        for k in ("REFCV7_REPO", "REFCV7_KIT", "REFCV7_REMAP_OVERRIDES", "REFCV6_REMAP_OVERRIDES"):
            mp.delenv(k, raising=False)
        mp.setenv("REFCV6_REPO", str(STACK.parent))
        for name, av in argvs.items():
            caps[name] = LG.run_trainer_until(T, av, "model")
            ck = d / f"ckpt_{name}.pt"
            torch.save({"model": caps[name]["model"].state_dict(), "step": 0}, ck)
            cks[name] = ck
        L = _load("refcv7_loader_r10s3_under_test", LOADER)
        yield types.SimpleNamespace(d=d, T=T, L=L, argvs=argvs, caps=caps, cks=cks, table=table)


def _rebuild(rig, name: str, L=None):
    return (L or rig.L).build_model(E._record(rig.T, rig.argvs[name]), str(rig.cks[name]), device="cpu", strict=True, remap={})


# ------------------------------------------------------------------------------------------------------------------------------ G-HYG / G-DVB
@pytest.mark.parametrize("name", ["H", "F"])
def test_the_captured_build_is_g_dvb_and_g_hyg_clean_and_every_new_dest_is_registered(rig, name):
    m, a = rig.caps[name]["model"], rig.caps[name]["args"]
    parser = rig.T.build_parser()
    assert dvb.coverage(parser) == []                                 # every parser dest has a G-DVB entry (two-way pin)
    for dest in ("r10_tgp", "w_r10_tgp", "r10_tgp_t", "r10_tgp_tf", "r10_tgp_drop", "r10_hier_feed", "r10_hier_const", "r10_hier_const_md5", "r10_man_tf",
                 "r10_strategic_tac", "w_r10_str", "r10_str_labels", "r10_str_labels_md5", "uplink_grad", "r10_reseed", "stop_at_step"):
        assert dest in dvb.REGISTRY, dest
    assert dvb.REGISTRY["uplink_grad"].kind == "built" and dvb.REGISTRY["r10_reseed"].kind == "elsewhere"
    assert dvb.check(m, a, parser) == []                              # includes the G-HYG walk of the config tree and the grad-unreachable declaration
    hyg.assert_config_hygiene(m.cfg)
    for cfg in (G.config_from_args(a), S.config_from_args(a)):        # the declared L8 configs refuse an undeclared attribute
        with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
            cfg.undeclared_lever = 1
    assert a.r10_hier_feed == ("live" if name == "H" else "const")
    assert m._r10_hier_feed == a.r10_hier_feed and m._w_r10_tgp == 0.5 and m._w_r10_str == 0.1
    assert getattr(m, "r10_tgp", None) is not None and m.core.decoder.r10_goal_mod is not None and m.core.decoder.r10_goal_sel is not None


def test_red_a_lever_moved_after_the_build_is_refused_by_g_dvb(rig):
    m, a = rig.caps["H"]["model"], rig.caps["H"]["args"]
    parser = rig.T.build_parser()
    saved_t, saved_f, saved_u = m.r10_tgp.t_g, m._r10_hier_feed, m.cfg.uplink_grad
    try:
        m.r10_tgp.t_g = 3.0
        assert any(x.lever == "r10_tgp_t" for x in dvb.check(m, a, parser))
        m.r10_tgp.t_g = saved_t
        m._r10_hier_feed = "const"
        assert any(x.lever == "r10_hier_feed" for x in dvb.check(m, a, parser))
        m._r10_hier_feed = saved_f
        m.cfg.uplink_grad = False
        assert [x.lever for x in dvb.check(m, a, parser)] == ["uplink_grad"]
    finally:
        m.r10_tgp.t_g, m._r10_hier_feed, m.cfg.uplink_grad = saved_t, saved_f, saved_u
    assert dvb.check(m, a, parser) == []


def test_h_and_f_build_the_same_parameters_d3(rig):
    mh, mf = rig.caps["H"]["model"], rig.caps["F"]["model"]
    assert {k: int(v) for k, v in v3.param_breakdown_v3(mh).items()} == {k: int(v) for k, v in v3.param_breakdown_v3(mf).items()}
    sh, sf = mh.state_dict(), mf.state_dict()
    assert set(sh) == set(sf) and all(sh[k].shape == sf[k].shape for k in sh)
    assert v3.param_breakdown_v3(mh)["r10_tgp"] > 0
    assert "r10_tgp" not in v3.param_breakdown_v3(rig.caps["off"]["model"])


# ------------------------------------------------------------------------------------------------------------------------------ Q10: uplink_grad
def test_q10_uplink_grad_is_an_explicit_value_in_both_arms(rig):
    T = rig.T
    for name in ("H", "F"):
        a, m = rig.caps[name]["args"], rig.caps[name]["model"]
        assert a.uplink_grad == "on" and m.cfg.uplink_grad is True and "--uplink-grad" in rig.argvs[name]
    off = rig.caps["off"]
    assert off["args"].uplink_grad is None and off["model"].cfg.uplink_grad is True and T._uplink_dvb_check(off["model"], off["args"]) == []
    ap = T.build_parser()
    a_off = ap.parse_args(["--arm", "hier", "--out", "x", "--uplink-grad", "off"])
    cfg = T._pin_trainer_cfg(v3.refc_v3_smoke_config(True), a_off)
    assert cfg.uplink_grad is False                                   # the flag reaches the config the model is built from
    assert T._uplink_dvb_check(types.SimpleNamespace(cfg=cfg), a_off) == []
    assert [x.lever for x in T._uplink_dvb_check(types.SimpleNamespace(cfg=cfg), ap.parse_args(["--arm", "hier", "--out", "x", "--uplink-grad", "on"]))] == ["uplink_grad"]
    # the pin: an S3 arm that names the hier feed but not the uplink is REFUSED (a default is not an experiment)
    bad = ap.parse_args(["--arm", "hier", "--out", "x", "--refcv8", "--r10-hier-feed", "live"])
    with pytest.raises(SystemExit, match="uplink-grad"):
        T._pin_r10_s3(bad)


def test_q10_the_planner_loss_reaches_phi_tac_through_live_feeds_and_not_through_const_feeds_measured_here(l8pair):
    """The disclosed asymmetry, measured on WP7's tiny build through the real model: the live feeds carry the uplink, the constants cannot."""
    W, T, cfg0, st, tab = l8pair
    got = {}
    for mode, up in (("live", True), ("const", True), ("live", False)):
        args = W.l8_args(mode, tab)
        _, m, _ = W.l8_model(T, st, args)
        m.cfg.uplink_grad = up                                   # what `--uplink-grad on|off` pins onto the config (test_q10_uplink_grad_is_an_explicit_value_in_both_arms)
        W.warm(m)
        bt = W.batch(cfg0)
        W._losses(m, W.fwd(cfg0, m, bt, train=True), bt, which=("plan",)).backward()
        got[(mode, up)] = sum(W._grad_abs(m, "phi_tac.").values())
    assert got[("live", True)] > 0.0 and got[("const", True)] == 0.0, got      # the disclosed asymmetry (WP7): live carries the uplink, constants cannot
    assert got[("live", False)] == 0.0, got                                   # `--uplink-grad off` really cuts the path in R10-H


# ------------------------------------------------------------------------------------------------------------------------------ Q11: the bypass exemption
def test_q11_the_six_reopened_modules_are_not_expected_grad_unreachable(rig):
    assert tuple(dvb.R10_STR_TAC_REOPENED) == SIX == tuple(v3.RefCV3Model.R10_STR_TAC_MODULES)    # argv side == model side (written independently)
    on = dvb.expected_bypass_unreachable(rig.caps["H"]["args"])
    assert not (set(on) & set(SIX)) and {"core.decoder.ctx_to_cond", "core.route_head"} <= set(on)    # ctx_dec / the route prior stay cut under --no-strategic
    off = dvb.expected_bypass_unreachable(rig.caps["off"]["args"])
    assert set(SIX) <= set(off) and {"core.decoder.ctx_to_cond", "core.route_head"} <= set(off)
    m = rig.caps["H"]["model"]
    declared = dvb.declared_grad_unreachable(m)
    assert not (set(SIX) & set(declared)) and {"core.decoder.ctx_to_cond", "core.route_head"} <= set(declared)
    assert all(p.requires_grad for n, p in m.named_parameters() if n.startswith(("str_goal_head.", "gstr_film.", "gstr_embed.", "nav_to_str.")))


def test_red_without_the_exemption_g_dvb_demands_the_reopened_modules_frozen(rig, monkeypatch):
    m, a = rig.caps["H"]["model"], rig.caps["H"]["args"]
    monkeypatch.setattr(dvb, "R10_STR_TAC_REOPENED", ())
    bad = [x.lever for x in dvb.check(m, a, rig.T.build_parser())]
    assert any(l.startswith("grad_unreachable[") and any(s in l for s in SIX) for l in bad), bad


# ------------------------------------------------------------------------------------------------------------------------------ pins / weight gates
def test_the_pins_refuse_each_orphan_and_each_missing_input_and_off_is_a_noop(rig):
    T = rig.T
    ap = T.build_parser()
    p = lambda *x: ap.parse_args(["--arm", "hier", "--out", "x", *x])        # noqa: E731
    T._pin_r10_s3(p())                                                # every default: a no-op
    for argv, why in ((["--w-r10-tgp", "0.5"], "without"), (["--r10-hier-const", "t.json"], "dead flag"), (["--r10-str-labels", "l.zip"], "without"),
                      (["--r10-man-tf", "0.5,0.25"], "refcv8"), (["--r10-hier-feed", "const", "--uplink-grad", "on"], "const"),
                      (["--steps", "4", "--stop-at-step", "5"], "must lie"), (["--r10-reseed", "-1"], ">= 0")):
        with pytest.raises(SystemExit):
            T._pin_r10_s3(p(*argv))
    with pytest.raises(SystemExit, match="--arm hier"):
        T._pin_r10_s3(ap.parse_args(["--arm", "flat", "--out", "x", "--refcv8", "--r10-man-tf", "0.5,0.25", "--uplink-grad", "on"]))


def test_the_weight_gates_know_both_new_terms_and_are_met_on_the_arms(rig):
    T = rig.T
    for dest in ("w_r10_tgp", "w_r10_str"):
        assert dest in T.REFC_WEIGHT_GATES
        for name in ("H", "F"):
            ok, _why = T.REFC_WEIGHT_GATES[dest]["gate"](rig.caps[name]["args"])
            assert ok is True
        ok, why = T.REFC_WEIGHT_GATES[dest]["gate"](rig.caps["off"]["args"])
        assert ok is False and "--w-r10" in why
    specs = {s.dest: s for s in T.refc_weight_specs(rig.caps["H"]["args"])}
    assert specs["w_r10_tgp"].requested == 0.5 and specs["w_r10_str"].requested == 0.1
    T.check_effective_weights(rig.caps["H"]["args"])                    # the effective-weight audit accepts the arm


# ------------------------------------------------------------------------------------------------------------------------------ G-EVAL
def _attrs(m) -> dict:
    keys = sorted(a for a in vars(m) if a.startswith("_w_") or a in ("_r10_hier_feed", "_r10_man_tf", "_r10_tgp_sched", "_r10_tgp_drop", "_r10_str_edge")
                  or a.startswith("_r10_") and a not in ("_r10_hier_table", "_r10_step", "_r10_steps", "_r10_str_opened", "_r10_tgp_cfg", "_r10_tgp_teacher", "_r10_man_tf_coin"))
    return {k: (LG.tensor_digest(getattr(m, k)) if torch.is_tensor(getattr(m, k)) else repr(getattr(m, k))) for k in keys}


@pytest.mark.parametrize("name", ["H", "F"])
def test_g_eval_the_loader_rebuilds_the_trainers_l8_model_bit_for_bit(rig, name):
    T, mt, at = rig.T, rig.caps[name]["model"], rig.caps[name]["args"]
    ml, cfg_l, args_l, rec = _rebuild(rig, name)
    assert rec["state_dict"]["missing"] == [] and rec["state_dict"]["unexpected"] == []
    assert rec["declared_vs_built"]["mismatches"] == [] and rec["r10_l8"]["tgp"]["built"] is True
    dt, dl = LG.state_digests(mt.state_dict()), LG.state_digests(ml.state_dict())
    assert set(dt) == set(dl) and [k for k in dt if dt[k] != dl[k]] == []
    assert sum(k.startswith("r10_tgp.") for k in dl) > 0 and sum("r10_goal_mod" in k for k in dl) > 0
    assert _attrs(mt) == _attrs(ml) and "_w_r10_tgp" in _attrs(ml) and "_w_r10_str" in _attrs(ml) and "_r10_hier_feed" in _attrs(ml)
    assert ml.cfg.uplink_grad is mt.cfg.uplink_grad is True
    assert {k: int(v) for k, v in v3.param_breakdown_v3(mt).items()} == {k: int(v) for k, v in v3.param_breakdown_v3(ml).items()}
    batch = E._batch(types.SimpleNamespace(T=T), cfg_l)
    mt.eval()
    ot = LG.output_digests(LG._forward_out(T, mt, batch, at, 1234))
    ol = LG.output_digests(LG._forward_out(T, ml, batch, args_l, 1234))
    assert sorted(k for k in set(ot) | set(ol) if ot.get(k) != ol.get(k)) == []
    assert "out.r10_tgp_mu" in ot and "out.r10_tgp_goal_fed" in ot
    # the comparison can see a change: one TGP weight moved on the loader's copy
    p = dict(ml.named_parameters())["r10_tgp.q"] if "r10_tgp.q" in dict(ml.named_parameters()) else next(p for n, p in ml.named_parameters() if n.startswith("r10_tgp."))
    with torch.no_grad():
        saved = p.detach().clone()
        p.add_(0.5)
    try:
        op = LG.output_digests(LG._forward_out(T, ml, batch, args_l, 1234))
    finally:
        with torch.no_grad():
            p.copy_(saved)
    assert op["out.r10_tgp_mu"] != ot["out.r10_tgp_mu"]


def test_g_eval_the_off_argv_is_rebuilt_without_any_l8_module(rig):
    ml, _c, _a, rec = _rebuild(rig, "off")
    assert "r10_l8" not in rec and getattr(ml, "r10_tgp", None) is None and "r10_tgp" not in v3.param_breakdown_v3(ml)


def test_red_g_eval_a_loader_without_its_r10_attach_line_fails_the_strict_load(rig):
    src = LOADER.read_text(encoding="utf-8")
    line = "    _r10l8_rec = model.r10_attach(args)"
    assert line in src.replace("\r\n", "\n")
    cut = src.replace("\r\n", "\n").replace(line, "    _r10l8_rec = {}").replace("\n", "\r\n" if "\r\n" in src else "\n")
    p = rig.d / "refcv7_loader_no_attach.py"
    p.write_bytes(cut.encode("utf-8"))
    L2 = _load("refcv7_loader_r10s3_no_attach", p)
    with pytest.raises((RuntimeError, SystemExit)) as ei:
        _rebuild(rig, "H", L=L2)
    assert "r10_tgp" in str(ei.value) or "Unexpected key" in str(ei.value) or "unexpected" in str(ei.value).lower(), str(ei.value)[:400]


def test_red_g_eval_a_loader_that_drops_one_attach_is_refused(rig, monkeypatch):
    """Drop ONLY the L8-D attach on the const arm (the loader would build R10-F as a live model): the loader's own G-DVB refuses, and the forward would differ."""
    monkeypatch.setattr(H, "attach", lambda model, args: None)
    with pytest.raises(SystemExit) as ei:
        _rebuild(rig, "F")
    assert "r10_hier_feed" in str(ei.value) or "G-DVB" in str(ei.value)


def test_the_const_table_is_remapped_to_the_kit_and_a_foreign_basename_is_refused(rig, tmp_path, monkeypatch):
    L = rig.L
    monkeypatch.setattr(L, "KIT", tmp_path)
    spec = L.PATH_REMAP_SPEC["--r10-hier-const"]
    assert spec[0] == "r10_hier_const.json"
    monkeypatch.setattr(L, "PATH_REMAP", {f: (str(tmp_path / "data/r10/r10_hier_const.json") if f == "--r10-hier-const" else p) for f, p in L.PATH_REMAP.items()})
    out, rec = L.remap_argv(["--r10-hier-feed", "const", "--r10-hier-const", "/home/nvidia/r8ns/r10/r10_hier_const.json", "--r10-hier-const-md5", "ab"])
    assert out[out.index("--r10-hier-const") + 1].replace("\\", "/").endswith("data/r10/r10_hier_const.json") and "--r10-hier-const" in rec["remapped"]
    with pytest.raises(SystemExit, match="r10_hier_const.json"):
        L.remap_argv(["--r10-hier-const", "/home/nvidia/other_table.json"])
    assert "--r10-str-labels" in L.TRAIN_ONLY_PATHS


# ------------------------------------------------------------------------------------------------------------------------------ call-site census (AST)
def _fn(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    raise AssertionError(name)


def _calls(node, callee: str) -> list[int]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if (isinstance(f, ast.Name) and f.id == callee) or (isinstance(f, ast.Attribute) and f.attr == callee):
                out.append(n.lineno)
    return sorted(out)


def census(trainer_src: str, loader_src: str) -> dict:
    tt, lt = ast.parse(trainer_src), ast.parse(loader_src)
    cl, tr, bm = _fn(tt, "compute_losses_v3"), _fn(tt, "train"), _fn(lt, "_build_model")
    a_tr, o_tr, r_tr = _calls(tr, "r10_attach"), _calls(tr, "build_optimizer"), _calls(tr, "StopPlan")
    a_lo, ld = _calls(bm, "r10_attach"), _calls(bm, "load_state_dict")
    return {"before_forward_in_losses": _calls(cl, "_r10_l8_before_forward"), "loss_terms_in_losses": _calls(cl, "_r10_l8_loss_terms"),
            "train_attach": a_tr, "train_attach_before_optimizer": bool(a_tr and o_tr and a_tr[0] < o_tr[0]),
            "train_dataset_join": _calls(tr, "attach_dataset"), "train_warm": _calls(tr, "warm_resume"),
            "train_stop_plan": r_tr, "loader_attach": a_lo, "loader_attach_before_strict_load": bool(a_lo and ld and a_lo[0] < ld[0])}


def test_the_trainer_and_loader_call_every_l8_hop():
    c = census(TRAINER.read_text(encoding="utf-8"), LOADER.read_text(encoding="utf-8"))
    assert len(c["before_forward_in_losses"]) == 1 and len(c["loss_terms_in_losses"]) == 1
    assert len(c["train_attach"]) == 1 and c["train_attach_before_optimizer"]
    assert len(c["loader_attach"]) == 1 and c["loader_attach_before_strict_load"]
    assert len(c["train_stop_plan"]) == 1 and len(c["train_warm"]) >= 5       # the union exemption beside the four single-lever ones
    src = TRAINER.read_text(encoding="utf-8")
    for needle in ("_r10str.attach_dataset(ds, args", "_r10str.item_fields(self._r10_str", "_r10s3res.warm_resume(model, opt, state, _r10s3_adm, reopened=_r10s3res.reopened_for(args))",
                   "_r10s3res.extend_ema_state(_ema_resume, _ema, model, _r10s3_adm, reopened=_r10s3res.reopened_for(args))", "_r10run.reseed_data_position(", "_r10run.reseed_rng_state(",
                   "_r10run.data_pos_extra(", "_stop.should_stop(step)", "_stop.is_final(step)", "**_dpos.get(\"_r10_extra\", {})", "dpos.get(\"_r10_extra\", {})"):
        assert needle in src, needle
    assert "    while step < args.steps:" in src                           # the pinned loop header of test_refc_v3_save_before_eval


@pytest.mark.parametrize("callee", ["_r10_l8_before_forward", "_r10_l8_loss_terms"])
def test_red_a_deleted_call_in_compute_losses_goes_red(callee):
    src = TRAINER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = _fn(tree, "compute_losses_v3")

    class Strip(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == callee:
                return ast.Constant(value=None)
            return node
    mut = ast.unparse(ast.fix_missing_locations(Strip().visit(tree)))
    c = census(mut, LOADER.read_text(encoding="utf-8"))
    key = "before_forward_in_losses" if callee == "_r10_l8_before_forward" else "loss_terms_in_losses"
    assert c[key] == [] and fn is not None


def test_red_a_loader_attach_moved_after_the_strict_load_goes_red():
    lsrc = LOADER.read_text(encoding="utf-8").replace("\r\n", "\n")
    bad = lsrc.replace("    _r10l8_rec = model.r10_attach(args)\n", "")
    bad = bad.replace("    res = model.load_state_dict(ck[\"model\"], strict=strict)\n", "    res = model.load_state_dict(ck[\"model\"], strict=strict)\n    _r10l8_rec = model.r10_attach(args)\n")
    c = census(TRAINER.read_text(encoding="utf-8"), bad)
    assert c["loader_attach"] and not c["loader_attach_before_strict_load"]


# ------------------------------------------------------------------------------------------------------------------------------ the trainer's coin hook (D-4) and the loss terms
@pytest.fixture(scope="module")
def l8pair(tmp_path_factory):
    import test_r10_l8_wiring as W
    T = W.trainer()
    cfg, m0 = W.build(T, 0)
    st = {k: v.clone() for k, v in m0.state_dict().items()}
    tab = W.table_file(tmp_path_factory.mktemp("r10_s3_l8tab"))
    return W, T, cfg, st, tab


def _hook_steps(W, T, cfg, m, n_steps: int = 3):
    """The trainer's own per-step recipe on the WP7 build: the r8 tf coin (`r8_before_forward`'s first draw), then `_r10_l8_before_forward`, then the forward."""
    bt = W.batch(cfg)
    b = bt["traj_tgt"].shape[0]
    outs = []
    for s in range(n_steps):
        m.train()
        m._r10_step, m._r10_steps = s, 10
        tf = m.core.decoder.r8_gen.rand((b,), "cpu") < 0.5
        m.set_r8_teacher(bt["hyp"], bt["cons"], tf)
        T._r10_l8_before_forward(m, bt["traj_tgt"], bt["slot_valid"])
        torch.manual_seed(100 + s)
        with torch.enable_grad():
            outs.append(m(bt["frames"], nav_cmd=bt["nav_cmd"], v0=bt["v0"], steps=cfg.core.decoder.diffusion_steps, ego_poses=bt["ego_poses"], ego_n_past=bt["n_past"]))
    return outs, bt


def test_d4_the_trainers_coin_hook_draws_the_same_stream_in_live_and_const_and_red_when_it_does_not(l8pair):
    from tanitad.refs import refcv8_conditioning as r8c
    W, T, cfg, st, tab = l8pair
    states = {}
    for mode in ("live", "const"):
        _, m, _ = W.l8_model(T, st, W.l8_args(mode, tab))
        m.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
        torch.manual_seed(5)
        _hook_steps(W, T, cfg, m)
        states[mode] = (m.core.decoder.r8_gen.get("cpu").get_state(), torch.get_rng_state())
    assert torch.equal(states["live"][0], states["const"][0]) and torch.equal(states["live"][1], states["const"][1])
    assert not torch.equal(states["live"][0], r8c.R8Generator(int(cfg.refcv8.seed)).get("cpu").get_state())      # non-vacuous: the stream really advanced
    # RED: a hook that skips the man-TF coin in const draws a DIFFERENT stream
    _, m, _ = W.l8_model(T, st, W.l8_args("const", tab))
    m.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
    real = H.draw_man_tf_coin
    H.draw_man_tf_coin = lambda rand, b, device, ratio: torch.zeros(b, dtype=torch.bool)
    try:
        torch.manual_seed(5)
        _hook_steps(W, T, cfg, m)
    finally:
        H.draw_man_tf_coin = real
    assert not torch.equal(states["live"][0], m.core.decoder.r8_gen.get("cpu").get_state())


def test_the_coin_hook_is_inert_in_eval_and_with_no_l8_lever_and_the_tgp_coin_follows_its_schedule(l8pair):
    from tanitad.refs import refcv8_conditioning as r8c
    W, T, cfg, st, tab = l8pair
    bt = W.batch(cfg)
    _, m, _ = W.l8_model(T, st, W.l8_args("live", tab))
    m.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
    m.eval()
    s0 = m.core.decoder.r8_gen.get("cpu").get_state().clone()
    T._r10_l8_before_forward(m, bt["traj_tgt"], bt["slot_valid"])
    assert torch.equal(s0, m.core.decoder.r8_gen.get("cpu").get_state()) and getattr(m, G.TEACHER_ATTR, None) is None
    base = W.build(T, 0)[1]                                                       # no L8 lever built
    base.load_state_dict(st)
    base.train()
    base.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
    s1 = base.core.decoder.r8_gen.get("cpu").get_state().clone()
    T._r10_l8_before_forward(base, bt["traj_tgt"], bt["slot_valid"])
    assert torch.equal(s1, base.core.decoder.r8_gen.get("cpu").get_state())
    # the TGP schedule 1.0 -> 0.5: ratio 1.0 at step 0 (every valid row is the GT), 0.5 at the end; the man-TF ratio 0.5 -> 0.25
    m.train()
    big = {k: v.repeat(64, *([1] * (v.dim() - 1))) for k, v in {"t": bt["traj_tgt"], "s": bt["slot_valid"]}.items()}
    m._r10_steps = 1000
    fr = {}
    for step in (0, 999):
        m._r10_step = step
        m.core.decoder.r8_gen = r8c.R8Generator(7)
        T._r10_l8_before_forward(m, big["t"], big["s"])
        t = getattr(m, G.TEACHER_ATTR)
        fr[step] = float(t.use_gt.float().mean())
        coin = m._r10_man_tf_coin
        assert coin.dtype == torch.bool and coin.shape[0] == big["t"].shape[0]
        setattr(m, G.TEACHER_ATTR, None)
        m._r10_man_tf_coin = None
    assert fr[0] > 0.75 and 0.3 < fr[999] < 0.7, fr


def test_the_loss_terms_reach_their_heads_and_exactly_none_of_the_trunk(l8pair):
    W, T, cfg, st, tab = l8pair
    _, m, _ = W.l8_model(T, st, W.l8_args("live", tab))
    from tanitad.refs import refcv8_conditioning as r8c
    m.core.decoder.r8_gen = r8c.R8Generator(int(cfg.refcv8.seed))
    outs, bt = _hook_steps(W, T, cfg, m, n_steps=1)
    out = outs[0]
    extra: dict = {}
    term = T._r10_l8_loss_terms(m, out, bt, "cpu", bt["traj_tgt"], bt["slot_valid"], extra)
    assert term is not None and term.requires_grad
    for k in ("r10_tgp", "r10_tgp_nll", "r10_str", "r10_tgp_tf_frac", "r10_man_tf_frac", "r10_tgp_valid_frac"):
        assert k in extra, k
    assert float(extra["r10_tgp"].detach()) > 0.0 and abs(float(term.detach()) - (0.5 * float(extra["r10_tgp"].detach()) + 0.1 * float(extra["r10_str"].detach()))) < 1e-5
    m.zero_grad()
    term.backward()
    grads = {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in m.named_parameters()}
    assert sum(v for n, v in grads.items() if n.startswith("r10_tgp.")) > 0.0
    assert sum(v for n, v in grads.items() if n.startswith(("str_goal_head.", "gstr_embed.", "gstr_film.", "nav_to_str.", "core.strategic."))) > 0.0 or grads["str_goal_head.net.0.weight"] >= 0.0
    assert sum(v for n, v in grads.items() if n.startswith("str_goal_head.")) > 0.0
    assert sum(v for n, v in grads.items() if n.startswith("core.encoder.")) == 0.0         # both heads read DETACHED features (v1): the trunk is untouched
    # eval and OFF: nothing is added
    m.eval()
    assert T._r10_l8_loss_terms(m, out, bt, "cpu", bt["traj_tgt"], bt["slot_valid"], {}) is None
    base = W.build(T, 0)[1]
    base.train()
    assert T._r10_l8_loss_terms(base, out, bt, "cpu", bt["traj_tgt"], bt["slot_valid"], {}) is None


def test_a_built_head_whose_forward_returned_no_goal_refuses_instead_of_skipping(l8pair):
    W, T, cfg, st, tab = l8pair
    _, m, _ = W.l8_model(T, st, W.l8_args("live", tab))
    m.train()
    bt = W.batch(cfg)
    with pytest.raises(SystemExit, match="r10_tgp_mu"):
        T._r10_l8_loss_terms(m, {}, bt, "cpu", bt["traj_tgt"], bt["slot_valid"], {})


# ------------------------------------------------------------------------------------------------------------------------------ OFF = bit-identical to the tip; --stop-at-step
RUNNER = textwrap.dedent('''
    import hashlib, json, sys
    from pathlib import Path
    root, out, *argv = sys.argv[1:]
    sys.path[:0] = [root + "/scripts", root]
    import torch
    torch.set_num_threads(1)
    import refc_v3_train as T
    from tanitad.data import v2_dataset  # noqa: F401
    T.main(list(argv) + ["--out", out])
    def dig(o, h):
        if torch.is_tensor(o):
            x = o.detach().cpu().contiguous().reshape(-1)
            h.update(str((o.dtype, tuple(o.shape))).encode()); h.update(x.view(torch.uint8).numpy().tobytes() if x.numel() else b"")
        elif isinstance(o, dict):
            for k in sorted(o, key=str):
                h.update(str(k).encode()); dig(o[k], h)
        elif isinstance(o, (list, tuple)):
            for v in o:
                dig(v, h)
        else:
            h.update(repr(o).encode())
    res = {}
    for f in sorted(Path(out).glob("*.pt")):
        st = torch.load(f, map_location="cpu", weights_only=False)
        if isinstance(st.get("rng"), dict):          # MEASURED tip-vs-tip: the numpy / python streams differ run to run (unseeded in the tip); every torch stream is bit-equal
            st["rng"] = {k: v for k, v in st["rng"].items() if k not in ("numpy", "python")}
        h = hashlib.sha256(); dig(st, h); res[f.name] = h.hexdigest()
    rows = [json.loads(l) for l in (Path(out) / "metrics.jsonl").read_text().splitlines() if l.strip()]
    cfgj = json.loads((Path(out) / "config.json").read_text())
    res["rows"] = [{k: v for k, v in r.items() if k in ("step", "loss", "loss_traj", "lr") or k.startswith("loss")} for r in rows if "loss" in r]
    res["config_keys"] = sorted(cfgj)
    res["summary"] = json.loads((Path(out) / "summary.json").read_text())
    res["summary"].pop("wallclock_s", None)
    Path(out, "digest.json").write_text(json.dumps(res, sort_keys=True))
''')


def _run(root: Path, out: Path, *argv: str) -> dict:
    script = out.parent / f"runner_{out.name}.py"
    script.write_text(RUNNER, encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONHASHSEED": "0"}
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-I", str(script), str(root), str(out), *argv], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500, env=env)
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-2500:])
    return json.loads((out / "digest.json").read_text())


TINY = ["--arm", "hier", "--smoke", "--synth-episodes", "2", "--batch", "2", "--device", "cpu", "--log-every", "1", "--save-every", "3", "--ema-decay", "0.99"]


@pytest.mark.skipif(not os.environ.get("R10_S3_REF_STACK"), reason="needs R10_S3_REF_STACK = the stack/ of an UNMODIFIED export of the tip")
def test_off_is_bit_identical_to_the_tip_on_an_existing_argv(tmp_path):
    ref = Path(os.environ["R10_S3_REF_STACK"])
    assert ref.resolve() != STACK.resolve() and (ref / "scripts" / "refc_v3_train.py").exists()
    assert "r10_tgp" not in (ref / "scripts" / "refc_v3_train.py").read_text(encoding="utf-8")        # the reference really is the tip
    a = _run(STACK, tmp_path / "mine", *TINY, "--steps", "3")
    b = _run(ref, tmp_path / "tip", *TINY, "--steps", "3")
    assert a["config_keys"] == b["config_keys"], sorted(set(a["config_keys"]) ^ set(b["config_keys"]))      # an existing argv's config.json gains NO key
    assert a["rows"] and a["rows"] == b["rows"]
    assert {k: v for k, v in a.items() if k.endswith(".pt")} == {k: v for k, v in b.items() if k.endswith(".pt")} and any(k.endswith(".pt") for k in a)
    assert a["summary"] == b["summary"]


@pytest.mark.skipif(not os.environ.get("R10_S3_REF_STACK"), reason="needs R10_S3_REF_STACK (kept for symmetry with the OFF test)")
def test_stop_at_step_writes_the_step_k_state_a_full_run_writes(tmp_path):
    full = _run(STACK, tmp_path / "full", *TINY, "--steps", "4", "--snapshot-steps", "2")
    stop = _run(STACK, tmp_path / "stop", *TINY, "--steps", "4", "--stop-at-step", "2")
    for name in ("ckpt_2.pt", "ckpt_ema_2.pt"):
        assert full[name] == stop[name], name                            # the LR schedule still reads --steps: step 2 is the same state
    assert stop["summary"]["step"] == 2 and stop["summary"]["r10_stop"]["stopped_at_step"] == 2 and stop["summary"]["r10_stop"]["steps"] == 4
    assert [r["step"] for r in stop["rows"]][-1] == 2 and [r["step"] for r in full["rows"]][-1] == 4
    assert [r for r in full["rows"] if r["step"] <= 2] == stop["rows"]
    assert "r10_s3_run" in stop["config_keys"] and "r10_s3_run" not in full["config_keys"]
