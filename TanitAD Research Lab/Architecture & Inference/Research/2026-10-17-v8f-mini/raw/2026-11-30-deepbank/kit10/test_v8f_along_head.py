"""PREREG_L2_B (H-ST-L2B-1): ``--along-head {off,on}`` in ``stack/tanitad/models/v8f_mini.py`` and ``stack/scripts/v8f_mini_train.py`` -- option B-h of PI_CARD_L2: a speed-change head on O's read h,
added to the plan's along axis AFTER the prior.

Default OFF. This file proves the lever is REACHABLE from the real caller, hop by hop:

  argv --along-head -> make_config -> cfg -> the BUILT model (along_head, last layer zero) -> declared_vs_built (bad_along, FLAG_CHECKS) -> along_head_probe (G-LIVE through forward_infer and the BUILT loss)
  -> run_o's add line (every caller of run_o: _forward / the loss, forward_infer / the T1 evaluator) -> summary.json / selfcheck.json / the checkpoint -> V8FMiniConfig(**ck["cfg"]) (G-EVAL).

  R1 the BUILT loss gives the zero-init last layer a non-zero gradient; the y-axis control and the frozen prior read EXACTLY 0.0.
  R2 deleting run_o's add line makes the probe RED (the bias reach reads 0.0, the gradient reads 0.0).
  R3 a last bias of 1.0 m/s moves the plan's x by t (6.0 m at 6 s), y and p10 by EXACTLY 0.0.
  R4 OFF builds nothing; ON at step 0 equals OFF bit for bit (state dict of OFF inside ON, every output); the global RNG stream after the build is the OFF model's.
  R5 the gate refuses a head declared and not built, built and not declared, and a non-zero last layer at a fresh start.
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "stack", REPO / "taniteval", REPO / "stack" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from tanitad.data import v8f_mini_data as D  # noqa: E402
from tanitad.models import v8f_mini as M  # noqa: E402
import v8f_mini_train as TR  # noqa: E402

torch.set_num_threads(1)
TINY = dict(d=32, ff=64, heads=4, n_q=2, depth_s=1, depth_t=1, depth_o=1, nb=6)
RUN = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--log-every", "1", "--warmup", "2", "--ckpt-every", "100", "--threads", "1", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b"]
NEW_KEYS = {"along_head.0.weight", "along_head.0.bias", "along_head.2.weight", "along_head.2.bias"}
ADD_LINE = "                plan = plan + self._along_shift(h)\n"
MODEL_P = REPO / "stack" / "tanitad" / "models" / "v8f_mini.py"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("alongworld")
    w = D.make_synthetic_world(root, n_train=6, n_eval=2, T=60, seed=0)
    return {"root": root, **w}


def make_batch(world, n=8, seed=0, hmax=10):
    J = D.load_join(Path(world["root"]) / "join_train.npz")
    store = D.ClipStore(world["root"], "train", lru=8)
    wins = D.train_windows(store, J, world["names"]["train"])
    ds = D.V8FMiniWindows(store, J, wins, hmax=hmax)
    idx = np.random.default_rng(seed).choice(len(wins), n, replace=False)
    return D.collate([ds.item(wins[i][0], wins[i][1], 1, 3) for i in idx]), J


def build(J, mod=M, seed=0, wake=True, **kw):
    cfg = mod.V8FMiniConfig(**{**TINY, **kw})
    mu, sd = M.cons_stats(J)
    torch.manual_seed(seed)
    m = mod.V8FMini(cfg, mod.P10Prior.synthetic(0), mu, sd)
    if wake:                                                   # O's residual head is zero-init: wake it so the plan is not the bare prior
        with torch.no_grad():
            w = m.head_o[2].weight
            w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(11)) * 0.05)
    return m


def mutant_module(old, new, name):
    src = MODEL_P.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"mutation anchor occurs {src.count(old)} times"
    mod = types.ModuleType(name)
    mod.__file__ = str(MODEL_P)
    sys.modules[name] = mod
    exec(compile(src.replace(old, new), str(MODEL_P), "exec"), mod.__dict__)
    return mod


def args(extra=()):
    return TR.build_parser().parse_args(["--out", "x", "--d", "32", "--n-q", "2", *extra])


def built(a, J, **over):
    cfg = TR.make_config(a)
    keep = {k: v for k, v in TINY.items() if k not in ("nb", "n_q", "d", "ff")}
    cfg = M.V8FMiniConfig(**{**cfg.__dict__, **keep, "d": 32, "ff": 64, **over})
    mu, sd = M.cons_stats(J)
    model = M.V8FMini(cfg, M.P10Prior.synthetic(0), mu, sd)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    info = {"n_clips": 6, "n_clips_expected": 6, "batch": a.batch, "md5_overridden": True, "kin_mode": a.kin_mode, "p10_units": None}
    return cfg, model, opt, info


def infer(m, b):
    with torch.no_grad():
        o = m.forward_infer(b)
    return o["traj60"], o["traj30"], o["p10"]


# ------------------------------------------------------------------------------------------------ R4: off builds nothing, on at step 0 is off bit for bit
def test_every_flag_has_an_entry():
    assert TR.FLAG_CHECKS["along_head"] == "lever:along_head"
    dests = {act.dest for act in TR.build_parser()._actions if act.dest != "help"}
    assert "along_head" in dests and dests == set(TR.FLAG_CHECKS)
    assert TR.build_parser().parse_args(["--out", "x"]).along_head == "off"


def test_off_builds_nothing_and_on_adds_exactly_the_keys_with_the_rng_stream_unchanged(world):
    _, J = make_batch(world)
    off = build(J, wake=False)
    r_off = torch.rand(4)
    on = build(J, wake=False, along_head="on")
    r_on = torch.rand(4)
    assert torch.equal(r_off, r_on), "the global RNG stream after the build differs: the head was not built under a forked RNG"
    so, sn = off.state_dict(), on.state_dict()
    assert off.along_head is None and not any(k.startswith("along_head.") for k in so)
    assert set(sn) - set(so) == NEW_KEYS and set(so) <= set(sn)
    assert all(torch.equal(so[k], sn[k]) for k in so)
    assert float(on.along_head[2].weight.abs().sum()) == 0.0 and float(on.along_head[2].bias.abs().sum()) == 0.0
    assert on.built_levers()["along_head"] == "on" and on.built_levers()["along_zero_init"] is True
    assert "along_head" not in off.built_levers() and "along_zero_init" not in off.built_levers()
    assert "ALONG" in on.trainable_groups() and "ALONG" not in off.trainable_groups()


def test_step_0_outputs_and_loss_equal_the_off_models_bit_for_bit(world):
    b, J = make_batch(world)
    off, on = build(J), build(J, along_head="on")
    for x, y in zip(infer(off, b), infer(on, b)):
        assert torch.equal(x, y)
    torch.manual_seed(3)
    lo = off.loss(b, p_gt=0.5, gen=torch.Generator().manual_seed(3))["terms"]
    torch.manual_seed(3)
    ln = on.loss(b, p_gt=0.5, gen=torch.Generator().manual_seed(3))["terms"]
    assert set(lo) == set(ln) and all(torch.equal(lo[k], ln[k]) for k in lo)


# ------------------------------------------------------------------------------------------------ R3: the add reaches the plan, along x only
def test_a_unit_bias_moves_x_by_t_and_leaves_y_and_the_prior_alone(world):
    b, J = make_batch(world)
    on = build(J, along_head="on")
    z60, z30, zp = infer(on, b)
    with torch.no_grad():
        on.along_head[2].bias.fill_(1.0)
    b60, b30, bp = infer(on, b)
    t = torch.arange(1, 61, dtype=torch.float32) * 0.1
    dx = b60[..., 0] - z60[..., 0]
    assert float((dx - t[None]).abs().max()) <= 1e-4
    assert float(dx[:, -1].min()) == pytest.approx(6.0, abs=1e-4)
    assert torch.equal(b60[..., 1], z60[..., 1]) and torch.equal(bp, zp)
    assert torch.equal(b30, b60[:, 1::2])
    d2 = M.second_diff_02(b30) - M.second_diff_02(z30)              # the shift is linear in t through the origin: accel_term does not see it
    assert float(d2.abs().max()) <= 1e-4


# ------------------------------------------------------------------------------------------------ R1: G-LIVE
def test_live_check_and_the_probe_pass(world):
    b, J = make_batch(world)
    on = build(J, wake=False, along_head="on")
    res = TR.live_check(on, b, on.cfg)
    assert res["pass"] and res["control_prior_grad_sum"] == 0.0 and not res["unexpected_dead"]
    assert not any(n.startswith("along_head.") for n in res["dead_params"]), "every along-head parameter got a gradient within the three steps"
    pr = TR.along_head_probe(on, b, on.cfg)
    assert pr["pass"] is True and pr["zero_init"] is True and pr["identity_max_abs"] == 0.0
    assert pr["bias_x_err"] <= 1e-4 and pr["bias_x_at_6s"] == pytest.approx(6.0, abs=1e-4)
    assert pr["bias_y_max_abs"] == 0.0 and pr["bias_p10_max_abs"] == 0.0
    assert pr["loss_grad_last_layer"] > 0.0 and pr["x_head_grad"] > 0.0
    assert pr["control_y_head_grad"] == 0.0 and pr["control_prior_grad"] == 0.0
    assert float(on.along_head[2].weight.abs().sum()) == 0.0, "the probe works on a copy"
    off = build(J)
    assert TR.along_head_probe(off, b, off.cfg)["skipped"].startswith("--along-head not named")


# ------------------------------------------------------------------------------------------------ R2: the mutant goes RED
def test_mutation_add_line_deleted_goes_red(world):
    b, J = make_batch(world)
    mod = mutant_module(ADD_LINE, " " * 16 + "pass" + chr(10), "v8f_mini_mut_noadd")        # the add line deleted (pass keeps the if-block valid)
    m = build(J, mod=mod, along_head="on")
    with pytest.raises(AssertionError, match="does not reach the plan"):
        TR.along_head_probe(m, b, m.cfg)


def test_mutation_add_on_y_goes_red(world):
    b, J = make_batch(world)
    mod = mutant_module("        return torch.stack([x, torch.zeros_like(x)], -1)\n", "        return torch.stack([torch.zeros_like(x), x], -1)\n", "v8f_mini_mut_y")
    m = build(J, mod=mod, along_head="on")
    with pytest.raises(AssertionError):
        TR.along_head_probe(m, b, m.cfg)


def test_mutation_head_not_zero_init_goes_red_in_the_gate_and_the_identity(world):
    b, J = make_batch(world)
    mod = mutant_module("self.along_head = _mlp(fl, d, 1, zero_last=True)", "self.along_head = _mlp(fl, d, 1, zero_last=False)", "v8f_mini_mut_nz")
    m = build(J, mod=mod, along_head="on")
    assert m.built_levers()["along_zero_init"] is False
    a = args(["--along-head", "on"])
    assert any("not zero-initialised" in s for s in TR.bad_along(a, m, {}))
    pr = TR.along_head_probe(m, b, m.cfg)
    assert pr["zero_init"] is False and pr["identity_max_abs"] > 0.0


# ------------------------------------------------------------------------------------------------ R5: the gate
def test_the_gate_refuses_lies(world):
    _, J = make_batch(world)
    a = args(["--along-head", "on"])
    cfg, model, opt, info = built(a, J)
    assert cfg.along_head == "on" and model.along_head is not None
    assert TR.declared_vs_built(a, cfg, model, opt, info) == []
    cfg, model, opt, info = built(a, J, along_head="off")                                 # declared on, built off
    assert any("declared on but built off" in s for s in TR.declared_vs_built(a, cfg, model, opt, info))
    ao = args([])                                                                         # declared off, built on
    cfg, model, opt, info = built(ao, J, along_head="on")
    assert any("along_head off declared" in s or "declared off but built on" in s for s in TR.declared_vs_built(ao, cfg, model, opt, info))
    cfg, model, opt, info = built(a, J)                                                   # a non-zero last layer at a fresh start
    with torch.no_grad():
        model.along_head[2].bias.fill_(0.5)
    assert any("not zero-initialised" in s for s in TR.declared_vs_built(a, cfg, model, opt, info))
    with pytest.raises(ValueError, match="along_head"):
        M.V8FMiniConfig(**TINY, along_head="maybe")
    cfg, model, opt, info = built(args([]), J)
    assert TR.declared_vs_built(args([]), cfg, model, opt, info) == []                    # the default argv still passes


def test_wm_only_refuses_the_flag():
    assert "along_head" in TR.WM_ONLY_DEFAULT_DESTS


# ------------------------------------------------------------------------------------------------ end to end through main
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("alongtrain")
    off = root / "off"
    assert TR.main(["--out", str(off), *RUN, "--steps", "2"]) == 0
    on = root / "on"
    assert TR.main(["--out", str(on), *RUN, "--steps", "3", "--along-head", "on", "--init-ckpt", str(off / "ckpt_last.pt"), "--lr", "1e-3"]) == 0
    return types.SimpleNamespace(root=root, off=off, on=on)


def _js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def test_init_from_an_older_checkpoint_only_the_declared_keys_are_fresh_and_the_records_carry_the_lever(trained):
    sc = _js(trained.on / "selfcheck.json")
    assert sc["levers"]["along_head"] == "on" and sc["along_head_probe"]["pass"] is True
    assert sc["along_head_probe"]["identity_max_abs"] == 0.0 and sc["along_head_probe"]["loss_grad_last_layer"] > 0.0
    ic = sc.get("init_ckpt") or sc.get("data_info", {}).get("init_ckpt") or {}
    if ic:
        assert set(ic.get("fresh_keys", [])) == NEW_KEYS
    assert _js(trained.on / "summary.json")["along_head"] == "on"


def test_training_moves_the_head_and_the_checkpoint_rebuilds_the_identical_model(trained):
    ck = torch.load(trained.on / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["cfg"]["along_head"] == "on" and NEW_KEYS <= set(ck["model"])
    assert float(ck["model"]["along_head.2.weight"].abs().sum()) > 0.0, "the last layer left its zero init: the plan loss reached it"
    cfg = M.V8FMiniConfig(**ck["cfg"])                                                    # G-EVAL: the evaluators build V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior.synthetic(5), ck["cons_mu"], ck["cons_sd"])
    model.load_state_dict(ck["model"], strict=True)
    assert model.along_head is not None
    off = torch.load(trained.off / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert set(off["model"]) | NEW_KEYS == set(ck["model"])


def test_flag_off_records_keep_their_key_sets(trained):
    sc, sm = _js(trained.off / "selfcheck.json"), _js(trained.off / "summary.json")
    assert "along_head_probe" not in sc and "along_head" not in sc["levers"] and "along_zero_init" not in sc["levers"]
    assert "along_head" not in sm
    ck = torch.load(trained.off / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["cfg"]["along_head"] == "off" and not any(k.startswith("along_head.") for k in ck["model"])
