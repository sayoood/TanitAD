"""refcv10 P3 (part 1b): the warm restart that admits the `--wp-index` bias heads (`refcv10_wpi_resume.py`).

The P3 arm is "A1X-C + ONE lever" from A1's `ckpt.pt`, which carries no `wp_index` keys. The trainer's resume is STRICT
(`refc_v3_train.py` `model.load_state_dict(state["model"])`), so without this exemption `--wp-index on` could not start from A1 at all.

  * unit: the exemption admits EXACTLY the `*.wp_index.*` keys and refuses anything else (both directions), re-keys the optimiser by
    position (old Adam state bitwise kept, new params stateless), and extends the EMA shadow from the live init;
  * caller: the REAL `train()` is driven three times in one out dir -- `off` (the A1 stand-in), `on` (the warm restart), `on` again
    (the arm's own later resume: STRICT) -- and a mutant trainer without the `elif` must FAIL the middle launch.
Agent labels are stubbed at the dataset boundary (`--agents head` needs a join); the model, optimiser, loss, EMA and resume code are real.
"""
from __future__ import annotations

import json

import pytest

from _p3_rig import AGENTS, CORE, F1_F6, TRAINER_PY, WPI, build, load_trainer, torch

SMOKE = ["--smoke", "--synth-episodes", "2", "--batch", "2", "--device", "cpu", "--log-every", "1", "--save-every", "1",
         "--opt", "dd", "--lr", "1e-4", "--ema-decay", "0.99", "--agent-join-verify", "off", "--workers", "0"]


@pytest.fixture(scope="module")
def T():
    return load_trainer()


# ---- unit ---------------------------------------------------------------------------------------- #
def _ckpt_from_off(T, steps: int = 2):
    """An A1 stand-in: the `off` model, a real `--opt dd` optimiser with REAL Adam state, a real EMA."""
    args, cfg, model = build(T, CORE + F1_F6 + AGENTS + ["--opt", "dd", "--lr", "1e-4"])
    opt = T.build_optimizer(model, args)
    from tanitad.train import weight_ema as wema
    ema = wema.WeightEMA(model, 0.99)
    from _p3_rig import batch_for
    for s in range(steps):
        opt.zero_grad()
        model.train()
        torch.manual_seed(s)
        T.compute_losses_v3(model, batch_for(T, cfg), "cpu", mode="diffusion")["loss"].backward()
        opt.step()
        ema.update(model)
    return {"model": {k: v.clone() for k, v in model.state_dict().items()}, "opt": opt.state_dict(), "ema": ema.state_dict(), "step": steps}


def _on(T):
    args, _cfg, model = build(T, CORE + F1_F6 + AGENTS + WPI + ["--opt", "dd", "--lr", "1e-4"])
    return args, model, T.build_optimizer(model, args)


def test_u1_warm_resume_admits_exactly_the_wp_index_keys_keeps_old_state_and_the_strict_load_REFUSES(T):
    from tanitad.refs import refcv10_wpi_resume as R
    state = _ckpt_from_off(T)
    assert not R.state_has_new_keys(state)
    _a, model, opt = _on(T)
    with pytest.raises(RuntimeError, match="Missing key"):                     # CONTROL: the strict resume cannot take A1's ckpt
        model.load_state_dict(state["model"])
    rec = R.warm_resume(model, opt, state)
    assert rec["n_new_keys"] == 8 and all(".wp_index." in k for k in rec["new_keys"])
    sd = model.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in state["model"].items())       # every A1 tensor loaded bitwise
    new = {id(p) for n, p in model.named_parameters() if ".wp_index." in n}
    sent_old = 0
    for g_old, g in zip(state["opt"]["param_groups"], opt.param_groups):
        old_in_cur = [p for p in g["params"] if id(p) not in new]
        assert len(old_in_cur) == len(g_old["params"])                         # the by-position premise holds
        for i_old, p in zip(g_old["params"], old_in_cur):
            had = i_old in state["opt"]["state"]
            assert had == (p in opt.state and len(opt.state[p]) > 0)           # state kept iff the checkpoint had it
            if had:
                assert torch.equal(opt.state[p]["exp_avg"], state["opt"]["state"][i_old]["exp_avg"])    # by VALUE, same position
                sent_old += 1
        for p in g["params"]:
            if id(p) in new:
                assert p not in opt.state or len(opt.state[p]) == 0            # no Adam state for a new tensor
    assert sent_old == len(state["opt"]["state"]) > 0                          # all of it kept
    assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in state["opt"]["param_groups"]]


def test_u2_the_exemption_is_NARROW__an_unexpected_key_or_a_missing_non_wp_key_is_REFUSED(T):
    from tanitad.refs import refcv10_wpi_resume as R
    state = _ckpt_from_off(T)
    _a, model, opt = _on(T)
    bad = dict(state, model=dict(state["model"], **{"core.decoder.not_a_real_key": torch.zeros(1)}))
    with pytest.raises(SystemExit, match="unexpected keys"):
        R.warm_resume(model, opt, bad)
    k0 = next(k for k in state["model"] if k.startswith("core.decoder.layers.0.") and ".wp_index." not in k)
    gone = dict(state, model={k: v for k, v in state["model"].items() if k != k0})
    with pytest.raises(SystemExit, match="missing non-wp_index keys"):
        R.warm_resume(_on(T)[1], _on(T)[2], gone)
    # a checkpoint that ALREADY carries the heads must take the strict path, not this one
    _a, m2, o2 = _on(T)
    full = {"model": m2.state_dict()}
    assert R.state_has_new_keys(full)
    with pytest.raises(SystemExit, match="use the strict resume"):
        R.load_model(m2, full["model"])


def test_u3_ema_shadow_gains_the_new_tensors_from_the_live_init_and_keeps_every_other_tensor(T):
    from tanitad.refs import refcv10_wpi_resume as R
    from tanitad.train import weight_ema as wema
    state = _ckpt_from_off(T)
    _a, model, opt = _on(T)
    R.warm_resume(model, opt, state)
    ema = wema.WeightEMA(model, 0.99)
    ext = R.extend_ema_state(state["ema"], ema, model)
    assert len(ext["p3_wpi_added"]) == 8
    assert all(torch.equal(ext["shadow"][k], state["ema"]["shadow"][k]) for k in state["ema"]["shadow"])
    live = dict(model.state_dict())
    assert all(torch.equal(ext["shadow"][k], live[k]) for k in ext["p3_wpi_added"])
    ema.load_state_dict(ext, model)                                            # the real EMA accepts it (set-equality holds)


# ---- caller: the real train() ---------------------------------------------------------------------- #
def _stub_agents(T, monkeypatch):
    import train_p8_occupancy as tp

    class _Rd:
        n_records, n_clips, n_records_filtered_out, defect_masks = 1, 1, 0, None
    monkeypatch.setattr(tp, "JoinFileReader", lambda *a, **k: _Rd())
    monkeypatch.setattr(T.V3Dataset, "enable_agent_join", lambda self, *a, **k: {"stub": True})
    orig_get, orig_syn = T.V3Dataset.__getitem__, T._synth_episodes

    def get(self, i):
        d = orig_get(self, i)
        g = torch.Generator().manual_seed(int(i))
        n = 8
        d["agent_box"] = torch.rand(n, 4, generator=g) * 20 + 1
        d["agent_yaw"] = torch.rand(n, generator=g) * 2 - 1
        d["agent_cls"] = torch.randint(0, 3, (n,), generator=g)
        d["agent_valid"] = torch.arange(n) < 4
        d["agent_occ"] = torch.zeros(n)
        d["agent_rates"] = torch.zeros(n, 3)
        d["agent_rates_mask"] = torch.zeros(n, dtype=torch.bool)
        d["agent_label"] = torch.tensor(True)
        return d

    def syn(*a, **k):
        eps = orig_syn(*a, **k)
        for j, e in enumerate(eps):
            e.episode_id = 1000 + j
        return eps
    monkeypatch.setattr(T.V3Dataset, "__getitem__", get)
    monkeypatch.setattr(T, "_synth_episodes", syn)


def _argv(tmp_path, out, steps, extra, anchors):
    return (["--arm", "hier", "--out", str(out), "--steps", str(steps), "--sampler", "ddim", "--anchors", str(anchors),
             "--anchor-v0-conditioned", "--n-anchors", "20"] + F1_F6 + AGENTS + SMOKE + extra)


def _anchors(tmp_path):
    import importlib
    gu = importlib.import_module("test_grad_unreachable_declared")
    return gu._anchor_file(tmp_path)


def _cfg(out):
    return json.loads((out / "config.json").read_text(encoding="utf-8"))


def test_c1_the_REAL_train_warm_restarts_from_an_off_checkpoint_then_resumes_STRICT(T, tmp_path, monkeypatch):
    _stub_agents(T, monkeypatch)
    anc, out = _anchors(tmp_path), tmp_path / "run"
    T.train(T.build_parser().parse_args(_argv(tmp_path, out, 2, [], anc)))                     # the A1 stand-in
    assert _cfg(out).get("p3_wp_index_warm_restart") is None
    sd0 = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
    assert not any(".wp_index." in k for k in sd0["model"]) and int(sd0["step"]) == 2
    T.train(T.build_parser().parse_args(_argv(tmp_path, out, 4, WPI, anc)))                    # the warm restart
    rec = _cfg(out)["p3_wp_index_warm_restart"]
    assert rec["schema"] == "tanitad.refcv10_wpi_resume/1" and rec["n_new_keys"] == 8
    sd1 = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
    assert int(sd1["step"]) == 4 and sum(".wp_index." in k for k in sd1["model"]) == 8
    assert any(".wp_index." in k for k in sd1["ema"]["shadow"]) if "ema" in sd1 and "shadow" in sd1["ema"] else True
    T.train(T.build_parser().parse_args(_argv(tmp_path, out, 5, WPI, anc)))                    # its own later resume: STRICT
    assert _cfg(out).get("p3_wp_index_warm_restart") is None
    assert int(torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)["step"]) == 5


def test_c2_MUTATION_the_trainer_without_the_elif_cannot_start_from_an_off_checkpoint(T, tmp_path, monkeypatch):
    src = open(TRAINER_PY, "rb").read().decode("utf-8")
    old = 'elif str(getattr(args, "wp_index", "off")) != "off" and not _wpires.state_has_new_keys(state):'
    assert src.count(old) == 1
    p = tmp_path / "trainer_noelif.py"
    p.write_bytes(src.replace(old, "elif False:").encode("utf-8"))
    M = load_trainer(str(p), "refc_v3_train_p3_noelif")
    _stub_agents(M, monkeypatch)
    anc, out = _anchors(tmp_path), tmp_path / "run"
    M.train(M.build_parser().parse_args(_argv(tmp_path, out, 2, [], anc)))
    with pytest.raises(RuntimeError, match="Missing key"):                                      # the defect: the arm cannot start
        M.train(M.build_parser().parse_args(_argv(tmp_path, out, 4, WPI, anc)))


def test_c3_the_one_head_set_per_launch_guard_precedes_the_resume_chain():
    """SOURCE-LEVEL ONLY (UNVERIFIED dynamically: R10-WPS needs a BEV-coupled build and a label store the smoke rig does not carry).
    The refusal exists, names the rule, and sits BEFORE the first branch of the warm-restart chain."""
    src = open(TRAINER_PY, "rb").read().decode("utf-8").replace(chr(13) + chr(10), chr(10))
    g = src.index("[p3-wpi] --wp-index on is a separate arm from R10-SCR / R10-BEV / R10-WPS")
    first = src.index("        if _r10_cfg.enabled and not _r10res.state_has_new_keys(state):")
    last = src.index('elif str(getattr(args, "wp_index", "off")) != "off" and not _wpires.state_has_new_keys(state):')
    assert g < first < last
