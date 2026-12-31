"""refcv10 S3: the union WARM-RESTART rehearsal (`stack/scripts/r10_s3_warm_rehearsal.py`) on a TINY build and a tiny, synthetic "A1-like" checkpoint
(so the suite needs no 1.5 GB file). The real-checkpoint run is the script invoked on A1's `ckpt.pt` (its JSON is banked by the MM).

The tiny rig is the wiring suite's: the trainer's own `main()` run up to its first data-source call (`launch_gate.run_trainer_until`), so the model,
the perception / map-hires / agent branches and `model.r10_attach(args)` are the trainer's; the optimiser (`T.build_optimizer`) and the EMA
(`T._wema.WeightEMA`) come from the trainer's own functions. The A1-like checkpoint is an L8-OFF build of the same rig (`--no-strategic`, so the six
strategic modules are FROZEN: in its state_dict, absent from its optimiser and EMA shadow -- exactly A1's shape, MEASURED on the real checkpoint), after
one optimiser step, with noise added to every tensor so that "loaded bit-exact" cannot be vacuous.

What is proven, each with its control:
  * steps 2-4 and 6 (`run_warm_restart`: (a) bit-exact load, (b) the missing keys ARE the declared union, (c) strategic strict-loaded, (d) Adam state carried for
    every A1 parameter and none for the new ones, (e) the EMA extended with exactly the new tensors, `--r10-reseed`, the RED arms);
  * the MEASURED DEFECT this file first pinned (strict xfail) is FIXED by the MM (2026-12-11, `refcv10_s3_resume` `reopened=`): the trainer's own call
    now accepts this A1-shaped checkpoint; WITHOUT the declared re-opened set both halves still REFUSE (pinned below), so the fix is not a blanket relax;
  * `--assume-opt-fix` is superseded (the path is identical with or without it);
  * the rehearsal's own RED arm: a lax `load_model` (accepts any key set) makes `red_arms` FAIL -- the arms are not vacuous.
"""
from __future__ import annotations

import copy
import sys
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
import r10_s3_warm_rehearsal as W  # noqa: E402
import test_refcv7_eval_loader as E  # noqa: E402
import test_r10_s3_wiring as WR  # noqa: E402
from tanitad.refs import refcv10_s3_resume as U  # noqa: E402

EMA_DECAY = ["--ema-decay", "0.9998"]


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("r10_s3_warm_rehearsal")
    E._synth_inputs(d)
    base = LG.set_flag(E._argv(d), "--trunk-compile", None) + WR.R8_BLOCK + EMA_DECAY
    table = WR._table(d)
    argvs = {"off": base, "H": base + WR.l8_block(table, mode="live"), "F": base + WR.l8_block(table, mode="const")}
    T = WR._load("refc_v3_train_s3_warm_rehearsal_test", WR.TRAINER)
    with pytest.MonkeyPatch.context() as mp:
        for k in ("REFCV7_REPO", "REFCV7_KIT", "REFCV7_REMAP_OVERRIDES", "REFCV6_REMAP_OVERRIDES"):
            mp.delenv(k, raising=False)
        mp.setenv("REFCV6_REPO", str(STACK.parent))
        off = W.build_trainer_objects(T, argvs["off"])
        state = a1_like_state(T, off)
        yield type("Rig", (), dict(d=d, T=T, argvs=argvs, state=state))


def a1_like_state(T, off: dict) -> dict:
    """A checkpoint of the shape `train()` writes for an L8-OFF run: model / opt (after one real step) / step / data_pos / param_names / ema."""
    model, args, opt = off["model"], off["args"], off["opt"]
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in model.parameters():                      # every tensor differs from a fresh build's: the bit-exact check cannot be vacuous
            p.add_(torch.randn(p.shape, generator=g) * 0.01)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, generator=g) * 1e-3
    opt.step()
    opt.zero_grad()
    ema = T._wema.WeightEMA(model, float(args.ema_decay))
    ema.num_updates = 12478
    for k in ema.shadow:
        ema.shadow[k] = ema.shadow[k] + torch.randn(ema.shadow[k].shape, generator=g) * 0.01
    name = {id(p): n for n, p in model.named_parameters()}
    return {"model": {k: v.detach().clone() for k, v in model.state_dict().items()}, "opt": copy.deepcopy(opt.state_dict()), "step": 12478,
            "data_pos": {"scheme": T.ResumableEpochSampler.SCHEME, "epoch": 2, "batch": 54, "n": 997, "seed": 0, "batch_size": int(args.batch)},
            "param_names": [name[id(p)] for gr in opt.param_groups for p in gr["params"]], "ema": ema.state_dict()}


def fresh(rig, arm: str):
    """A new trainer build of R10-H / R10-F (model, args, optimiser): every test starts from the fresh, not-yet-restarted state a launch has."""
    return W.build_trainer_objects(rig.T, rig.argvs[arm])


def state_of(rig):
    s = dict(rig.state)
    s["model"] = {k: v.clone() for k, v in rig.state["model"].items()}
    s["opt"] = copy.deepcopy(rig.state["opt"])
    s["ema"] = copy.deepcopy(rig.state["ema"])
    return s


# ------------------------------------------------------------------------------------------------------------------------------ the A1-like state has A1's shape
def test_the_a1_like_state_has_the_shape_of_the_real_checkpoint(rig):
    s = rig.state
    reopened = [k for k in s["model"] if k.startswith(W.STRATEGIC_PREFIXES)]
    assert reopened and not any(k.startswith("r10_tgp.") or "r10_goal_" in k for k in s["model"])        # L8-A absent, strategic present (A1: 14 keys)
    assert not (set(reopened) & set(s["param_names"]))                                                     # frozen: no optimiser entry (A1: 0 of 14)
    assert not (set(reopened) & set(s["ema"]["shadow"]))                                                   # ... and no EMA shadow
    assert len(s["opt"]["state"]) > 0 and "rng" not in s                                                   # A1: Adam state present, NO `rng`


# ------------------------------------------------------------------------------------------------------------------------------ MEASURED DEFECT
def test_the_trainers_union_restart_refuses_the_a1_shaped_state_optimiser(rig):
    """The defect, pinned as it stands: `remap_optimizer_state` counts only the declared union as new, so the six re-opened strategic modules (trainable under
    `--r10-strategic-tac`, but absent from A1's optimiser) break its by-position re-key. The real A1 checkpoint hits this at group 1 (506 vs 520)."""
    objs = fresh(rig, "H")
    with pytest.raises(SystemExit, match="refusing to re-key by position"):
        U.warm_resume(objs["model"], objs["opt"], state_of(rig), objs["admitted"])


def test_the_trainers_union_restart_accepts_the_a1_shaped_state(rig):          # was a strict xfail pinning the defect; FIXED by the MM 2026-12-11
    objs = fresh(rig, "H")
    W.run_warm_restart(rig.T, objs, state_of(rig), reseed=None, assume_opt_fix=False)


def test_the_trainers_union_restart_refuses_the_a1_shaped_ema_too(rig):
    objs = fresh(rig, "H")
    s = state_of(rig)
    from unittest import mock
    U.warm_resume(objs["model"], objs["opt"], s, objs["admitted"], reopened=U.reopened_for(objs["args"]))   # the optimiser half WITH the declared set
    ema_sd, _ = rig.T._resume_ema_guard(s, objs["args"])
    ema = rig.T._wema.WeightEMA(objs["model"], float(objs["args"].ema_decay))
    with pytest.raises(SystemExit, match="live tensors outside the union are absent"):
        U.extend_ema_state(ema_sd, ema, objs["model"], objs["admitted"])


# ------------------------------------------------------------------------------------------------------------------------------ steps 2-4 and 6, with the proposed fix
@pytest.mark.parametrize("arm", ["H", "F"])
def test_the_union_warm_restart_on_an_a1_shaped_state_with_the_proposed_fix(rig, arm):
    objs = fresh(rig, arm)
    rec = W.run_warm_restart(rig.T, objs, state_of(rig), reseed=1, assume_opt_fix=True)
    n_a1 = len(rig.state["model"])
    assert rec["a_bit_exact"]["n_bit_equal"] == rec["a_bit_exact"]["n_a1_tensors"] == n_a1 and rec["a_bit_exact"]["max_abs_diff"] == 0.0
    b = rec["b_missing_keys"]
    assert b["n_new_keys"] == len(set(objs["model"].state_dict()) - set(rig.state["model"])) > 0
    assert set(b["declared_prefixes"]) == {"r10_tgp"} and b["n_new_param_numel"] > 0
    assert rec["c_strategic"]["n_in_new_keys"] == 0 and rec["c_strategic"]["n_param_tensors_in_a1_optimizer"] == 0 and rec["c_strategic"]["n_keys"] == 14
    d = rec["d_optimizer"]
    assert d["exp_avg_equal"] == d["exp_avg_sq_equal"] == d["step_equal"] == d["n_a1_with_state"] > 0 and d["new_params_with_state"] == []
    e = rec["e_ema"]
    assert e["n_added"] == e["n_added_declared_new_keys"] + e["n_added_reopened_strategic"] and e["n_added_reopened_strategic"] == 14
    assert e["n_a1_shadow_bit_equal_after_load"] == e["n_a1_shadow"]
    assert rec["reseed"]["perm_differs"] and rec["reseed"]["second_call_deterministic"] and rec["reseed"]["step_unchanged"] == 12478
    assert rec["reseed"]["a1_ckpt_has_rng_state"] is False and rec["reseed"]["dedicated_r8_gen_touched_by_reseed"] is True   # MM 2026-12-11 fix: was False (r8_gen replayed seed 0)
    assert rec["reseed"]["r8_gen"]["differs_from_build_seed"] and rec["reseed"]["r8_gen"]["reseeded_seed"] != rec["reseed"]["r8_gen"]["build_seed"]
    assert all(rec["red_arms"][k]["refused"] and rec["red_arms"][k]["names_the_cause"] for k in ("delete_one_a1_key", "add_one_undeclared_key", "half_warm_one_tgp_key"))


# ------------------------------------------------------------------------------------------------------------------------------ the RED arms, one by one, and the rehearsal's own regression
def _warm_ready(rig):
    objs = fresh(rig, "H")
    return objs, state_of(rig)


def test_red_a_deleted_a1_key_refuses_naming_it(rig):
    objs, s = _warm_ready(rig)
    key = next(k for k in sorted(s["model"]) if k.startswith("core.decoder.") and "anchor" not in k)
    del s["model"][key]
    with pytest.raises(SystemExit, match="missing keys outside the declared union") as e:
        U.warm_resume(objs["model"], objs["opt"], s, objs["admitted"])
    assert key in str(e.value)


def test_red_an_undeclared_key_refuses_naming_it(rig):
    objs, s = _warm_ready(rig)
    s["model"]["core.decoder.undeclared_probe.weight"] = torch.zeros(2, 2)
    with pytest.raises(SystemExit, match="unexpected keys") as e:
        U.warm_resume(objs["model"], objs["opt"], s, objs["admitted"])
    assert "undeclared_probe" in str(e.value)


def test_red_a_half_warm_state_never_takes_the_union_path(rig):
    """ONE TGP key present: the trainer's branch is `needs_warm_restart` False -> the STRICT load, which names the missing keys."""
    objs, s = _warm_ready(rig)
    key = next(k for k in sorted(objs["model"].state_dict()) if k.startswith("r10_tgp."))
    s["model"][key] = objs["model"].state_dict()[key].detach().clone()
    assert U.needs_warm_restart(s, objs["admitted"]) is False
    with pytest.raises(RuntimeError, match="Missing key"):
        objs["model"].load_state_dict(s["model"])
    with pytest.raises(SystemExit, match="use the strict resume"):
        U.warm_resume(objs["model"], objs["opt"], s, objs["admitted"])


def test_the_untouched_state_is_the_control_of_every_red_arm(rig):
    objs, s = _warm_ready(rig)
    assert U.needs_warm_restart(s, objs["admitted"]) is True
    with pytest.raises(SystemExit):                                         # (the optimiser defect, not the key check: the key check ACCEPTED the state)
        U.warm_resume(objs["model"], objs["opt"], s, objs["admitted"])
    assert not set(objs["model"].state_dict()) - set(s["model"]) - {k for k in objs["model"].state_dict() if U.is_declared(k, objs["admitted"])}


def test_red_the_rehearsals_own_red_arms_go_red_when_the_loader_is_lax(rig, monkeypatch):
    """A `load_model` that accepts any key set makes the three arms NOT refuse: `red_arms` must FAIL (the arms test the refusal, they do not assume it)."""
    objs, s = _warm_ready(rig)

    def lax(model, state_model, admitted):
        res = model.load_state_dict(state_model, strict=False)
        return {"new_keys": list(res.missing_keys), "by_lever": {"r10_tgp": list(res.missing_keys)}}
    monkeypatch.setattr(U, "load_model", lax)
    with pytest.raises(W.RehearsalFail, match="RED arm"):
        W.red_arms(rig.T, objs, s, sorted(set(objs["model"].state_dict()) - set(s["model"])))


# ------------------------------------------------------------------------------------------------------------------------------ --r10-reseed
def test_reseed_changes_the_order_keeps_step_and_seed_is_deterministic_and_refuses_misuse(rig):
    objs, s = _warm_ready(rig)
    rec = W.reseed_record(rig.T, objs["args"], s, 1, objs["model"])
    assert rec["perm_differs"] and rec["second_call_deterministic"] and rec["seed_unchanged"] == 0 and rec["step_unchanged"] == 12478
    assert rec["sampler_after"] == {"seed": 1, "epoch": 2, "skip_batches": 0}
    assert all(v["refused"] and v["names_the_cause"] for v in rec["refusals"].values())
    assert rec["global_streams"]["deterministic_in_N"] and rec["global_streams"]["differs_for_other_N"]


def test_the_reseed_with_no_rng_in_the_checkpoint_does_not_touch_the_dedicated_generators(rig):
    """MEASURED (A1's ckpt.pt has no `rng`): the trainer falls back to `seed_global_streams(N)`, which seeds torch / numpy / python only. The decoder's dedicated
    `r8_gen` (the TGP / man-TF / r8 teacher coins) keeps the seed-0 stream -- the seed-1 pair shares it with the seed-0 pair."""
    from tanitad.train import r10_s3_run as R
    objs, s = _warm_ready(rig)
    gen = objs["model"].core.decoder.r8_gen
    before = gen.get("cpu").get_state().clone()
    R.seed_global_streams(1)
    assert torch.equal(before, gen.get("cpu").get_state())
    st = rig.T.rng_state_capture(objs["model"])
    out = R.reseed_rng_state(st, 1)                                             # the path a checkpoint WITH rng takes: it does reach the dedicated streams
    assert all(not torch.equal(st["dedicated"][o][k], out["dedicated"][o][k]) for o in st["dedicated"] for k in st["dedicated"][o])


# ------------------------------------------------------------------------------------------------------------------------------ step 5
@pytest.mark.parametrize("arm", ["H", "F"])
def test_one_forward_and_backward_reach_the_groups_and_the_exact_zero_controls(rig, arm):
    objs = fresh(rig, arm)
    W.run_warm_restart(rig.T, objs, state_of(rig), reseed=None, assume_opt_fix=True)       # A1's trained gates / tensors are in the model, as at the fire
    batch = W.synthetic_batch(rig.T, objs["cfg"], objs["args"])
    rec = W.step_forward_backward(rig.T, objs, arm.lower(), batch=batch)
    assert rec["batch_size"] == 1 and not rec["nonfinite_terms"] and rec["n_terms"] > 5
    assert rec["groups"]["tgp_head"]["grad_abs_sum"] > 0.0 and rec["groups"]["strategic_reopened"]["grad_abs_sum"] > 0.0
    assert rec["l8_terms_to_encoder_abs"] == 0.0 and rec["total_loss_to_encoder_abs"] > 0.0
    if arm == "H":
        assert rec["groups"]["phi_tac"]["grad_abs_sum"] > 0.0 and rec["groups"]["goal_mod"]["grad_abs_sum"] > 0.0
        assert rec["control_exact_zero_in_h"]["value"] == 0.0
    else:
        assert rec["uplink_probe"]["planner_abs"] == 0.0 and rec["uplink_probe"]["control_abs"] > 0.0
        assert rec["groups"]["goal_mod"]["grad_abs_sum"] == 0.0 and rec["groups"]["goal_sel"]["grad_abs_sum"] == 0.0
