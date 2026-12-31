"""R10-BEV dose controller (REFCV10_PLAN L3: "put the loss under the existing map-share dose controller") -- `tanitad/train/bev_dose_ctl.py`.

The K2DC design on the `r10_bev_sem` term, as a SECOND INSTANCE (`map_dose_ctl.py` is not touched). The CLAUDE.md "built, tested, unreachable" rules, one hop per test:

  A  the flags, their OFF defaults, the pin's refusals                                   (argv -> pin_args)
  B  the maths IS K2DC's (same numbers in, same numbers out, other names)                (the design is not re-derived)
  C  REACHABILITY: argv -> controller -> `model._w_r10_bev_sem` -> `refcv10_bevsem.loss_term` -> the loss, on the REAL tiny model;
     a NON-ZERO weight update when the share is off target; the share RE-READ at the new weight is the target; a control that reads
     EXACTLY the static weight when the controller is off; the fp32-replay path reads the same share
  D  MUTATION: delete the line that applies the controlled weight  ->  C goes RED; delete any trainer hop  ->  the wiring check goes RED
  E  checkpoint + resume (incl. the ONE warm-restart exemption)      F  G-DVB      G  the launch gate (static / smoke argv / live rows / attach / cost)
  H  flags OFF: no controller, no key, no row, `grad_share` reads what it read before
"""
from __future__ import annotations

import copy
import inspect
import re
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent), str(HERE.parent / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refc_v3_train as T  # noqa: E402
import launch_gate as LG  # noqa: E402
import r10_pin_state as H  # noqa: E402  (state-aware helpers: the calibration pins open or written)
import test_r10_bevsem as R  # noqa: E402  (the rig: the real tiny RefCV3 model + the 10 cm branch + the BEV-semantic head)
from tanitad.refs import refcv10_bevsem as B  # noqa: E402
from tanitad.train import bev_dose_ctl as C  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402
from tanitad.train import map_dose_ctl as M  # noqa: E402

TRAINER_SRC = Path(T.__file__).read_text(encoding="utf-8")
BASE = ["--arm", "hier", "--out", "z", "--log-every", "2", "--steps", "10", "--r10-bev-sem", "--w-r10-bev-sem", "1.0",
        "--r10-bev-labels", "/x/l.npz", "--r10-bev-labels-md5", "0" * 32]
DOSE = ["--r10-bev-share-target", "0.30", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.0001,10000"]


def _parse(extra=(), base=BASE):
    return T.build_parser().parse_args(list(base) + list(extra))


# =========================================================================== #
# A  the flags and the pin                                                     #
# =========================================================================== #
def test_A_the_four_flags_parse_to_their_DISABLED_defaults():
    a = _parse()
    assert (a.r10_bev_share_target, a.r10_bev_share_every, a.r10_bev_share_group, a.r10_bev_w_bounds) == (None, 250, "trunk", "0.1,10")
    assert {d: getattr(a, d) for d in C.FLAGS} == C.DEFAULTS and C.controller_for(a) is None and not C.is_on(a)
    C.pin_args(a)                                                                           # OFF + defaults: a no-op


def test_A_a_coherent_declaration_passes_and_builds_the_controller():
    a = _parse(DOSE)
    C.pin_args(a)
    c = C.controller_for(a)
    assert isinstance(c, M.MapDoseController) and (c.target, c.every, c.group, c.lo, c.hi, c.w_init, c.w_eff) == (0.30, 2, "trunk", 1e-4, 1e4, 1.0, 1.0)


@pytest.mark.parametrize("extra,needle", [
    (["--r10-bev-share-every", "5"], "is unset"),                                            # a stray flag without the target: declared, never built
    (["--r10-bev-w-bounds", "1,25"], "is unset"),
    (["--r10-bev-share-group", "layer2"], "is unset"),
    (["--r10-bev-share-target", "0"], "0 < target < 1"),
    (["--r10-bev-share-target", "1.0"], "0 < target < 1"),
    (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "3"], "multiple of --log-every"),
    (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "12"], "never fire"),
    (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "5,3"], "r10-bev-w-bounds"),
    (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "2,10"], "outside --r10-bev-w-bounds"),   # the initial 1.0 lies below LO
    (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.1,0.5"], "outside --r10-bev-w-bounds"),
])
def test_A_RED_every_incoherent_declaration_refuses(extra, needle):
    with pytest.raises(SystemExit, match=needle):
        C.pin_args(_parse(extra))


def test_A_RED_the_target_needs_the_lever_and_a_positive_initial_weight():
    off = [x for x in BASE if x != "--r10-bev-sem"][:]
    i = off.index("--w-r10-bev-sem")
    with pytest.raises(SystemExit, match="needs --r10-bev-sem"):
        C.pin_args(_parse(["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2"], base=off[:i] + off[i + 2:] + ["--w-r10-bev-sem", "0.0"]))
    on0 = list(BASE)
    on0[on0.index("--w-r10-bev-sem") + 1] = "0.0"
    with pytest.raises(SystemExit, match="INITIAL weight"):
        C.pin_args(_parse(DOSE, base=on0))


def test_A_the_trainers_pin_reaches_pin_args():
    assert "    _bdc.pin_args(args)" in TRAINER_SRC and TRAINER_SRC.index("    _mdc.pin_args(args)") < TRAINER_SRC.index("    _bdc.pin_args(args)")


# =========================================================================== #
# B  the maths is K2DC's                                                       #
# =========================================================================== #
@pytest.mark.parametrize("w,na,nt,pr", [(1.0, 0.8, 2.0, 0.3), (2.5, 0.05, 3.0, 0.01), (1.0, 1.2, 1.3, 0.95)])
def test_B_the_same_probe_numbers_give_the_same_decision_as_the_K2DC_controller(w, na, nt, pr):
    k = M.MapDoseController(0.10, 250, "trunk", 0.1, 10.0, w)
    b = C.TermDoseController(0.10, 250, "trunk", 0.1, 10.0, w)
    rk = k.fire({"dcp_trunk_norm_map_hires": na, "dcp_trunk_norm_total": nt, "dcp_trunk_proj_map_hires": pr}, 250)
    rb = b.fire({"dcbp_trunk_norm_r10_bev_sem": na, "dcbp_trunk_norm_total": nt, "dcbp_trunk_proj_r10_bev_sem": pr}, 250)
    for key in ("w_before", "w_eff", "share_read", "share_pred", "clamped", "target"):
        a_, b_ = rk["dc_" + key], rb["dcb_" + key]
        assert a_ == b_ or (a_ != a_ and b_ != b_), (key, a_, b_)
    assert k.w_eff == b.w_eff and b.n_fired == 1


def test_B_a_probe_row_without_the_term_refuses_and_the_map_probe_is_not_a_substitute():
    b = C.TermDoseController(0.10, 250, "trunk", 0.1, 10.0, 1.0)
    with pytest.raises(SystemExit, match="refusing to hold a dose on nothing"):
        b.fire({"dcp_trunk_norm_map_hires": 1.0, "dcp_trunk_norm_total": 1.0, "dcp_trunk_proj_map_hires": 0.1}, 250)


def test_B_a_non_finite_reading_holds_the_weight():
    b = C.TermDoseController(0.10, 250, "trunk", 0.1, 10.0, 1.5)
    r = b.fire({"dcbp_trunk_norm_r10_bev_sem": float("nan"), "dcbp_trunk_norm_total": 1.0, "dcbp_trunk_proj_r10_bev_sem": 0.1}, 250)
    assert b.w_eff == 1.5 and r["dcb_w_eff"] == 1.5 and r["dcb_clamped"] == 1.0


# =========================================================================== #
# C  REACHABILITY on the real tiny model                                       #
# =========================================================================== #
_BUF0 = {}


def _losses(model, batch, seed=7):
    """`compute_losses_v3` from a FIXED buffer state (the training forward updates `core.lat_log_prior` / `core.lon_log_prior`; test_map_dose_ctl's trick)."""
    st = _BUF0.setdefault(id(model), {n: b.detach().clone() for n, b in model.named_buffers()})
    with torch.no_grad():
        for n, b in model.named_buffers():
            if n in st:
                b.copy_(st[n])
    torch.manual_seed(seed)
    return T.compute_losses_v3(model, batch, "cpu", log_metrics=False)


def _rig(args, bdc=C):
    """The real tiny model with the head attached from ARGV (`refcv10_bevsem.attach`), the dataset-side batch, and the controller `controller_for(args)` builds."""
    model, cfg = R._build(grad_ckpt=False)                    # `autograd.grad` (the share probe) does not support the 10 cm branch's gradient checkpointing
    B.attach(model, args)
    model.train()
    ctl = bdc.controller_for(args)                           # the SAME module the hops come from (a mutant module builds its own mutant controller)
    if ctl is not None:
        setattr(model, bdc.MODEL_ATTR, ctl)
    return model, R._batch(cfg), ctl


def _run_loop(bdc, args, steps, *, lr=0.0):
    """The trainer's own three hops around the REAL `compute_losses_v3` (the SAME functions train() calls). -> (records, model, batch)."""
    model, batch, ctl = _rig(args, bdc)
    groups = bdc.groups_for(model, ctl) if ctl is not None else {}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr) if lr else None
    recs = []
    for step in range(steps):
        replay = bdc.probe_before_forward(ctl, model, step + 1, groups, lambda: _losses(model, batch), T.TRAJ_WEIGHT)
        losses = _losses(model, batch)
        w_used = float(model._w_r10_bev_sem)
        row = bdc.read_after_losses(ctl, model, losses, step + 1, groups, T.TRAJ_WEIGHT, replay)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        bdc.apply_weight(ctl, model, row)
        if opt is not None:
            opt.step()
        recs.append({"step": step + 1, "w_used": w_used, "w_after": float(model._w_r10_bev_sem), "row": row, "term": float(losses["r10_bev_sem"]),
                     "loss": float(losses["loss"])})
    return recs, model, batch


def _reachability(bdc):
    """THE reachability check (also the mutation target): argv -> controller -> the weight attribute `loss_term` multiplies by -> the loss. Needs
    a firing that moves the weight, the model attribute to carry the solved weight afterwards, and the NEXT loss to contain exactly (w_new - w_old) x term."""
    args = _parse(DOSE)
    recs, model, batch = _run_loop(bdc, args, 5)
    assert [bool(r["row"]) for r in recs] == [False, True, False, True, False]                       # rows 2 and 4 fire
    assert recs[0]["w_used"] == 1.0 and recs[1]["w_used"] == 1.0                                       # the firing step ran at the OLD weight
    w1 = recs[1]["row"]["dcb_w_eff"]
    assert w1 != 1.0 and abs(recs[1]["row"]["dcb_share_read"] - 0.30) > 1e-3, "vacuous: the share at the initial weight was already the target"
    assert recs[1]["w_after"] == w1, "the solved weight never reached model._w_r10_bev_sem"             # <- the mutation target
    assert recs[2]["w_used"] == w1 and recs[2]["w_after"] == w1                                        # acts from the NEXT step; a non-firing step leaves it alone
    model._w_r10_bev_sem = 1.0
    old = _losses(model, batch)
    model._w_r10_bev_sem = w1
    new = _losses(model, batch)
    d_loss, want = float(new["loss"]) - float(old["loss"]), (w1 - 1.0) * float(new["r10_bev_sem"])
    assert abs(d_loss - want) < 1e-5 * max(1.0, abs(want)), (d_loss, want)                              # the LOSS multiplies by it
    return recs, model, batch, w1


def test_C_REACHABILITY_argv_to_the_controller_to_the_weight_on_the_term_to_the_loss():
    recs, model, batch, w1 = _reachability(C)
    assert abs(recs[1]["row"]["dcb_share_pred"] - 0.30) < 1e-9
    # the share RE-READ at the new weight (no optimiser step in between: the graph the controller solved on) is the TARGET
    losses = _losses(model, batch)
    row = GS.measure(GS.term_tensors(losses, GS.weights_of(model, T.TRAJ_WEIGHT), ("r10_bev_sem",)), losses["loss"], GS.param_groups(model))
    assert abs(row["gs_trunk_proj_r10_bev_sem"] - 0.30) < 2e-4, row["gs_trunk_proj_r10_bev_sem"]


def test_C_a_firing_row_carries_the_logged_keys_under_its_own_prefixes():
    recs, _, _ = _run_loop(C, _parse(DOSE), 2)
    row = recs[1]["row"]
    assert {"dcb_w_before", "dcb_w_eff", "dcb_share_read", "dcb_share_pred", "dcb_clamped", "dcb_target"} <= set(row)
    assert any(k.startswith("dcbp_trunk_proj_r10_bev_sem") for k in row) and not any(k.startswith(("dc_", "dcp_", "gs_")) for k in row)
    assert row["dcb_target"] == 0.30 and recs[0]["row"] == {}


def test_C_CONTROL_controller_off_the_weight_is_EXACTLY_the_static_value_at_every_step():
    recs, model, _ = _run_loop(C, _parse(), 6, lr=1e-4)                                                 # DOSE absent: lever ON at the fixed weight 1.0
    assert not hasattr(model, C.MODEL_ATTR)
    assert all(r["w_used"] == 1.0 and r["w_after"] == 1.0 and r["row"] == {} for r in recs)


def test_C_CONTROL_controller_on_but_not_yet_due_the_weight_is_exactly_the_initial_value_until_the_first_firing():
    recs, _, _ = _run_loop(C, _parse(["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "4", "--r10-bev-w-bounds", "0.0001,10000"]), 4, lr=1e-4)
    assert [r["w_used"] for r in recs] == [1.0] * 4 and [bool(r["row"]) for r in recs] == [False, False, False, True] and recs[3]["w_after"] != 1.0


def test_C_the_total_loss_is_identical_with_the_controller_on_up_to_the_first_firing():
    on, _, _ = _run_loop(C, _parse(DOSE), 2)
    off, _, _ = _run_loop(C, _parse(), 2)
    assert on[0]["loss"] == off[0]["loss"] and on[0]["term"] == off[0]["term"] and on[1]["loss"] == off[1]["loss"]    # firing at row 2 acts from step 3


def test_C_the_fp32_replay_path_reads_the_same_share(monkeypatch):
    """Under a bf16 trunk the reading is taken on an fp32 replay of the step (`dcbp_fp32_replay`). On CPU no bf16 lever exists, so one is faked: the replay
    runs (RNG forked, buffers restored) and must read what the plain path reads."""
    class _Lever:
        memory_levers = {"bf16": True}
    plain, _, _ = _run_loop(C, _parse(DOSE), 2)
    monkeypatch.setattr(GS, "bf16_levers", lambda model: [_Lever()])
    rep, _, _ = _run_loop(C, _parse(DOSE), 2)
    assert rep[1]["row"].get("dcbp_fp32_replay") == 1.0 and "dcbp_fp32_replay" not in plain[1]["row"]
    assert rep[1]["row"]["dcb_w_eff"] == pytest.approx(plain[1]["row"]["dcb_w_eff"], rel=1e-6)
    assert rep[1]["row"]["dcb_share_read"] == pytest.approx(plain[1]["row"]["dcb_share_read"], rel=1e-6)


def test_C_the_gradient_share_instrument_can_name_the_term():
    """`--grad-share-terms r10_bev_sem` parses and separates the term (K7 on the BEV loss); `rest` is derived."""
    assert GS.parse_keep("tac_v6,map_hires,r10_bev_sem") == ("map_hires", "tac_v6", "r10_bev_sem")
    model, batch, _ = _rig(_parse())
    losses = _losses(model, batch)
    terms = GS.term_tensors(losses, GS.weights_of(model, T.TRAJ_WEIGHT), ("r10_bev_sem",))
    assert set(terms) == {"r10_bev_sem", "rest"}
    row = GS.measure(terms, losses["loss"], GS.param_groups(model))
    assert 0.0 < row["gs_trunk_proj_r10_bev_sem"] < 1.0 and row["gs_trunk_norm_r10_bev_sem"] > 0.0


# =========================================================================== #
# D  MUTATIONS                                                                 #
# =========================================================================== #
def _mutant(drop):
    src = Path(C.__file__).read_text(encoding="utf-8").replace(chr(13), "")
    assert src.count(drop) == 1, drop
    pad = drop[:len(drop) - len(drop.lstrip())]
    mod = types.ModuleType("bev_dose_ctl_mutant")
    mod.__file__ = C.__file__
    exec(compile(src.replace(drop, pad + "pass"), "bev_dose_ctl_mutant.py", "exec"), mod.__dict__)
    return mod


def test_D_MUTATION_deleting_the_line_that_applies_the_controlled_weight_makes_the_reachability_test_RED():
    _reachability(C)                                                                                    # GREEN on the real module (the control)
    mut = _mutant("        setattr(model, WEIGHT_ATTR, float(ctl.w_eff))")
    with pytest.raises((AssertionError, SystemExit)) as ei:             # RED either on the model-attribute assert or on hop 2's own desync refusal at the next firing
        _reachability(mut)
    assert "never reached model._w_r10_bev_sem" in str(ei.value) or "!= the controller's w_eff" in str(ei.value)


def test_D_MUTATION_a_controller_that_never_updates_w_eff_makes_the_reachability_test_RED():
    mut = _mutant("            self.w_eff = float(k)")
    with pytest.raises(AssertionError):
        _reachability(mut)


_HOPS = (("add_arguments", "_bdc.add_arguments(g8)"), ("pin", "_bdc.pin_args(args)"), ("dvb", "_bdc.register_dvb_levers(_dvb.register)"),
         ("build", "_bdose = _bdc.controller_for(args)"), ("attach", "setattr(model, _bdc.MODEL_ATTR, _bdose)"),
         ("groups", "_bdose_groups = _bdc.groups_for(model, _bdose)"), ("resume", "_bdc.resume_guard(state, _bdose, warm_restart="),
         ("w_init", "setattr(model, _bdc.WEIGHT_ATTR, float(_bdose.w_eff))"), ("hop1", "_bdose_replay = _bdc.probe_before_forward("),
         ("hop2", "_bdose_row = _bdc.read_after_losses(_bdose, model, losses, step + 1"), ("hop3", "_bdc.apply_weight(_bdose, model, _bdose_row)"),
         ("row", "row.update(_bdose_row)"))


def _wiring_problems(src):
    out = [n for n, needle in _HOPS if needle not in src]
    if src.count("**_bdc.ckpt_extra(model)") != 2:                                                    # the inline loop save + `_ckpt_payload`
        out.append("ckpt_extra x2")
    return out


def test_D_the_trainer_wires_every_hop_and_MUTATION_deleting_any_hop_from_a_copy_goes_RED():
    assert _wiring_problems(TRAINER_SRC) == []
    for name, needle in _HOPS:
        assert _wiring_problems(TRAINER_SRC.replace(needle, "# deleted")) == [name], name
    assert _wiring_problems(TRAINER_SRC.replace("**_bdc.ckpt_extra(model), ", "", 1)) == ["ckpt_extra x2"]


def test_D_the_hops_run_in_the_trainers_order_probe_then_forward_then_read_then_backward_then_apply():
    pos = [TRAINER_SRC.index(n) for n in ("_bdose_replay = _bdc.probe_before_forward(", "_bdose_row = _bdc.read_after_losses(", "losses[\"loss\"].backward()\n        if _cd_sub",
                                          "_bdc.apply_weight(_bdose, model, _bdose_row)")]
    assert pos == sorted(pos) and len(set(pos)) == 4


# =========================================================================== #
# E  checkpoint + resume                                                       #
# =========================================================================== #
def _ctl(w=1.0):
    return C.TermDoseController(0.10, 250, "trunk", 0.1, 10.0, w)


def test_E_ckpt_extra_carries_w_eff_and_is_empty_when_OFF():
    m = types.SimpleNamespace()
    assert C.ckpt_extra(m) == {}
    c = _ctl()
    c.w_eff = 3.5
    m._r10_bev_dose_ctl = c
    assert C.ckpt_extra(m)["r10_bev_dose_ctl"]["w_eff"] == 3.5 and set(C.ckpt_extra(m)) == {"r10_bev_dose_ctl"}


def test_E_resume_restores_w_eff_and_refuses_a_changed_state():
    c = _ctl()
    c.w_eff = 3.5
    st = {"r10_bev_dose_ctl": c.state_dict()}
    fresh = _ctl()
    C.resume_guard(st, fresh)
    assert fresh.w_eff == 3.5
    for bad in (C.TermDoseController(0.20, 250, "trunk", 0.1, 10.0, 1.0), C.TermDoseController(0.10, 100, "trunk", 0.1, 10.0, 1.0),
                C.TermDoseController(0.10, 250, "layer2", 0.1, 10.0, 1.0), C.TermDoseController(0.10, 250, "trunk", 0.2, 10.0, 1.0)):
        with pytest.raises(SystemExit, match="resume REFUSED"):
            C.resume_guard(st, bad)


def test_E_RED_the_resume_rules_off_on_and_the_ONE_warm_restart_exemption():
    c = _ctl()
    st = {"r10_bev_dose_ctl": c.state_dict()}
    with pytest.raises(SystemExit, match="no --r10-bev-share-target"):
        C.resume_guard(st, None)                                                                         # OFF + a checkpoint that carries it
    C.resume_guard({}, None)                                                                             # OFF + OFF
    with pytest.raises(SystemExit, match="not the head's warm restart"):
        C.resume_guard({"model": {}}, _ctl())                                                            # ON + no state, a strict resume
    w = _ctl(2.0)
    C.resume_guard({"model": {}}, w, warm_restart=True)                                                  # A1's checkpoint: starts at the initial weight
    assert w.w_eff == 2.0
    with pytest.raises(SystemExit, match="outside"):
        bad = dict(st["r10_bev_dose_ctl"], w_eff=99.0)
        C.resume_guard({"r10_bev_dose_ctl": bad}, _ctl())


def test_E_the_trainers_warm_restart_exemption_is_keyed_on_the_head_and_the_checkpoint_payload_key_is_stable():
    assert "warm_restart=bool(_r10b.is_on(args) and not _r10bres.state_has_new_keys(state))" in TRAINER_SRC
    assert C.STATE_KEY == "r10_bev_dose_ctl" and M.STATE_KEY == "map_dose_ctl" and C.STATE_KEY != M.STATE_KEY


# =========================================================================== #
# F  G-DVB                                                                     #
# =========================================================================== #
def test_F_the_four_flags_are_registered_built_levers_and_the_registry_covers_the_parser():
    assert all(D.REGISTRY[d].kind == "built" for d in C.FLAGS)
    assert set(D.REGISTRY) == {a.dest for a in T.build_parser()._actions if a.dest != "help"}


def test_F_built_equals_argv_and_each_mismatch_is_named_by_flag():
    model = types.SimpleNamespace()
    assert C.dvb_check(model, _parse()) == []                                                            # OFF / OFF
    assert [m.lever for m in C.dvb_check(model, _parse(DOSE))] == ["--r10-bev-share-target"]            # declared, never built (the defect class)
    model._r10_bev_dose_ctl = C.controller_for(_parse(DOSE))
    assert C.dvb_check(model, _parse(DOSE)) == []
    assert [m.lever for m in C.dvb_check(model, _parse())] == ["--r10-bev-share-target"]                 # built, not declared
    for extra, flag in ((["--r10-bev-share-target", "0.2", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.0001,10000"], "--r10-bev-share-target"),
                        (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "4", "--r10-bev-w-bounds", "0.0001,10000"], "--r10-bev-share-every"),
                        (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.001,10000"], "--r10-bev-w-bounds"),
                        (["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-share-group", "layer2", "--r10-bev-w-bounds", "0.0001,10000"],
                         "--r10-bev-share-group")):
        assert [m.lever for m in C.dvb_check(model, _parse(extra))] == [flag], extra
        assert [m.lever for m in D.REGISTRY[flag.lstrip("-").replace("-", "_")].check(model, _parse(extra))] == [flag]


def test_F_the_group_must_exist_on_the_built_model(monkeypatch):
    monkeypatch.setitem(GS.GROUP_PREFIXES, "empty", ("zzz.",))
    model, _, ctl = _rig(_parse(["--r10-bev-share-target", "0.3", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.0001,10000"]))
    assert C.groups_for(model, ctl)["trunk"]
    ctl.group = "empty"                                                                                   # a group no trainable parameter lies in
    with pytest.raises(SystemExit, match="the share cannot be read"):
        C.groups_for(model, ctl)


# =========================================================================== #
# G  the launch gate                                                           #
# =========================================================================== #
R10_ARGV = HERE.parent / "ops/runs.d/nt-r10bev-s0.argv.json"


def _strip_dose(a):
    """The argv without the four dose flags (and their values): the lever at its fixed weight."""
    out, skip = [], False
    for x in a:
        if skip:
            skip = False
        elif x in LG._BDC_FLAGS:
            skip = True
        else:
            out.append(x)
    return out


# The dose under test: the WRITTEN pin (`launch_gate._R10B_DOSE_CAL`) when the MM has filled it, else a STAND-IN calibration (PREREG_R10BEV sec. 8 S2.2/S2.3:
# w_cal and [0.833, 1.167] x w_cal at 3 sf; tests only, never a measurement). The same assertions hold in both pin states.
CAL_W, CAL_BOUNDS = H.bev_cal(LG)
BD_LO, BD_HI = (float(x) for x in CAL_BOUNDS.split(","))


def _arm_argv():
    """The committed arm's argv with the label paths filled AND the two dose flags at the calibration under test: the committed placeholders are replaced by the
    stand-in while the pin is open; once the pin is written the committed argv must carry EXACTLY the pin (asserted) and is used as it is."""
    import json
    a = json.loads(R10_ARGV.read_text(encoding="utf-8"))["argv"]
    if LG._R10B_DOSE_CAL is None:
        assert a[a.index("--w-r10-bev-sem") + 1] == "PENDING-CALIBRATION" and a[a.index("--r10-bev-w-bounds") + 1] == "PENDING-CALIBRATION"
    else:
        assert (a[a.index("--w-r10-bev-sem") + 1], a[a.index("--r10-bev-w-bounds") + 1]) == (CAL_W, CAL_BOUNDS)
    a = [(CAL_W if (i and a[i - 1] == "--w-r10-bev-sem") else CAL_BOUNDS if (i and a[i - 1] == "--r10-bev-w-bounds") else x) for i, x in enumerate(a)]
    return [x.replace("@@FILL:r10_bev_labels@@", "/x/labels.npz").replace("@@FILL:r10_bev_labels_md5@@", "0" * 32) for x in a]


def test_G_the_committed_arm_names_all_four_flags_with_the_proposed_values_and_parses():
    a = _arm_argv()
    assert LG.flag_values(a, "--r10-bev-share-target") == ["0.10"] and LG.flag_values(a, "--r10-bev-share-every") == ["500"]
    assert LG.flag_values(a, "--r10-bev-share-group") == ["trunk"] and LG.flag_values(a, "--r10-bev-w-bounds") == [CAL_BOUNDS]
    p = T.build_parser().parse_args(a)
    C.pin_args(p)
    assert C.controller_for(p).target == 0.10 and p.steps == 24956 and 500 % p.log_every == 0
    assert LG.r10bev_dose_static_reasons(a) == ([], {"on": True, "declared": list(LG._BDC_FLAGS), "bounds": [BD_LO, BD_HI]})


def test_G_static_inert_without_the_flags_and_refuses_each_defect():
    a = _arm_argv()
    off = [x for i, x in enumerate(a) if not (x.startswith("--r10-bev-share") or x == "--r10-bev-w-bounds" or (i and a[i - 1].startswith(("--r10-bev-share", "--r10-bev-w-bounds"))))]
    assert LG.r10bev_dose_static_reasons(off) == ([], {"on": False})
    r, _ = LG.r10bev_dose_static_reasons([x for i, x in enumerate(a) if not (x == "--r10-bev-share-target" or (i and a[i - 1] == "--r10-bev-share-target"))])
    assert len(r) == 1 and "never built" in r[0]                                                          # the deliberate-regression arm: target unset
    w = float(CAL_W)                                                                                      # every planted defect is DERIVED from the dose under test
    for flag, val, needle in (("--r10-bev-share-target", "1.5", "0 < target < 1"), ("--r10-bev-w-bounds", f"{BD_HI},{BD_LO}", "not LO,HI"),
                              ("--r10-bev-w-bounds", f"{1.5 * w:g},{5 * w:g}", "outside --r10-bev-w-bounds"), ("--w-r10-bev-sem", f"{10 * w:g}", "outside --r10-bev-w-bounds")):
        r, _ = LG.r10bev_dose_static_reasons(LG.set_flag(a, flag, [val]))
        assert len(r) == 1 and needle in r[0], (flag, r)
    r, _ = LG.r10bev_dose_static_reasons([x for x in a if x != "--r10-bev-sem"])
    assert any("without --r10-bev-sem" in x for x in r)


def test_G_the_dose_under_test_follows_the_sealed_rule():
    """The bounds are round3(0.833 w), round3(1.167 w) -- the stand-in and a written pin alike -- and the weight lies inside them."""
    assert CAL_BOUNDS == H.bev_bounds(CAL_W) and H.r3(CAL_W) == CAL_W and BD_LO < float(CAL_W) < BD_HI
    if LG._R10B_DOSE_CAL is not None:
        a = _arm_argv()
        assert LG.r10bev_dose_static_reasons(a)[0] == []


def test_G_the_static_entry_point_carries_the_check():
    assert "r10bev_dose_static_reasons(argv)[0]" in inspect.getsource(LG.profile_argv_rules)


def test_G_smoke_argv_makes_exactly_one_firing_inside_the_smoke():
    a = _arm_argv()
    for steps, L in ((100, 50), (150, 50), (120, 50), (100, 25)):
        run, dep = LG.smoke_argv(a, steps, L)
        every = int(LG.flag_values(run, "--r10-bev-share-every")[0])
        assert every % L == 0 and every <= steps and 2 * every > steps, (steps, L, every)
        assert len(LG.r10bev_dc_reading_rows(run, steps)) == 1 and "--r10-bev-share-every" in dep
        assert LG.flag_values(run, "--r10-bev-share-target") == ["0.10"]
    run, dep = LG.smoke_argv([x for x in a if x != "--r10-bev-share-target" and x != "0.10"], 100, 50)    # no target: nothing rewritten
    assert "--r10-bev-share-every" not in dep
    assert LG.r10bev_dc_reading_rows(a, 24956) == list(range(500, 24957, 500)) and LG.r10bev_dc_reading_rows(a, 100) == []


def _row(step=100, w=float(CAL_W), pred=0.10, clamped=0.0):
    return {"step": step, "loss": 1.0, "dcb_w_before": float(CAL_W), "dcb_w_eff": w, "dcb_share_read": 0.2, "dcb_share_pred": pred, "dcb_clamped": clamped}


def test_G_G_LIVE_rows_pass_clamped_and_FAIL_without_a_dcb_row_or_with_a_bad_one():
    a = _arm_argv()
    assert LG.r10bev_dose_live_reasons(_strip_dose(a), [{"step": 50}])[0] == []
    r, d = LG.r10bev_dose_live_reasons(a, [{"step": 50, "loss": 1.0}, _row(pred=0.10)])
    assert r == [] and d["n_firings"] == 1
    assert LG.r10bev_dose_live_reasons(a, [_row(w=BD_HI, pred=0.07, clamped=1.0)])[0] == []
    r, _ = LG.r10bev_dose_live_reasons(a, [{"step": 50, "loss": 1.0}, {"step": 100, "loss": 1.0}])
    assert len(r) == 1 and "never fired inside G-LIVE" in r[0]                                            # a firing line DELETED
    win = f"inside [{BD_LO:g}, {BD_HI:g}]"
    for bad, needle in ((_row(pred=0.12), "!= target"), (_row(w=1.5 * BD_HI), win), (_row(w=0.5 * BD_LO), win), (_row(w=float("nan")), "inside")):
        r, _ = LG.r10bev_dose_live_reasons(a, [bad])
        assert len(r) == 1 and needle in r[0], (bad, r)
    assert "r10bev_dose_live_reasons(launch_argv, rows)" in inspect.getsource(LG.full_profile_live_reasons)
    r, det = LG.full_profile_live_reasons(LG.PROFILES["r10bev"], a, a, [{"step": 50, "loss": 1.0}], None)
    assert any("DOSE-CTL-BEV" in x and "never fired" in x for x in r) and det["r10bev_dose_controller"]["on"]


def test_G_the_dcbp_replay_is_counted_as_an_explained_loss_call():
    src = inspect.getsource(LG)
    assert 'r.get("dcbp_fp32_replay") == 1.0' in src and "dc_replay_steps = sorted(dc_replay_steps + bdc_replay_steps)" in src


def test_G_G_DVB_attaches_the_trainers_own_controller_and_removes_it():
    model = types.SimpleNamespace()
    with LG.r10bev_dose_ctl_for_dvb(T, model, _parse(DOSE)) as det:
        assert det["attached"] and model._r10_bev_dose_ctl.target == 0.30 and C.dvb_check(model, _parse(DOSE)) == []
    assert not hasattr(model, "_r10_bev_dose_ctl")
    with LG.r10bev_dose_ctl_for_dvb(T, model, _parse()) as det:
        assert not det["attached"] and not hasattr(model, "_r10_bev_dose_ctl")
    model._r10_bev_dose_ctl = "x"
    with LG.r10bev_dose_ctl_for_dvb(T, model, _parse(DOSE)) as det:
        assert not det["attached"] and det["why"] == "already on the captured model"
    assert "r10bev_dose_ctl_for_dvb(T, model, args)" in inspect.getsource(LG)


def test_G_cost_amortizes_the_reading_over_the_run_and_the_two_controllers_merge():
    a = _arm_argv()
    rows = [dict(_row(), dcbp_fp32_replay_s=600.0)]
    c = LG.r10bev_dose_amortized(a, rows)
    assert c["n_readings"] == 49 and c["reading_s_mean"] == 600.0 and c["s_per_step"] == round(49 * 600.0 / 24956, 4)
    assert LG.r10bev_dose_amortized(_strip_dose(a), rows) is None
    assert LG.r10bev_dose_amortized(a, [{"step": 100}])["s_per_step"] is None
    assert LG.merge_ctl_cost(None, None) is None and LG.merge_ctl_cost(c, None) is c and LG.merge_ctl_cost(None, c) is c
    assert LG.merge_ctl_cost({"s_per_step": 1.0, "n_readings": 2}, c)["s_per_step"] == round(1.0 + c["s_per_step"], 4)


def test_G_the_profile_names_the_four_flags_with_values_and_x4c_is_not_moved():
    p = LG.PROFILES["r10bev"]
    for f, v in (("--r10-bev-share-target", "0.10"), ("--r10-bev-share-every", "500"), ("--r10-bev-share-group", "trunk")):      # sealed (PREREG_R10BEV sec. 8 S2)
        assert p["required_values"][f] == v and f in p["required_values_why"]
        assert f not in LG.PROFILES["refcv8-nt-x4c"]["required_values"]
    for f, v in zip(("--w-r10-bev-sem", "--r10-bev-w-bounds"), (CAL_W, CAL_BOUNDS)):  # MEASURED by the S2.2 calibration: named in the argv, pinned only once measured
        assert f in p["required_flags"] and f in p["required_values_why"] and f in p["forbidden_values"]
        if LG._R10B_DOSE_CAL is None:
            assert f not in p["required_values"]
        else:
            assert p["required_values"][f] == v                                                           # written: the profile pins exactly the pin


# =========================================================================== #
# H  flags OFF                                                                 #
# =========================================================================== #
def test_H_OFF_nothing_is_built_no_key_no_row_and_the_map_controller_module_is_untouched():
    model, batch, ctl = _rig(_parse())
    assert ctl is None and not hasattr(model, C.MODEL_ATTR) and C.ckpt_extra(model) == {}
    assert C.probe_before_forward(None, model, 2, {}, None, 1.0) is None and C.read_after_losses(None, model, {}, 2, {}, 1.0) == {}
    C.apply_weight(None, model, {"x": 1})
    assert model._w_r10_bev_sem == 1.0
    assert "r10" not in inspect.getsource(M).lower() and M.FLAGS == ("map_hires_share_target", "map_hires_share_every", "map_hires_share_group", "map_hires_w_bounds")


def test_H_grad_share_reads_what_it_read_before_when_the_lever_is_off():
    """TERMS gained a LAST entry; with the weight absent / 0.0 it is not a term, so `term_tensors` and `weights_of` are the old ones."""
    assert GS.TERMS[:6] == ("traj", "agent", "box3d", "map_hires", "tac_v6", "r8") and GS.TERMS[6:] == ("r10_bev_sem", "r10_wps", "r10_tgp")
    m = types.SimpleNamespace(_w_map_hires=1.0)
    w = GS.weights_of(m, 10.0)
    assert w["r10_bev_sem"] == 0.0 and w["r10_wps"] == 0.0 and w["r10_tgp"] == 0.0 and {k: v for k, v in w.items() if k not in ("r10_bev_sem", "r10_wps", "r10_tgp")} == {"traj": 10.0, "agent": 0.0, "box3d": 0.0, "map_hires": 1.0,
                                                                                            "tac_v6": 0.0, "r8": 0.0}
    t = torch.ones(3, requires_grad=True)
    losses = {"map_hires": t.sum(), "r10_bev_sem": (2 * t).sum(), "loss": (3 * t).sum()}
    assert set(GS.term_tensors(losses, w)) == {"map_hires", "rest"}                                      # the BEV term is absent from the reading while its weight is 0.0
    w2 = dict(w, r10_bev_sem=1.0)
    assert set(GS.term_tensors(losses, w2)) == {"map_hires", "r10_bev_sem", "rest"}


def test_H_the_map_controller_loop_is_unchanged_by_the_second_instance():
    """Both controllers use disjoint names: a firing of one never writes the other's weight / row / state."""
    assert {C.MODEL_ATTR, C.STATE_KEY, C.PROBE_PREFIX, C.ROW_PREFIX, C.WEIGHT_ATTR}.isdisjoint({"_map_dose_ctl", M.STATE_KEY, M.PROBE_PREFIX, "dc_", "_w_map_hires"})
    assert C.GROUPS == M.GROUPS and C.FLAG_NAMES == ("--r10-bev-share-target", "--r10-bev-share-every", "--r10-bev-share-group", "--r10-bev-w-bounds")
