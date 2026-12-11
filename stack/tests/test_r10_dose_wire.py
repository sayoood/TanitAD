"""refcv10 P4 part 2: the trainer wiring of the general share-dose controller (`tanitad/train/r10_dose_wire.py` over `tanitad/refs/refcv10_dose.py`).

REACHABILITY HOP TABLE (argparse -> pin -> controller -> model weight attribute -> the term in `loss` -> backward), each pinned below by RUNNING it and by source needles:
  1 argparse   scripts/refc_v3_train.py   `_r10d.add_arguments(g8)`: --r10-dose-terms / -band / -every / -w-hi / -damping (None / 0.05,0.15 / 250 / None / 1.0)
  2 pin        scripts/refc_v3_train.py   `_r10d.pin_args(args, TRAJ_WEIGHT)`
  3 build      scripts/refc_v3_train.py   `_rdose = _r10d.controller_for(...)` -> `model._r10_dose_ctl`, `groups_for` (trunk)
  4 resume     scripts/refc_v3_train.py   `_r10d.resume_guard(state, _rdose, ...)`, then `_r10d.sync_weights` (after G-DVB)
  5 hop 1-3    scripts/refc_v3_train.py   probe_before_forward -> read_after_losses (BEFORE backward) -> apply_weight (AFTER backward)
  6 loss       compute_losses_v3          every dosed term multiplies by `model._w_*` it reads each step (traj: `getattr(model, "_w_traj", TRAJ_WEIGHT)`)
  7 ckpt       both `ckpt.pt` writers     `**_r10d.ckpt_extra(model)`
"""
from __future__ import annotations

import inspect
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
import test_r10_bevsem as R  # noqa: E402  (the rig: the real tiny RefCV3 model + the 10 cm branch + the BEV-semantic head)
from tanitad.refs import refcv10_bevsem as B  # noqa: E402
from tanitad.refs import refcv10_dose as D10  # noqa: E402
from tanitad.train import declared_vs_built as DVB  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402
from tanitad.train import r10_dose_wire as W  # noqa: E402

TRAINER_SRC = Path(T.__file__).read_text(encoding="utf-8").replace("\r", "")
LG_SRC = Path(LG.__file__).read_text(encoding="utf-8").replace("\r", "")
BASE = ["--arm", "hier", "--out", "z", "--log-every", "2", "--steps", "10", "--r10-bev-sem", "--w-r10-bev-sem", "1.0", "--w-map-hires", "1.0",
        "--r10-bev-labels", "/x/l.npz", "--r10-bev-labels-md5", "0" * 32]
CAP = "traj=1000,map_hires=1000,r10_bev_sem=1000"
DOSE = ["--r10-dose-terms", "traj,map_hires,r10_bev_sem", "--r10-dose-band", "0.2,0.2", "--r10-dose-every", "2", "--r10-dose-w-hi", CAP]
ONE = ["--r10-dose-terms", "r10_bev_sem", "--r10-dose-band", "0.3,0.3", "--r10-dose-every", "2", "--r10-dose-w-hi", "1000"]


def _parse(extra=(), base=BASE):
    return T.build_parser().parse_args(list(base) + list(extra))


# =========================================================================== #
# A  flags and pin                                                             #
# =========================================================================== #
def test_A_the_five_flags_parse_to_their_DISABLED_defaults():
    a = _parse()
    assert {d: getattr(a, d) for d in W.FLAGS} == W.DEFAULTS and W.DEFAULTS["r10_dose_terms"] is None
    assert W.controller_for(a, T.TRAJ_WEIGHT) is None and not W.is_on(a)
    W.pin_args(a, T.TRAJ_WEIGHT)                                                       # OFF + defaults: a no-op


def test_A_a_coherent_declaration_passes_and_builds_the_controller():
    a = _parse(DOSE)
    W.pin_args(a, T.TRAJ_WEIGHT)
    c = W.controller_for(a, T.TRAJ_WEIGHT)
    assert list(c.specs) == ["traj", "map_hires", "r10_bev_sem"] and c.every == 2 and c.damping == 1.0
    assert c.weights == {"traj": 1.0, "map_hires": 1.0, "r10_bev_sem": 1.0}
    assert all((s.lo, s.hi, s.w_lo, s.w_hi) == (0.2, 0.2, 0.01, 1000.0) for s in c.specs.values())


@pytest.mark.parametrize("extra,needle", [
    (["--r10-dose-band", "0.1,0.2"], "--r10-dose-terms is unset"),
    (["--r10-dose-every", "4"], "--r10-dose-terms is unset"),
    (["--r10-dose-w-hi", "5"], "--r10-dose-terms is unset"),
    (["--r10-dose-damping", "0.5"], "--r10-dose-terms is unset"),
    (["--r10-dose-terms", "agent,zzz", "--w-agent", "1"], "not in"),
    (["--r10-dose-terms", "agent,agent", "--w-agent", "1"], "repeats"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-band", "0.3,0.2"], "needs 0 < LO <= HI < 1"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-band", "0.1,1.0"], "needs 0 < LO <= HI < 1"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-every", "3"], "multiple of --log-every"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-every", "20"], "never fire"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-damping", "0", "--r10-dose-every", "2"], "damping"),
    (["--r10-dose-terms", "traj", "--r10-dose-every", "2"], "does not NAME it"),
    (["--r10-dose-terms", "traj", "--r10-dose-w-hi", "5", "--r10-dose-every", "2"], None),                      # a bare number names every term: coherent
    (["--r10-dose-terms", "agent", "--r10-dose-every", "2"], "initial weight"),                                 # --w-agent defaults to 0: not in the loss
    (["--r10-dose-terms", "agent", "--w-agent", "500", "--r10-dose-every", "2"], "outside"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-dose-w-hi", "0.5", "--r10-dose-every", "2"], "outside"),
    (["--r10-dose-terms", "r10_wps", "--w-r10-wps", "1.0", "--r10-dose-every", "2"], "--r10-wps is off"),
    (["--r10-dose-terms", "map_hires", "--map-hires-share-target", "0.2", "--r10-dose-every", "2"], "two controllers"),
    (["--r10-dose-terms", "r10_bev_sem", "--r10-bev-share-target", "0.2", "--r10-dose-every", "2"], "two controllers"),
    (["--r10-dose-terms", "traj,agent,box3d,map_hires,tac_v6,r10_bev_sem", "--w-agent", "1", "--w-box3d", "1", "--w-tac-v6", "1", "--r10-dose-w-hi", "traj=9",
      "--r10-dose-band", "0.2,0.2", "--r10-dose-every", "2"], "targets sum"),
    (["--r10-dose-terms", "r10_bev_sem", "--r9-perc-rig", "--r10-dose-every", "2"], None),
])
def test_A_RED_every_incoherent_declaration_refuses(extra, needle):
    a = _parse(extra)
    if needle is None:
        W.pin_args(a, T.TRAJ_WEIGHT)
        return
    with pytest.raises(SystemExit, match=needle):
        W.pin_args(a, T.TRAJ_WEIGHT)


def test_A_the_other_two_controllers_keep_working_when_the_terms_flag_is_unset_and_coexist_on_disjoint_terms():
    from tanitad.train import bev_dose_ctl as BDC
    a = _parse(["--r10-bev-share-target", "0.2", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.0001,10000"])
    BDC.pin_args(a)
    W.pin_args(a, T.TRAJ_WEIGHT)
    assert BDC.controller_for(a) is not None and W.controller_for(a, T.TRAJ_WEIGHT) is None
    b = _parse(["--r10-bev-share-target", "0.2", "--r10-bev-share-every", "2", "--r10-bev-w-bounds", "0.0001,10000", "--r10-dose-terms", "agent", "--w-agent", "1",
                "--r10-dose-every", "2"])
    BDC.pin_args(b)
    W.pin_args(b, T.TRAJ_WEIGHT)                                                       # one term, one controller
    assert LG.r10dose_static_reasons(_argv(["--r10-bev-share-target", "0.2", "--r10-dose-terms", "agent", "--w-agent", "1"]))[0] == []


def test_A_the_trainers_pin_reaches_pin_args_and_traj_weight_is_pinned_equal_to_the_gates_copy():
    assert "_r10d.pin_args(args, TRAJ_WEIGHT)" in TRAINER_SRC
    assert LG._R10D_TRAJ_W == T.TRAJ_WEIGHT and LG._R10D_W_LO == W.W_LO and LG._R10D_W_HI == W.W_HI_DEFAULT
    assert LG._R10D_ALL == W.TERMS and set(LG._R10D_W_FLAG) == set(W.ARGV_WEIGHT)
    assert {t: "--" + f.replace("_", "-") for t, f in W.ARGV_WEIGHT.items()} == LG._R10D_W_FLAG and LG._R10D_FLAGS == W.FLAG_NAMES


# =========================================================================== #
# B  reachability through the REAL compute_losses_v3                           #
# =========================================================================== #
_BUF0 = {}


def _losses(model, batch, seed=7):
    st = _BUF0.setdefault(id(model), {n: b.detach().clone() for n, b in model.named_buffers()})
    with torch.no_grad():
        for n, b in model.named_buffers():
            if n in st:
                b.copy_(st[n])
    torch.manual_seed(seed)
    return T.compute_losses_v3(model, batch, "cpu", log_metrics=False)


def _rig(args, wire=W, attach_head=True):
    model, cfg = R._build(grad_ckpt=False)
    if attach_head:
        B.attach(model, args)
    model.train()
    ctl = wire.controller_for(args, T.TRAJ_WEIGHT)
    if ctl is not None:
        setattr(model, wire.MODEL_ATTR, ctl)
        wire.sync_weights(model, ctl)                                                  # the trainer's build hop (after G-DVB)
    return model, R._batch(cfg), ctl


def _attr(wire, t):
    return wire.WEIGHT_ATTR[t]


def _run_loop(wire, args, steps, *, attach_head=True):
    model, batch, ctl = _rig(args, wire, attach_head)
    groups = wire.groups_for(model, ctl) if ctl is not None else {}
    recs = []
    for step in range(steps):
        replay = wire.probe_before_forward(ctl, model, step + 1, groups, lambda: _losses(model, batch), T.TRAJ_WEIGHT)
        losses = _losses(model, batch)
        used = {t: float(getattr(model, wire.WEIGHT_ATTR[t])) for t in (ctl.specs if ctl else ())}
        row = wire.read_after_losses(ctl, model, losses, step + 1, groups, T.TRAJ_WEIGHT, replay)
        losses["loss"].backward()
        wire.apply_weight(ctl, model, row)
        after = {t: float(getattr(model, wire.WEIGHT_ATTR[t])) for t in (ctl.specs if ctl else ())}
        recs.append({"row": row, "used": used, "after": after, "loss": float(losses["loss"]),
                     "terms": {t: float(losses[t]) for t in (ctl.specs if ctl else ()) if t in losses}})
    return recs, model, batch, ctl


def _reachability(wire):
    """THE reachability check (also the mutation target): argv -> controller -> every dosed term's weight attribute -> the loss."""
    args = _parse(DOSE)
    recs, model, batch, ctl = _run_loop(wire, args, 3)
    assert [bool(r["row"]) for r in recs] == [False, True, False]                      # row 2 fires
    row = recs[1]["row"]
    for t in ("traj", "map_hires", "r10_bev_sem"):
        sh = row[f"dose_{t}_share"]
        assert sh == sh and sh != 0.0, (t, sh)                                         # a NON-ZERO measured share on every named term
        assert recs[1]["used"][t] == 1.0 and row[f"dose_{t}_w_before"] == 1.0          # the firing step ran at the OLD weight
    moved = {t: row[f"dose_{t}_w"] for t in ("traj", "map_hires", "r10_bev_sem")}
    assert all(abs(w - 1.0) > 1e-6 for w in moved.values()), "vacuous: a share was already the target"
    assert recs[1]["after"] == moved, "the solved weights never reached the model's weight attributes"       # <- the mutation target
    assert recs[2]["used"] == moved                                                    # acts from the NEXT step
    # the NEXT loss contains exactly the weight change x each (unweighted) term
    old = {t: 1.0 for t in moved}
    for t, w in old.items():
        setattr(model, wire.WEIGHT_ATTR[t], w)
    l_old = _losses(model, batch)
    for t, w in moved.items():
        setattr(model, wire.WEIGHT_ATTR[t], w)
    l_new = _losses(model, batch)
    want = sum((moved[t] - 1.0) * float(l_new[t]) for t in moved)
    d = float(l_new["loss"]) - float(l_old["loss"])
    assert abs(d - want) < 1e-4 * max(1.0, abs(want)), (d, want)
    return recs, model, batch, ctl


def test_B_REACHABILITY_argv_to_controller_to_weights_on_traj_map_hires_and_r10_bev_sem_to_the_loss():
    recs, _, _, ctl = _reachability(W)
    row = recs[1]["row"]
    assert {"dose_norm_total", "dosep_measure_s"} <= set(row) and all(f"dose_{t}_clamped" in row for t in ctl.specs)
    assert not any(k.startswith(("dc_", "dcb_", "dcp_", "dcbp_", "gs_")) for k in row)
    assert recs[0]["row"] == {} and recs[2]["row"] == {}


def test_B_a_one_term_dose_reads_the_target_when_re_read_at_the_new_weight_and_equals_grad_share():
    args = _parse(ONE)
    recs, model, batch, ctl = _run_loop(W, args, 2)
    w1 = recs[1]["row"]["dose_r10_bev_sem_w"]
    assert w1 != 1.0 and abs(recs[1]["row"]["dose_r10_bev_sem_share"] - 0.3) > 1e-3
    losses = _losses(model, batch)
    row = GS.measure(GS.term_tensors(losses, GS.weights_of(model, T.TRAJ_WEIGHT), ("r10_bev_sem",)), losses["loss"], GS.param_groups(model))
    assert abs(row["gs_trunk_proj_r10_bev_sem"] - 0.3) < 2e-4, row["gs_trunk_proj_r10_bev_sem"]


def test_B_CONTROL_an_unreachable_term_RAISES_UnreachableTermError():
    # (1) declared, but the model never built the term (the loss lacks `r10_bev_sem`: the "--w-* 0 / not built" case)
    with pytest.raises(D10.UnreachableTermError, match="r10_bev_sem"):
        _run_loop(W, _parse(ONE), 2, attach_head=False)
    # (2) the term is in the loss dict but DETACHED
    model, batch, ctl = _rig(_parse(ONE))
    groups = W.groups_for(model, ctl)
    losses = _losses(model, batch)
    losses["r10_bev_sem"] = losses["r10_bev_sem"].detach()
    with pytest.raises(D10.UnreachableTermError, match="detached"):
        W.read_after_losses(ctl, model, losses, 2, groups, T.TRAJ_WEIGHT)
    # (3) a share of EXACTLY 0 (the term cannot reach the trunk)
    losses = _losses(model, batch)
    losses["r10_bev_sem"] = (losses["r10_bev_sem"] * 0.0) + torch.zeros((), requires_grad=True)
    with pytest.raises(D10.UnreachableTermError, match="UNREACHABLE"):
        W.read_after_losses(ctl, model, losses, 2, groups, T.TRAJ_WEIGHT)
    # (4) the model's weight attribute disagrees with the controller's: refused before any read
    model._w_r10_bev_sem = 0.0
    with pytest.raises(SystemExit, match="!= the controller's weights"):
        W.read_after_losses(ctl, model, _losses(model, batch), 2, groups, T.TRAJ_WEIGHT)
    # (5) a term at weight 0 is refused at PARSE time
    with pytest.raises(SystemExit, match="initial weight"):
        W.pin_args(_parse(["--r10-dose-terms", "agent", "--w-agent", "0", "--r10-dose-every", "2"]), T.TRAJ_WEIGHT)


def test_B_CONTROL_OFF_nothing_is_built_no_key_no_row_no_attribute_and_the_step_is_unchanged():
    recs, model, _, ctl = _run_loop(W, _parse(), 4)
    assert ctl is None and not hasattr(model, W.MODEL_ATTR) and not hasattr(model, "_w_traj") and W.ckpt_extra(model) == {}
    assert all(r["row"] == {} for r in recs)
    assert W.probe_before_forward(None, model, 2, {}, None, 1.0) is None and W.read_after_losses(None, model, {}, 2, {}, 1.0) == {}
    W.apply_weight(None, model, {"x": 1})
    W.sync_weights(model, None)
    assert not hasattr(model, "_w_traj")
    again, _, _, _ = _run_loop(W, _parse(), 4)
    assert [r["loss"] for r in recs] == [r["loss"] for r in again]                      # and a rerun is bit-identical


def test_B_the_total_loss_is_identical_with_the_controller_on_up_to_the_first_firing():
    on, _, _, _ = _run_loop(W, _parse(DOSE), 2)
    off, _, _, _ = _run_loop(W, _parse(), 2)
    assert on[0]["loss"] == off[0]["loss"] and on[1]["loss"] == off[1]["loss"]          # firing at row 2 acts from step 3


def test_B_the_trajectory_weight_is_read_from_the_model_when_set_and_is_the_constant_otherwise():
    model, cfg = R._build(grad_ckpt=False)
    model.train()
    batch = R._batch(cfg)
    base = _losses(model, batch)
    model._w_traj = T.TRAJ_WEIGHT
    same = _losses(model, batch)
    assert float(base["loss"]) == float(same["loss"])
    model._w_traj = 3.0
    new = _losses(model, batch)
    assert float(new["loss"] - base["loss"]) == pytest.approx(2.0 * float(base["traj"]), rel=1e-5)
    assert GS.weights_of(model, T.TRAJ_WEIGHT)["traj"] == 3.0
    del model._w_traj
    assert GS.weights_of(model, 1.0)["traj"] == 1.0
    assert 'float(getattr(model, "_w_traj", TRAJ_WEIGHT)) * loss_traj' in TRAINER_SRC


def test_B_the_fp32_replay_path_reads_the_same_decision(monkeypatch):
    class _Lever:
        memory_levers = {"bf16": True}
    plain, _, _, _ = _run_loop(W, _parse(DOSE), 2)
    monkeypatch.setattr(GS, "bf16_levers", lambda model: [_Lever()])
    rep, _, _, _ = _run_loop(W, _parse(DOSE), 2)
    assert rep[1]["row"].get("dosep_fp32_replay") == 1.0 and "dosep_fp32_replay" not in plain[1]["row"]
    for t in ("traj", "map_hires", "r10_bev_sem"):
        assert rep[1]["row"][f"dose_{t}_w"] == pytest.approx(plain[1]["row"][f"dose_{t}_w"], rel=1e-5)
        assert rep[1]["row"][f"dose_{t}_share"] == pytest.approx(plain[1]["row"][f"dose_{t}_share"], rel=1e-5)


def test_B_every_other_dosed_term_is_multiplied_by_the_model_attribute_the_controller_writes():
    """agent / box3d / tac_v6 / r10_wps need heavier rigs than the CPU smoke has; their reach is pinned by the hop (apply -> attribute, run above) AND by the source:
    the loss reads the attribute each step."""
    src = inspect.getsource(T.compute_losses_v3).replace("\r", "")
    assert 'w_agent = float(getattr(model, "_w_agent", 0.0))' in src and 'loss = loss + w_agent * ag["total"]' in src
    assert '_w_b3d = float(getattr(model, "_w_box3d", 0.0))' in src and '_w_b3d * _brow["loss"]' in src
    assert '_w_t6 = float(getattr(model, "_w_tac_v6", 0.0) or 0.0)' in src and "loss = loss + _w_t6 * _t6_loss" in src
    from tanitad.refs import refcv10_wps as W10
    assert W.WEIGHT_ATTR["r10_wps"] == W10.WEIGHT_ATTR and "float(getattr(model, WEIGHT_ATTR)) * loss" in inspect.getsource(W10.loss_term).replace("\r", "")
    assert W.WEIGHT_ATTR["r10_bev_sem"] == B.WEIGHT_ATTR and W.WEIGHT_ATTR["map_hires"] == "_w_map_hires"
    assert set(W.TERMS) <= set(GS.TERMS)                                              # every dosed term is a grad_share term


# =========================================================================== #
# C  MUTATIONS                                                                 #
# =========================================================================== #
def _mutant(old, new="pass", *, keep_indent=True):
    src = Path(W.__file__).read_text(encoding="utf-8").replace("\r", "")
    assert src.count(old) == 1, old
    pad = old[:len(old) - len(old.lstrip())] if keep_indent else ""
    mod = types.ModuleType("r10_dose_wire_mutant")
    mod.__file__ = W.__file__
    exec(compile(src.replace(old, pad + new if new == "pass" else new), "r10_dose_wire_mutant.py", "exec"), mod.__dict__)
    return mod


def test_C_MUTATION_the_controller_built_but_never_applied_goes_RED():
    _reachability(W)                                                                    # GREEN on the real module
    mut = _mutant("        sync_weights(model, ctl)")
    with pytest.raises((AssertionError, SystemExit)):
        _reachability(mut)


def test_C_MUTATION_weights_applied_to_the_WRONG_term_go_RED():
    mut = _mutant('"r10_bev_sem": "_w_r10_bev_sem", "r10_wps"', '"r10_bev_sem": "_w_map_hires", "r10_wps"', keep_indent=False)
    with pytest.raises((AssertionError, SystemExit, KeyError)):
        _reachability(mut)


def test_C_MUTATION_a_controller_that_never_updates_goes_RED():
    src = Path(D10.__file__).read_text(encoding="utf-8").replace("\r", "")
    drop = "        self.weights = new                                                                                        # MUT:apply"
    assert src.count(drop) == 1
    mod = types.ModuleType("refcv10_dose_mutant")
    mod.__file__ = D10.__file__
    sys.modules["refcv10_dose_mutant"] = mod                                           # dataclasses resolves the class module through sys.modules
    try:
        exec(compile(src.replace(drop, "        pass"), "refcv10_dose_mutant.py", "exec"), mod.__dict__)
    finally:
        sys.modules.pop("refcv10_dose_mutant", None)
    wsrc = Path(W.__file__).read_text(encoding="utf-8").replace(chr(13), "")
    imp = "from tanitad.refs import refcv10_dose as _d" + chr(10)
    assert wsrc.count(imp) == 1
    mut = types.ModuleType("r10_dose_wire_mutant2")
    mut.__file__ = W.__file__
    mut.__dict__["_d"] = mod                                                             # the wire module bound to the mutant controller
    exec(compile(wsrc.replace(imp, ""), "r10_dose_wire_mutant2.py", "exec"), mut.__dict__)
    with pytest.raises((AssertionError, SystemExit)):
        _reachability(mut)


def test_C_MUTATION_state_not_checkpointed_goes_RED():
    ctl = W.controller_for(_parse(DOSE), 1.0)
    ctl.weights["traj"] = 3.5
    m = types.SimpleNamespace(**{W.MODEL_ATTR: ctl})
    assert W.ckpt_extra(m)[W.STATE_KEY]["w"]["traj"] == 3.5
    mut = _mutant("    return _d.ckpt_extra(getattr(model, MODEL_ATTR, None))", "    return {}", keep_indent=False)
    with pytest.raises((AssertionError, KeyError)):
        assert mut.ckpt_extra(m)[W.STATE_KEY]["w"]["traj"] == 3.5


def test_C_MUTATION_the_default_flipped_goes_RED():
    def defaults_ok(mod):
        import argparse
        ap = argparse.ArgumentParser()
        mod.add_arguments(ap)
        ns = ap.parse_args([])
        assert {d: getattr(ns, d) for d in W.FLAGS} == W.DEFAULTS and not mod.is_on(ns)
    defaults_ok(W)
    for old, new in (('"--r10-dose-terms", type=str, default=None', '"--r10-dose-terms", type=str, default="traj"'),
                     ('"--r10-dose-every", type=int, default=250', '"--r10-dose-every", type=int, default=100'),
                     ('"--r10-dose-damping", type=float, default=1.0', '"--r10-dose-damping", type=float, default=0.5')):
        mut = _mutant(old, new, keep_indent=False)
        with pytest.raises(AssertionError):
            defaults_ok(mut)


_HOPS = (("import", "from tanitad.train import r10_dose_wire as _r10d"), ("add_arguments", "_r10d.add_arguments(g8)"), ("pin", "_r10d.pin_args(args, TRAJ_WEIGHT)"),
         ("dvb", "_r10d.register_dvb_levers(_dvb.register)"), ("build", "_rdose = _r10d.controller_for(args, TRAJ_WEIGHT)"),
         ("attach", "setattr(model, _r10d.MODEL_ATTR, _rdose)"), ("groups", "_rdose_groups = _r10d.groups_for(model, _rdose)"),
         ("resume", "_r10d.resume_guard(state, _rdose, warm_restart="), ("sync", "_r10d.sync_weights(model, _rdose)"),
         ("hop1", "_rdose_replay = _r10d.probe_before_forward("), ("hop2", "_rdose_row = _r10d.read_after_losses(_rdose, model, losses, step + 1"),
         ("hop3", "_r10d.apply_weight(_rdose, model, _rdose_row)"), ("row", "row.update(_rdose_row)"),
         ("traj_weight", 'float(getattr(model, "_w_traj", TRAJ_WEIGHT)) * loss_traj'))


def _wiring_problems(src):
    out = [n for n, needle in _HOPS if needle not in src]
    if src.count("**_r10d.ckpt_extra(model)") != 2:
        out.append("ckpt_extra x2")
    return out


def test_C_the_trainer_wires_every_hop_and_MUTATION_deleting_any_hop_from_a_copy_goes_RED():
    assert _wiring_problems(TRAINER_SRC) == []
    for name, needle in _HOPS:
        assert name in _wiring_problems(TRAINER_SRC.replace(needle, "# deleted")), name
    assert _wiring_problems(TRAINER_SRC.replace("**_r10d.ckpt_extra(model), ", "", 1)) == ["ckpt_extra x2"]


def test_C_the_hops_run_in_the_trainers_order():
    pos = [TRAINER_SRC.index(n) for n in ("_rdose_replay = _r10d.probe_before_forward(", "_rdose_row = _r10d.read_after_losses(", 'losses["loss"].backward()\n        if _cd_sub',
                                          "_r10d.apply_weight(_rdose, model, _rdose_row)")]
    assert pos == sorted(pos) and len(set(pos)) == 4
    assert TRAINER_SRC.index("_dvb.refuse_on_mismatch(model, args, build_parser(), where=\"train\")") < TRAINER_SRC.index("_r10d.sync_weights(model, _rdose)")


# =========================================================================== #
# D  checkpoint + resume                                                       #
# =========================================================================== #
def test_D_ckpt_extra_resume_and_the_refusals():
    a = _parse(DOSE)
    c = W.controller_for(a, 1.0)
    c.weights.update({"traj": 7.0, "map_hires": 0.5, "r10_bev_sem": 2.0})
    m = types.SimpleNamespace(**{W.MODEL_ATTR: c})
    st = W.ckpt_extra(m)
    assert set(st) == {W.STATE_KEY} and W.ckpt_extra(types.SimpleNamespace()) == {}
    fresh = W.controller_for(a, 1.0)
    W.resume_guard(st, fresh)
    assert fresh.weights == c.weights
    with pytest.raises(SystemExit, match="resume REFUSED"):
        W.resume_guard(st, W.controller_for(_parse(DOSE[:-1] + ["traj=500,map_hires=1000,r10_bev_sem=1000"]), 1.0))        # a changed cap
    with pytest.raises(SystemExit, match="builds none"):
        W.resume_guard(st, None)
    with pytest.raises(SystemExit, match="no 'refcv10_dose'"):
        W.resume_guard({"model": {}}, W.controller_for(a, 1.0))
    w = W.controller_for(a, 1.0)
    W.resume_guard({"model": {}}, w, warm_restart=True)                                  # a head set's own warm restart: starts at the argv's weights
    assert w.weights == {"traj": 1.0, "map_hires": 1.0, "r10_bev_sem": 1.0}
    W.resume_guard({}, None)
    assert "_r10d.resume_guard(state, _rdose, warm_restart=" in TRAINER_SRC and W.STATE_KEY == "refcv10_dose"


# =========================================================================== #
# E  G-DVB                                                                     #
# =========================================================================== #
def test_E_the_five_flags_are_registered_built_levers_and_the_registry_covers_the_parser():
    assert all(DVB.REGISTRY[d].kind == "built" for d in W.FLAGS)
    assert set(DVB.REGISTRY) == {a.dest for a in T.build_parser()._actions if a.dest != "help"}


def test_E_built_equals_argv_and_each_mismatch_is_named_by_flag():
    model = types.SimpleNamespace()
    assert W.dvb_check(model, _parse()) == []
    assert [m.lever for m in W.dvb_check(model, _parse(DOSE))] == ["--r10-dose-terms"]                  # declared, never built
    setattr(model, W.MODEL_ATTR, W.controller_for(_parse(DOSE), 1.0))
    assert W.dvb_check(model, _parse(DOSE)) == []
    assert [m.lever for m in W.dvb_check(model, _parse())] == ["--r10-dose-terms"]                      # built, not declared
    for extra, flag in ((["--r10-dose-terms", "traj,map_hires", "--r10-dose-band", "0.2,0.2", "--r10-dose-every", "2", "--r10-dose-w-hi", "traj=1000,map_hires=1000"],
                         "--r10-dose-terms"),
                        (DOSE[:3] + ["0.1,0.2"] + DOSE[4:], "--r10-dose-band"), (DOSE[:5] + ["4"] + DOSE[6:], "--r10-dose-every"),
                        (DOSE[:-1] + ["traj=900,map_hires=1000,r10_bev_sem=1000"], "--r10-dose-w-hi"), (DOSE + ["--r10-dose-damping", "0.5"], "--r10-dose-damping")):
        got = [m.lever for m in W.dvb_check(model, _parse(extra))]
        assert got == ([flag, "--r10-dose-w-hi"] if flag == "--r10-dose-terms" else [flag]), extra      # a dropped term also changes the per-term cap map
        assert [m.lever for m in DVB.REGISTRY[flag.lstrip("-").replace("-", "_")].check(model, _parse(extra))] == [flag]


def test_E_MUTATION_an_unregistered_flag_is_not_covered_and_the_trainer_registers_them():
    reg = {k: v for k, v in DVB.REGISTRY.items() if k not in W.FLAGS}
    assert set(reg) != {a.dest for a in T.build_parser()._actions if a.dest != "help"}
    assert "_r10d.register_dvb_levers(_dvb.register)" in TRAINER_SRC
    assert "_r10d.register_dvb_levers(_dvb.register)" not in TRAINER_SRC.replace("_r10d.register_dvb_levers(_dvb.register)", "")


def test_E_the_group_must_exist_on_the_built_model(monkeypatch):
    model, _, ctl = _rig(_parse(ONE))
    assert W.groups_for(model, ctl)["trunk"]
    monkeypatch.setitem(GS.GROUP_PREFIXES, "trunk", ("zzz.",))
    with pytest.raises(SystemExit, match="cannot be read"):
        W.groups_for(model, ctl)


# =========================================================================== #
# F  the launch gate                                                           #
# =========================================================================== #
def _argv(extra=()):
    return ["--arm", "hier", "--out", "z", "--log-every", "50", "--steps", "1000", "--r10-bev-sem", "--w-r10-bev-sem", "1.0"] + list(extra)


GOOD = ["--r10-dose-terms", "traj,agent,r10_bev_sem", "--w-agent", "1.0", "--r10-dose-every", "250", "--r10-dose-w-hi", "traj=30,agent=5"]


def test_F_static_inert_without_the_flags_and_refuses_each_defect_and_agrees_with_the_trainers_pin():
    assert LG.r10dose_static_reasons(_argv()) == ([], {"on": False})
    assert LG.r10dose_static_reasons(_argv(GOOD))[0] == []
    r, _ = LG.r10dose_static_reasons(_argv(["--r10-dose-band", "0.1,0.2"]))
    assert len(r) == 1 and "never built" in r[0]                                                          # terms unset: the deliberate-regression arm
    cases = [(["--r10-dose-terms", "zzz"], "comma list"), (["--r10-dose-terms", "traj", "--r10-dose-w-hi", "5"], None),
             (["--r10-dose-terms", "traj"], "does not NAME"), (["--r10-dose-terms", "agent", "--w-agent", "1", "--r10-dose-band", "0.5,0.1"], "LO,HI"),
             (["--r10-dose-terms", "agent", "--w-agent", "1", "--r10-dose-every", "30"], "multiple of --log-every"),
             (["--r10-dose-terms", "agent", "--w-agent", "1", "--r10-dose-every", "5000"], "<= --steps"),
             (["--r10-dose-terms", "agent", "--w-agent", "1", "--r10-dose-damping", "2"], "damping"),
             (["--r10-dose-terms", "agent"], "initial weight"),
             (["--r10-dose-terms", "agent", "--w-agent", "1", "--r10-dose-w-hi", "0.5"], "initial weight"),
             (["--r10-dose-terms", "r10_wps", "--w-r10-wps", "1"], "--r10-wps is not on"),
             (["--r10-dose-terms", "map_hires", "--w-map-hires", "1", "--map-hires-share-target", "0.2"], "two controllers"),
             (["--r10-dose-terms", "r10_bev_sem", "--r10-bev-share-target", "0.2"], "two controllers")]
    for extra, needle in cases:
        r, _ = LG.r10dose_static_reasons(_argv(extra))
        if needle is None:
            assert r == [], (extra, r)
        else:
            assert any(needle in x for x in r), (extra, r)
        base = ["--arm", "hier", "--out", "z", "--log-every", "50", "--steps", "1000", "--r10-bev-sem", "--w-r10-bev-sem", "1.0", "--r10-bev-labels", "/x", "--r10-bev-labels-md5", "0" * 32]
        a = T.build_parser().parse_args(base + extra)
        try:
            W.pin_args(a, T.TRAJ_WEIGHT)
            trainer_refuses = False
        except SystemExit:
            trainer_refuses = True
        assert trainer_refuses == bool(r), (extra, r, trainer_refuses)                                   # the gate and the trainer agree


def test_F_the_static_entry_and_the_live_check_are_wired_into_the_gate_and_MUTATION_deleting_them_is_RED():
    needles = ("refusals += r10dose_static_reasons(argv)[0]", "rdr, rdd = r10dose_live_reasons(launch_argv, rows)", "reasons += rdr",
               "with r10dose_ctl_for_dvb(T, model, args) as _rdc_att:", "r10dose_amortized(ctx.argv, train_rows(rows1))", 'r.get("dosep_fp32_replay") == 1.0',
               "dc_replay_steps = sorted(dc_replay_steps + rdc_replay_steps)", "if has_flag(base, _R10D_TERMS):")
    for n in needles:
        assert n in LG_SRC, n
        assert n not in LG_SRC.replace(n, "# deleted"), n
    r, det = LG.full_profile_live_reasons(LG.PROFILES["r10bev"], _argv(GOOD), _argv(GOOD), [{"step": 50, "loss": 1.0}], None)
    assert any("DOSE-CTL-R10" in x and "never fired" in x for x in r) and det["r10dose_controller"]["on"]
    assert "r10dose_static_reasons(argv)[0]" in inspect.getsource(LG.profile_argv_rules)


def _row(step=50, shares=(0.01, 0.1, 0.1), ws=(10.0, 2.0, 1.0), cl=(0.0, 0.0, 0.0)):
    r = {"step": step, "loss": 1.0, "dose_norm_total": 1.0}
    for t, s, w, c in zip(("traj", "agent", "r10_bev_sem"), shares, ws, cl):
        r.update({f"dose_{t}_share": s, f"dose_{t}_w": w, f"dose_{t}_clamped": c})
    return r


def test_F_G_LIVE_passes_a_live_firing_and_FAILS_every_dead_one():
    a = _argv(GOOD)
    assert LG.r10dose_live_reasons(_argv(), [{"step": 50}])[0] == []
    r, d = LG.r10dose_live_reasons(a, [{"step": 25, "loss": 1.0}, _row()])
    assert r == [] and d["n_firings"] == 1
    r, _ = LG.r10dose_live_reasons(a, [{"step": 25, "loss": 1.0}])
    assert len(r) == 1 and "never fired" in r[0]
    for bad, needle in ((_row(shares=(0.0, 0.1, 0.1)), "EXACTLY 0"), (_row(shares=(float("nan"), 0.1, 0.1)), "non-finite"), (_row(ws=(31.0, 2.0, 1.0)), "inside [0.01, 30"),
                        (_row(ws=(10.0, 2.0, 0.001)), "inside"), (_row(cl=(0.0, float("nan"), 0.0)), "clamped")):
        r, _ = LG.r10dose_live_reasons(a, [bad])
        assert len(r) == 1 and needle in r[0], (needle, r)
    broken = {k: v for k, v in _row().items() if k != "dose_agent_share"}
    assert any("dose_agent_share" in x for x in LG.r10dose_live_reasons(a, [broken])[0])


def test_F_smoke_argv_makes_exactly_one_firing_and_the_rows_helper_agrees():
    a = _argv(GOOD)
    for steps, L in ((100, 50), (150, 50), (120, 50), (100, 25)):
        run, dep = LG.smoke_argv(a, steps, L)
        every = int(LG.flag_values(run, "--r10-dose-every")[0])
        assert every % L == 0 and every <= steps and 2 * every > steps and "--r10-dose-every" in dep
        assert len(LG.r10dose_reading_rows(run, steps)) == 1
    _, dep = LG.smoke_argv([x for x in a if x not in ("--r10-dose-terms", "traj,agent,r10_bev_sem")], 100, 50)
    assert "--r10-dose-every" not in dep
    assert LG.r10dose_reading_rows(a) == [250, 500, 750, 1000] and LG.r10dose_reading_rows(_argv()) == []


def test_F_cost_amortizes_the_reading_and_G_DVB_attaches_the_trainers_own_controller():
    a = _argv(GOOD)
    c = LG.r10dose_amortized(a, [dict(_row(), dosep_fp32_replay_s=100.0)])
    assert c["n_readings"] == 4 and c["s_per_step"] == round(4 * 100.0 / 1000, 4)
    assert LG.r10dose_amortized(_argv(), [_row()]) is None and LG.r10dose_amortized(a, [{"step": 1}])["s_per_step"] is None
    assert LG.r10dose_amortized(a, [dict(_row(), dosep_measure_s=2.0)])["reading_s_mean"] == 2.0
    model = types.SimpleNamespace()
    args = _parse(DOSE)
    with LG.r10dose_ctl_for_dvb(T, model, args) as det:
        assert det["attached"] and W.dvb_check(model, args) == []
    assert not hasattr(model, W.MODEL_ATTR)
    with LG.r10dose_ctl_for_dvb(T, model, _parse()) as det:
        assert not det["attached"]
    setattr(model, W.MODEL_ATTR, "x")
    with LG.r10dose_ctl_for_dvb(T, model, args) as det:
        assert det["why"] == "already on the captured model"


# =========================================================================== #
# G  grad_share                                                                #
# =========================================================================== #
def test_G_grad_share_gained_r10_wps_last_and_reads_what_it_read_before_when_off():
    assert GS.TERMS[:7] == ("traj", "agent", "box3d", "map_hires", "tac_v6", "r8", "r10_bev_sem") and GS.TERMS[7:] == ("r10_wps", "r10_tgp")
    m = types.SimpleNamespace(_w_map_hires=1.0)
    w = GS.weights_of(m, 10.0)
    assert w["r10_wps"] == 0.0 and w["r10_tgp"] == 0.0 and w["traj"] == 10.0
    assert {k: v for k, v in w.items() if k not in ("r10_wps", "r10_tgp")} == {"traj": 10.0, "agent": 0.0, "box3d": 0.0, "map_hires": 1.0, "tac_v6": 0.0, "r8": 0.0, "r10_bev_sem": 0.0}
    t = torch.ones(3, requires_grad=True)
    losses = {"map_hires": t.sum(), "r10_wps": (2 * t).sum(), "loss": (3 * t).sum()}
    assert set(GS.term_tensors(losses, w)) == {"map_hires", "rest"}
    assert set(GS.term_tensors(losses, dict(w, r10_wps=1.0))) == {"map_hires", "r10_wps", "rest"}
    assert GS.parse_keep("traj,r10_wps,agent") == ("traj", "agent", "r10_wps")
