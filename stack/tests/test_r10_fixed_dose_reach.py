"""WP19 (S3 card sec. 9 item 3): the FIXED-DOSE form of an admitted dosed lever REACHES the trainer's loss -- `--r10-wps --w-r10-wps <w>` and NO `--r10-dose-terms`.

"Rollable and trained are different claims": the gate now REQUIRES this argv shape for S3 (controller flags forbidden, weight pinned), so prove from the trainer's own call sites,
on the tiny rig of test_r10_wps.py, that
  * with the dose flags unset the trainer builds NO controller (`_r10d.controller_for` -> None, no `_r10_dose_ctl` attribute, no `dose_controllers` config key, no ckpt key);
  * the weight the LOSS multiplies by (`model._w_r10_wps`, read by `refcv10_wps.loss_term`) equals the argv's `--w-r10-wps` EXACTLY at every one of several real train steps
    (forward, backward, SGD step) -- nothing moves it;
  * the r10_wps loss term the trainer adds is exactly `<w> x` the unweighted value it logs;
  * CONTROL: with `--r10-dose-terms r10_wps` (the S2 form) the controller IS built and attached by the trainer's own call;
  * RED: a mutation that ignores `--w-r10-wps` (the weight attribute never takes the argv's value) fails the check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
for _p in (str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refc_v3_train as T  # noqa: E402
from tanitad.refs import refcv10_wps as W  # noqa: E402
from tanitad.train import r10_dose_wire as RD  # noqa: E402
from test_r10_wps import _args, _batch, _build, _losses  # noqa: E402

WS = ("88.8", "0.37", "109.0")                      # fixed doses of different magnitude (S2's controller ceiling is 109.0)
DOSE_ON = dict(r10_dose_terms="r10_wps", r10_dose_band="0.05,0.15", r10_dose_damping=0.5, r10_dose_w_hi="109.0", r10_dose_every=500)
DOSE_OFF = dict(r10_dose_terms=None, r10_dose_band="0.05,0.15", r10_dose_damping=1.0, r10_dose_w_hi=None, r10_dose_every=250)


def _fixed_args(w, **dose):
    return _args(on=True, w=float(w), **dict(DOSE_OFF, **dose))


def _observe(w, attach=W.attach, steps=4):
    """What the trainer does with a fixed-dose argv: the controller call, `attach`, then `steps` train steps. Returns the observations."""
    m, cfg = _build()
    args = _fixed_args(w)
    ctl = RD.controller_for(args, T.TRAJ_WEIGHT)             # refc_v3_train.py:11616 -- the trainer's own call
    if ctl is not None:
        setattr(m, RD.MODEL_ATTR, ctl)
    attach(m, args)
    seen = []
    orig = W.loss_term

    def rec(model, out, batch, device, extra):
        t = orig(model, out, batch, device, extra)
        seen.append((float(model._w_r10_wps), None if t is None else float(t), float(extra["r10_wps"])))
        return t

    W.loss_term = rec
    try:
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            L_ = _losses(m, _batch(cfg, seed=3 + s), seed=5 + s)
            L_["loss"].backward()
            opt.step()
    finally:
        W.loss_term = orig
    return m, ctl, args, seen


def _check_fixed(w, m, ctl, args, seen, steps=4):
    assert ctl is None and not hasattr(m, RD.MODEL_ATTR)                                       # no controller, no attribute
    assert RD.config_stamp(r10=ctl) == {} and RD.ckpt_extra(m) == {}                          # no config.json key, no ckpt key
    assert len(seen) == steps
    for wt, term, raw in seen:
        assert wt == float(w), (wt, w)                                                         # the applied weight == the argv's, EXACTLY, at every step
        assert term == pytest.approx(float(w) * raw, rel=1e-6)                                 # and the term the trainer adds is w x the logged unweighted value
    assert float(m._w_r10_wps) == float(w)                                                     # still, after the SGD steps


@pytest.mark.parametrize("w", WS)
def test_a_fixed_dose_argv_builds_no_controller_and_the_loss_weight_is_the_argv_weight_at_every_step(w):
    m, ctl, args, seen = _observe(w)
    _check_fixed(w, m, ctl, args, seen)


def test_CONTROL_with_the_dose_flags_the_controller_IS_built_by_the_trainers_own_call():
    args = _fixed_args("88.8", **DOSE_ON)
    ctl = RD.controller_for(args, T.TRAJ_WEIGHT)
    assert ctl is not None and RD.is_on(args)
    assert "dose_controllers" in RD.config_stamp(r10=ctl)
    m, _ = _build()
    setattr(m, RD.MODEL_ATTR, ctl)
    assert hasattr(m, RD.MODEL_ATTR) and RD.ckpt_extra(m) != {}
    assert not RD.is_on(_fixed_args("88.8"))                                                   # and the fixed-dose argv is the off form


def test_RED_a_mutation_that_ignores_the_argv_weight_fails_the_check():
    def ignoring(model, args):                                                                 # attach as the trainer does, then drop the argv's weight
        W.attach(model, args)
        model._w_r10_wps = 1.0

    m, ctl, args, seen = _observe("88.8", attach=ignoring)
    with pytest.raises(AssertionError):
        _check_fixed("88.8", m, ctl, args, seen)


def test_RED_a_controller_that_moves_the_weight_fails_the_check():
    def drifting(model, args):
        W.attach(model, args)
        model._w_r10_wps = float(model._w_r10_wps) * 1.0001                                    # what a live controller's apply_weight would do after a step

    m, ctl, args, seen = _observe("88.8", attach=drifting)
    with pytest.raises(AssertionError):
        _check_fixed("88.8", m, ctl, args, seen)


def test_the_trainers_call_sites_for_the_weight_and_the_off_controller_are_where_the_proof_reads_them():
    src = (Path(__file__).resolve().parents[1] / "scripts/refc_v3_train.py").read_text(encoding="utf-8")
    for needle in ("_rdose = _r10d.controller_for(args, TRAJ_WEIGHT)", "if _rdose is not None:\n        setattr(model, _r10d.MODEL_ATTR, _rdose)", "_r10w.attach(model, args)"):
        assert needle.replace("\n", "\r\n" if "\r\n" in src else "\n") in src, needle
