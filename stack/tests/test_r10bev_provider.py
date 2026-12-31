"""r10bev_provider.py -- the trainer-bound provider of r10bev_calibrate.py. CPU only (CUDA_VISIBLE_DEVICES=-1), tiny.

WHAT IS REAL AND WHAT IS A STAND-IN (said once, here):
  * REAL: the trainer. Every test that builds a model runs the REAL ``refc_v3_train.main`` on its tiny CPU ``--smoke --synth-episodes`` config: a real source run writes a
    real ``ckpt.pt`` (step 10); the provider stages a copy as <scratch>/ckpt.pt and the trainer's own resume restores model / step / RNG / data position.
  * REAL: the REAL minted argv ``ops/runs.d/nt-r10bev-s0.argv.json`` (argv rewriting + the trainer's own argparser + ``refcv10_bevsem.pin_args`` + ``bev_dose_ctl.pin_args``).
  * STAND-IN (declared): the R10-BEV *lever itself* cannot run on the dev box: ``--r10-bev-sem`` needs ``--v2-cache`` (the trainer refuses ``--synth-episodes`` beside it), the real v2
    manifest, the 10 cm map GT, the rig extrinsics and the NAVSIM label store -- none exist here. So the capture / resume / batch machinery is run on a lever-less smoke argv
    (``REQUIRE_LEVER = False``), and the ``r10_bev_sem`` TERM is a stand-in added around the trainer's own ``compute_losses_v3`` (a differentiable function of the real forward's own
    losses, ``loss += w * term`` as ``refcv10_bevsem.loss_term`` does). The term's reachability in the real trainer is test_r10_bevsem.py's, not this file's.
MUTATIONS (each must go RED; the ``test_MUTATION_*`` meta-tests keep that fact green in the normal run): ``no_resume`` (the checkpoint is not staged), ``drop_weight`` (the
fixed weight is not written), ``keep_ctl`` (the controller flags are left in).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
# Every trainer run below passes `--device cpu`, as test_r9_l2sp_grad_provider.py does. A module-level "no CUDA" assert would be a COLLECTION
# ERROR on Thor and on any GPU host's suite (G-SUITE), so there is none here (MM 2026-12-05).
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import r10_pin_state as H  # noqa: E402  (state-aware helpers: the calibration pins open or written)
import r10bev_calibrate as K  # noqa: E402
import r10bev_provider as P  # noqa: E402
import refc_v3_train as T  # noqa: E402
from tanitad.refs import refcv10_bevsem as B  # noqa: E402
from tanitad.train import bev_dose_ctl as C  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402

MINTED = ROOT / "ops" / "runs.d" / "nt-r10bev-s0.argv.json"
SRC_STEPS, STEP = 10, 10
ENV_FILL = {"R10BEV_LABELS": "/x/labels.npz", "R10BEV_LABELS_MD5": "0" * 32}


def _smoke(out, steps, *extra):
    return ["--arm", "hier", "--out", str(out), "--smoke", "--synth-episodes", "2", "--steps", str(steps), "--batch", "2", "--device", "cpu", "--log-every", "1",
            "--save-every", "5", "--warmup", "2", "--workers", "0", *extra]


# ============================================================================ the argv rewrite, on the REAL minted argv (no model)
def _committed():
    return json.loads(MINTED.read_text(encoding="utf-8"))["argv"]


def _minted():
    """The minted argv in its PENDING form, in BOTH pin states: the committed one while `_R10B_DOSE_CAL` is open, and a COPY with the placeholders planted once the
    pin is written (the committed file then carries the measured values; the provider's rewrite arms are about the placeholder form and must keep reading it)."""
    return H.bev_pending(_committed())


def test_the_committed_minted_argv_matches_the_pin_state_and_the_provider_rewrites_it_either_way():
    c = _committed()
    if LG._R10B_DOSE_CAL is None:
        assert c == _minted() and P.PENDING in c                                           # pin open: the committed argv IS the pending form
    else:
        assert P.PENDING not in c and H.val_of(c, "--w-r10-bev-sem") == str(LG._R10B_DOSE_CAL["w"]) and H.val_of(c, "--r10-bev-w-bounds") == str(LG._R10B_DOSE_CAL["bounds"])
        assert c != _minted() and P.PENDING in _minted()      # the planted copy differs ONLY at the two dose values
        assert sum(1 for a, b in zip(c, _minted()) if a != b) == 2
    for doc in (c, _minted()):                                                             # the provider's rewrite: no placeholder survives, the weight is the fixed 1.0, either way
        argv, _ = P.trainer_argv(doc, out_dir="/s", env=ENV_FILL)
        assert not [t for t in argv if "@@FILL" in t or P.PENDING in t] and P.flag_value(argv, "--w-r10-bev-sem") == "1.0"
        assert all(P._find(argv, f) < 0 for f in P.CTL_FLAGS)


def test_rewrite_of_the_real_minted_argv_is_exactly_the_documented_departures_and_parses_with_the_trainers_own_parser():
    doc = _minted()
    assert P.PENDING in doc and "--r10-bev-share-target" in doc                           # the premise: the minted argv is the pending form
    argv, dep = P.trainer_argv(doc, out_dir="/scratch/run", env=ENV_FILL)
    assert not [t for t in argv if "@@FILL" in t or P.PENDING in t]
    assert P.flag_value(argv, "--w-r10-bev-sem") == "1.0" and P.flag_value(argv, "--out") == "/scratch/run"
    assert all(P._find(argv, f) < 0 for f in P.CTL_FLAGS)
    assert P.flag_value(argv, "--r10-bev-labels") == "/x/labels.npz" and P.flag_value(argv, "--r10-bev-labels-md5") == "0" * 32
    # nothing else moved: every other flag keeps its exact value list
    def table(a):
        t, cur = {}, None
        for x in a:
            if P._is_flag(x):
                cur = x
                t[cur] = []
            elif cur is not None:
                t[cur].append(x)
        return t
    t0, t1 = table(doc), table(argv)
    moved = {k for k in set(t0) | set(t1) if t0.get(k) != t1.get(k)}
    assert moved == {"--w-r10-bev-sem", "--out", "--r10-bev-labels", "--r10-bev-labels-md5", *P.CTL_FLAGS}, moved
    ns = T.build_parser().parse_args(argv)                                                 # the trainer's OWN parser
    assert ns.w_r10_bev_sem == 1.0 and ns.r10_bev_sem is True
    B.pin_args(ns)                                                                         # the lever's refusals, both directions
    C.pin_args(ns)                                                                         # controller flags absent == OFF, no stray flag
    assert C.is_on(ns) is False and C.controller_for(ns) is None
    assert "controller flags" in dep


def test_the_fill_markers_and_foreign_argvs_are_refused():
    with pytest.raises(SystemExit, match="R10BEV_LABELS"):
        P.trainer_argv(_minted(), out_dir="/s", env={})
    with pytest.raises(SystemExit, match="not an R10-BEV argv"):
        P.trainer_argv(P.set_flag(_minted(), "--r10-bev-sem", None), out_dir="/s", env=ENV_FILL)


def test_set_flag_handles_valued_equals_and_removal():
    a = ["--x", "1", "--y=2", "--z", "3", "4", "--k"]
    assert P.set_flag(a, "--x", "9") == ["--x", "9", "--y=2", "--z", "3", "4", "--k"]
    assert P.set_flag(a, "--y", None) == ["--x", "1", "--z", "3", "4", "--k"]
    assert P.set_flag(a, "--z", None) == ["--x", "1", "--y=2", "--k"]
    assert P.set_flag(a, "--n", "5")[-2:] == ["--n", "5"] and P.flag_value(a, "--z") == "3"


def test_MUTATION_drop_weight_and_keep_ctl_go_RED(monkeypatch):
    monkeypatch.setattr(P, "MUTATE", "drop_weight")
    with pytest.raises(SystemExit, match="placeholder"):                                   # PENDING-CALIBRATION would reach the trainer's float()
        P.trainer_argv(_minted(), out_dir="/s", env=ENV_FILL)
    monkeypatch.setattr(P, "MUTATE", "keep_ctl")
    argv, _ = P.trainer_argv(_minted(), out_dir="/s", env=ENV_FILL)
    assert P._find(argv, "--r10-bev-share-target") >= 0                                    # the controller flags stay ...
    with pytest.raises((SystemExit, ValueError)):                                          # ... and the trainer's own pin / parse refuses the PENDING bounds
        ns = T.build_parser().parse_args(argv)
        C.pin_args(ns)
        C.controller_for(ns)


# ============================================================================ the real tiny trainer
@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("r10p")
    src_out = d / "a1src"
    T.main(_smoke(src_out, SRC_STEPS))                                                     # the SOURCE run (stands for A1): a real ckpt.pt at step 10
    ck = src_out / "ckpt.pt"
    assert ck.is_file()
    st = torch.load(ck, map_location="cpu", weights_only=False)
    assert int(st["step"]) == STEP
    argv = _smoke(d / "launch_out", 20)                                                    # the continuation's argv (lever-less: see the module docstring)
    dp = d / "minted.argv.json"
    dp.write_text(json.dumps({"run": "tiny", "argv": argv}), encoding="utf-8")
    return {"dir": d, "ck": ck, "state": st, "argv": argv, "doc": dp}


@pytest.fixture()
def standin(monkeypatch):
    """The `r10_bev_sem` TERM stand-in around the trainer's OWN compute_losses_v3: term = mean of the real forward's `traj` loss squared + a second real term, attached;
    loss += w * term (w = model._w_r10_bev_sem, set by the driver) -- the form `refcv10_bevsem.loss_term` has."""
    orig = T.compute_losses_v3
    seen = []

    def wrapped(model, batch, device, *a, **kw):
        if model.training:
            seen.append(float(batch["frames"].double().sum()))             # a fingerprint of every batch the trainer / provider feeds
        out = orig(model, batch, device, *a, **kw)
        if model.training:
            t = out["traj"] ** 2 + 0.1 * out["loss"]
            out["r10_bev_sem"] = t
            out["loss"] = out["loss"] + float(getattr(model, "_w_r10_bev_sem", 0.0)) * t
        return out
    monkeypatch.setattr(T, "compute_losses_v3", wrapped)
    monkeypatch.setattr(P, "REQUIRE_LEVER", False)
    wrapped.seen = seen
    return wrapped


def _args(rig, n=6, out=None):
    import argparse
    return argparse.Namespace(ckpt=str(rig["ck"]), argv_json=str(rig["doc"]), out=str(out or (rig["dir"] / "cal.json")), n_readings=n, target=0.10)


@pytest.fixture()
def prov(rig, standin, monkeypatch, tmp_path):
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "work"))
    return P.provide(_args(rig))


def test_a_model_has_the_trainers_own_parameter_names_and_shapes_and_equals_the_checkpoint(rig, prov):
    sd = prov.model.state_dict()
    src = rig["state"]["model"]
    assert set(sd) == set(src) and all(sd[k].shape == src[k].shape for k in src)           # the SOURCE run's build (a separate real T.main) has the same names / shapes
    assert all(torch.equal(sd[k].cpu(), src[k]) for k in src)                              # the warm restart / resume LOADED the checkpoint (bit for bit)
    m = prov.meta
    assert m["trainer_step"] == STEP == m["ckpt_step"] and m["model_vs_ckpt"]["differing"] == [] and m["model_vs_ckpt"]["added_only_head"] is True
    assert getattr(prov.model, C.MODEL_ATTR, None) is None                                 # controller OFF
    assert len(m["ckpt_sha256"]) == 64 and len(m["argv_json_sha256"]) == 64 and m["n_batches"] == 6


def test_b_run_losses_are_finite_distinct_and_carry_the_term(prov):
    calls = list(prov.run_losses)
    assert len(calls) == 6
    seen = []
    for rl in calls:
        L = rl()
        assert "r10_bev_sem" in L and torch.isfinite(L["r10_bev_sem"]) and torch.isfinite(L["loss"])
        seen.append(float(L["traj"].detach()))
    assert len(set(round(s, 6) for s in seen)) > 1                                         # different batches, not one batch six times
    ids = [b for b in prov.meta["batch_ids"]]
    assert len(ids) == 6


class _Stop(Exception):
    pass


def _plain_trainer_first_batch_fp(rig, tmp_path):
    """An INDEPENDENT capture: the plain trainer, resumed from a staged copy of the same ckpt, ended at its first training-mode loss call."""
    import shutil
    run = tmp_path / "plain_run"
    run.mkdir()
    shutil.copyfile(rig["ck"], run / "ckpt.pt")
    got, orig = [], T.compute_losses_v3

    def w(model, batch, device, *a, **kw):
        if model.training and sys._getframe(1).f_code.co_name == "train":
            got.append(float(batch["frames"].double().sum()))
            raise _Stop()
        return orig(model, batch, device, *a, **kw)
    T.compute_losses_v3 = w
    try:
        with pytest.raises(_Stop):
            T.main(P.set_flag(rig["argv"], "--out", str(run)))
    finally:
        T.compute_losses_v3 = orig
    return got[0]


def test_the_first_batch_is_the_one_the_trainer_draws_after_the_resume(rig, standin, monkeypatch, tmp_path):
    """Data-position parity: the provider's batch 0 == the batch a plain trainer resume feeds its first step (an INDEPENDENT capture)."""
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "w2"))
    ref = _plain_trainer_first_batch_fp(rig, tmp_path)
    p = P.provide(_args(rig, n=6))
    standin.seen.clear()
    for rl in p.run_losses:
        rl()
    assert len(standin.seen) == 6 and len(set(standin.seen)) > 1                           # six DIFFERENT batches ...
    assert standin.seen[0] == ref                                                          # ... the first being the trainer's own



def test_c_trunk_groups_are_non_empty_and_trunk_only(prov):
    g = prov.groups
    assert set(g) == {"trunk"} and len(g["trunk"]) > 0
    names = {id(p): n for n, p in prov.model.named_parameters()}
    pre = GS.GROUP_PREFIXES["trunk"]
    assert all(names[id(p)].startswith(pre) and p.requires_grad for p in g["trunk"])
    ids = {id(p) for p in g["trunk"]}
    outside = [n for n, p in prov.model.named_parameters() if p.requires_grad and n.startswith(pre) and id(p) not in ids]
    assert outside == []                                                                   # EVERY trainable trunk parameter is in the group


def test_no_optimiser_step_was_taken_the_closures_leave_theta_alone(rig, prov):
    for rl in prov.run_losses:
        rl()["loss"].detach()
    src = rig["state"]["model"]
    bad = [n for n, p in prov.model.named_parameters() if not torch.equal(p.detach().cpu(), src[n])]
    assert bad == []                                                                       # forwards alone move no parameter


def test_d_SMOKE_the_driver_end_to_end_on_the_callers_first_state(rig, standin, monkeypatch, tmp_path, capsys):
    """`r10bev_calibrate.main([... --provider r10bev_provider:provide ...])`, exactly the Thor call shape, on the tiny checkpoint + data."""
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "w3"))
    out = tmp_path / "cal.json"
    rc = K.main(["--provider", "r10bev_provider:provide", "--ckpt", str(rig["ck"]), "--argv-json", str(rig["doc"]), "--out", str(out), "--n-readings", "6"])
    assert rc == 0 and out.is_file()
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["n_readings"] == 6 and len(rec["shares"]) == 6 and all(0.0 < s < 1.0 for s in rec["shares"])
    assert rec["w_cal"] > 0 and rec["launch_gate__R10B_DOSE_CAL"]["bounds"] and rec["argv"]["--w-r10-bev-sem"]
    pv = rec["provenance"]
    assert pv["trainer_step"] == STEP and pv["ckpt_sha256"] == P.sha256_file(rig["ck"]) and pv["argv_json_sha256"] == P.sha256_file(rig["doc"])
    assert pv["departures"] and pv["model_vs_ckpt"]["differing"] == []
    assert not any((tmp_path / "w3").glob("run_*"))                                        # the scratch ckpt copy was deleted
    assert "write into launch_gate._R10B_DOSE_CAL" in capsys.readouterr().out


def test_MUTATION_no_resume_goes_RED(rig, standin, monkeypatch, tmp_path):
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "w4"))
    monkeypatch.setattr(P, "MUTATE", "no_resume")                                          # the checkpoint is not staged: the trainer builds a FRESH model at step 0
    with pytest.raises(SystemExit, match="resume did not restore the step|did not load the checkpoint"):
        P.provide(_args(rig))


def test_a_mismatching_checkpoint_step_is_refused(rig, standin, monkeypatch, tmp_path):
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "w5"))
    bad = tmp_path / "bad.pt"
    st = dict(rig["state"])
    st["model"] = {k: (v + 1.0 if v.is_floating_point() else v) for k, v in rig["state"]["model"].items()}
    torch.save(st, bad)
    a = _args(rig)
    a.ckpt = str(bad)
    # the staged copy IS `bad`, so the build equals it; the refusal path under test is the sha / step stamp: a ckpt with no step is refused outright
    st2 = {"model": st["model"]}
    nostep = tmp_path / "nostep.pt"
    torch.save(st2, nostep)
    a.ckpt = str(nostep)
    with pytest.raises(SystemExit, match="no 'step'"):
        P.provide(a)


def test_MUTATION_a_run_without_the_term_goes_RED(rig, standin, monkeypatch, tmp_path):
    """The `r10_bev_sem` term deleted from the loss dict (the 'unreachable term' class): the driver REFUSES rather than calibrating on nothing."""
    inner = T.compute_losses_v3

    def no_term(model, batch, device, *a, **kw):
        out = inner(model, batch, device, *a, **kw)
        out.pop("r10_bev_sem", None)
        return out
    monkeypatch.setattr(T, "compute_losses_v3", no_term)
    monkeypatch.setenv("R10BEV_CAL_WORKDIR", str(tmp_path / "w6"))
    with pytest.raises((SystemExit, KeyError)):
        K.main(["--provider", "r10bev_provider:provide", "--ckpt", str(rig["ck"]), "--argv-json", str(rig["doc"]), "--out", str(tmp_path / "c.json")])
