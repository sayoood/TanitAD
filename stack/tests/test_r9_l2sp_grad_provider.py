"""FAM-1 FL2 -- the REAL-model gradient provider of ``r9_l2sp_calibrate.py --grads`` (``r9_l2sp_grad_provider.py``; hold_r9_l2sp_provider, BRANCH-MODE revision).

The class this file exists for is "built, tested, and UNREACHABLE FROM ITS CALLER", and (the MM review) "a plain run is not the branch": the first revision ran a PLAIN gate smoke and
loaded only the model, so the map-dose controller, the step, the data position and the RNG sat at their step-0 values (the map term at the argv's initial w = 25, not the in-force ~1.8).
The provider now runs the trainer's OWN ``main`` in BRANCH MODE (``--wsd-branch-from`` kept, only the two FL2 flags removed), so the trainer's resume restores all of it. On the tiny CPU
``--smoke --synth-episodes`` config (a real 40-step WSD source run with a full ckpt at step 20, then the branch):

  1. the provider's gradients equal ``CAL.encoder_grads(model, losses["loss"])`` computed DIRECTLY on the same model, batch and RNG with the anchor absent (allclose 1e-6), and are non-zero;
  2. BRANCH STATE: at the capture the model equals the source ckpt bit for bit, the trainer's step is 20 (not 0) and the lr is the ckpt's; a stub trainer with a controller proves the IN-FORCE
     weight (1.83) is what is logged, not the argv's initial one (25), and a plain-run trainer is REFUSED;
  3. END TO END: provider -> ``r9_l2sp_calibrate --grads`` -> the solved lambda gives share 0.02 under ``grad_share.measure`` on that model;
  4. the refusals (not an FL2 argv, wrong / unstamped ckpt step, no config.json, sha mismatch, batch-index, device, trainable-set mismatch, anchor present);
  5. MUTATIONS, each recorded RED: ``R9_L2SP_MUTATE=keep_anchor`` (anchor left attached) and ``R9_L2SP_MUTATE=drop_branch`` (the branch flags dropped = the old plain smoke) make
     the equality / branch-state tests FAIL; the ``test_MUTATION_*`` meta-tests keep both facts green in the normal suite.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r9_l2sp_calibrate as CAL  # noqa: E402
import r9_l2sp_grad_provider as P  # noqa: E402
import refc_v3_train as T  # noqa: E402
from tanitad.train import fam1_levers as F  # noqa: E402
from tanitad.train import grad_share as GS  # noqa: E402

STEP = 20
MUT = os.environ.get("R9_L2SP_MUTATE", "")
MUTATE_ANCHOR, MUTATE_BRANCH = MUT == "keep_anchor", MUT == "drop_branch"


def _common(out, steps, *extra):
    return ["--arm", "hier", "--out", str(out), "--smoke", "--synth-episodes", "2", "--steps", str(steps), "--batch", "2", "--device", "cpu", "--log-every", "1", "--save-every", "100",
            "--warmup", "5", "--lr-schedule", "wsd", "--wsd-decay-steps", "10", "--workers", "0", *extra]


def _perturb(sd, seed, scale):
    g = torch.Generator().manual_seed(seed)
    return {k: (v + scale * torch.randn(v.shape, generator=g, dtype=v.dtype) if k.startswith("core.encoder.") and v.is_floating_point() else v.clone()) for k, v in sd.items()}


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("l2p")
    src_out = d / "e3src"
    T.main(_common(src_out, 40, "--save-at", "20"))                                    # the SOURCE run: warm-up 5, stable 5..29, decay 30..39; full ckpt at 20 + config.json
    src = src_out / "ckpt_full_20.pt"
    assert src.is_file() and (src_out / "config.json").is_file()
    st = torch.load(src, map_location="cpu", weights_only=False)
    refp = d / "ref.pt"
    torch.save({"model": _perturb(st["model"], 2, 0.05), "kind": "ema_model_only"}, refp)      # theta_0 != theta
    argv = _common(d / "launch_out", 30, "--wsd-branch-from", str(src), "--wsd-branch-decay", "10", P.FLAG_L2SP, "@@FILL:L2SP_LAMBDA@@", P.FLAG_REF, str(refp))
    doc = {"schema": P.ARGV_SCHEMA, "profile": P.FL2_PROFILE, "arm": "tiny_fl2", "argv": argv}
    dp = d / "fl2.argv.json"
    dp.write_text(json.dumps(doc), encoding="utf-8")
    return {"dir": d, "src": src, "src_state": st, "ref": torch.load(refp, weights_only=False)["model"], "refp": refp, "doc": dp, "docobj": doc}


def _provide(rig, name="w", **kw):
    kw.setdefault("expect_step", STEP)
    kw.setdefault("_mutation_keep_anchor", MUTATE_ANCHOR)
    kw.setdefault("_mutation_drop_branch", MUTATE_BRANCH)
    return P.provide(rig["doc"], rig["src"], work_dir=rig["dir"] / name, **kw)


def _direct(cap):
    """The reference: the SAME model / batch / RNG / buffers, the anchor absent, gradients by the calibrator's own helper."""
    model = cap["model"]
    P.restore_forward_state(T, cap)
    keep = T._fam1.loss_term
    T._fam1.loss_term = lambda m, extra: None                         # the non-anchor loss, whatever is attached
    try:
        losses = T.compute_losses_v3(model, cap["batch"], "cpu", **cap["call_kwargs"])
        return losses, CAL.encoder_grads(model, losses["loss"])
    finally:
        T._fam1.loss_term = keep


def test_provider_gradients_equal_the_direct_encoder_grads_with_the_anchor_absent(rig):
    cap = _provide(rig)
    _losses, want = _direct(cap)
    got = cap["grads"]
    assert set(got) == set(want) == set(F.trainable_encoder_params(cap["model"])) and len(got) > 0
    assert sum(float(g.abs().sum()) for g in got.values()) > 0.0                                 # non-zero ...
    for n in got:                                                                                # ... and equal to 1e-6
        assert torch.allclose(got[n], want[n], rtol=0.0, atol=1e-6), n
    assert cap["sidecar"]["anchor_absent"] is True or MUTATE_ANCHOR


def test_BRANCH_STATE_the_capture_is_the_branch_at_its_source_step_not_a_plain_run(rig):
    cap = _provide(rig)
    sc = cap["sidecar"]
    assert sc["mode"] == "branch" and sc["model_equals_source"] is True and sc["step_equals_source"] is True
    assert sc["in_force"]["step"] == STEP                                                        # the trainer's own resume put the step there (a plain run reads 0)
    saved_lr = torch.load(rig["src"], map_location="cpu", weights_only=False)["opt"]["param_groups"][0]["lr"]
    assert sc["in_force"]["lr"][0] == pytest.approx(saved_lr, rel=1e-6)                          # the schedule at step 20, not the warm-up's step-0 lr
    P.restore_forward_state(T, cap)                                                              # the forward mutated BN buffers; the pre-forward state is what was checked
    sd = cap["model"].state_dict()
    assert all(torch.equal(sd[k].cpu(), v) for k, v in rig["src_state"]["model"].items())          # bit-exact: the source's TRAINED state
    argv = sc["trainer_argv"]
    assert P.FLAG_BRANCH in argv and P.FLAG_BRANCH_DECAY in argv and "--steps" in argv and P.FLAG_L2SP not in argv and P.FLAG_REF not in argv
    assert "--device" in argv and argv[argv.index("--device") + 1] == "cpu"                       # the argv's own device: the preflight compares it
    assert sc["batch"]["keys"] and sc["terms"] and len(sc["ckpt_sha256"]) == 64 and len(sc["argv_sha256"]) == 64


def _stub_trainer(tmp_path, *, step, w_eff, w_model, state):
    """A stand-in trainer: main -> train() (a function NAMED train, with the trainer's own locals `step` / `_dose` / `opt`) -> compute_losses_v3."""
    m = torch.nn.Module()
    m.core = torch.nn.Module()
    m.core.encoder = torch.nn.Linear(3, 2)
    m.load_state_dict(state)
    m.train()
    stub = types.SimpleNamespace()
    stub.compute_losses_v3 = lambda model, batch, device, **kw: {"loss": model.core.encoder(batch).pow(2).sum()}
    stub.rng_state_capture = lambda model=None: {}

    def train(args, _step=step):
        step = _step                                              # noqa: F841 (the provider reads the frame's `step`, `_dose`, `opt`)
        _dose = types.SimpleNamespace(w_eff=w_eff)                # noqa: F841
        opt = torch.optim.SGD(m.parameters(), lr=0.1)             # noqa: F841
        m._w_map_hires = w_model
        return stub.compute_losses_v3(m, torch.ones(4, 3), "cpu")
    stub.main = lambda argv: train(None)
    p = tmp_path / ("stub_src_%d.pt" % step)
    torch.save({"model": {k: v.clone() for k, v in state.items()}, "step": 20}, p)
    return stub, p


def test_IN_FORCE_the_logged_map_weight_is_the_controllers_not_the_argvs_initial_one(tmp_path):
    state = {"core.encoder.weight": torch.randn(2, 3), "core.encoder.bias": torch.randn(2)}
    stub, p = _stub_trainer(tmp_path, step=20, w_eff=1.83, w_model=1.83, state=state)
    cap = P.capture_first_step(stub, [], p, expect_step=20)
    assert cap["in_force"]["dose_w_eff"] == pytest.approx(1.83) and cap["in_force"]["w_map_hires"] == pytest.approx(1.83) and cap["in_force"]["step"] == 20
    assert cap["in_force"]["w_map_hires"] != 25.0                                                # the argv's INITIAL --w-map-hires
    # MUTATION (the old plain-smoke design: step 0, initial weight): REFUSED by the step check ...
    stub0, p0 = _stub_trainer(tmp_path, step=0, w_eff=25.0, w_model=25.0, state=state)
    with pytest.raises(SystemExit, match="the trainer's step is 0"):
        P.capture_first_step(stub0, [], p0, expect_step=20)
    # ... and with the check off the logged weight is 25, which the assertion above would call RED
    cap0 = P.capture_first_step(stub0, [], p0, expect_step=20, enforce_state=False)
    assert cap0["in_force"]["w_map_hires"] == 25.0 and cap0["step_equals_source"] is False
    # a model that is not the ckpt's is REFUSED too
    bad = {k: v + 1.0 for k, v in state.items()}
    stubb, pb = _stub_trainer(tmp_path, step=20, w_eff=1.83, w_model=1.83, state=state)
    torch.save({"model": bad, "step": 20}, pb)
    with pytest.raises(SystemExit, match="NOT the source ckpt's state"):
        P.capture_first_step(stubb, [], pb, expect_step=20)


def test_MUTATION_dropping_the_branch_flags_is_the_old_plain_smoke_and_the_branch_state_test_goes_red(rig):
    cap = _provide(rig, "w_plain", _mutation_keep_anchor=False, _mutation_drop_branch=True)
    sc = cap["sidecar"]
    assert P.FLAG_BRANCH not in sc["trainer_argv"] and sc["step_equals_source"] is False and sc["model_equals_source"] is False
    assert sc["in_force"]["step"] != STEP                                                         # what test_BRANCH_STATE asserts, and what makes it RED
    with pytest.raises(SystemExit, match="NOT the source ckpt's state"):                         # with the state checks ON the plain run is refused
        P.capture_first_step(T, sc["trainer_argv"], rig["src"], expect_step=STEP)


def test_END_TO_END_provider_then_calibrate_gives_share_002(rig, capsys):
    out = rig["dir"] / "grads.pt"
    assert P.main(["--argv-json", str(rig["doc"]), "--model-ckpt", str(rig["src"]), "--out", str(out), "--expect-step", str(STEP), "--work-dir", str(rig["dir"] / "w_cli")]) == 0
    side = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert side["n_tensors"] > 0 and side["grads_sha256"] and side["anchor_absent"] is True and side["in_force"]["step"] == STEP
    rec_p = rig["dir"] / "cal.json"
    assert CAL.main(["--model-ckpt", str(rig["src"]), "--ref-ckpt", str(rig["refp"]), "--grads", str(out), "--out", str(rec_p)]) == 0
    assert "LITERAL --w-trunk-l2sp" in capsys.readouterr().out
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    cap = _provide(rig, "w_share")
    model = cap["model"]
    rec12 = CAL.calibrate({n: p.detach() for n, p in model.named_parameters() if n.startswith("core.encoder.")}, rig["ref"], cap["grads"], 0.02, digits=12)
    assert rec12["lambda"] == pytest.approx(rec["lambda"], rel=2e-3)
    anchor = F.build_anchor(model, rig["ref"])
    P.restore_forward_state(T, cap)
    keep = T._fam1.loss_term
    T._fam1.loss_term = lambda m, extra: None
    try:
        losses = T.compute_losses_v3(model, cap["batch"], "cpu", **cap["call_kwargs"])
    finally:
        T._fam1.loss_term = keep
    term = rec12["lambda"] * anchor.sq_dist()
    row = GS.measure({"l2sp": term}, losses["loss"] + term, {"trunk": list(F.trainable_encoder_params(model).values())})
    assert row["gs_trunk_proj_l2sp"] == pytest.approx(0.02, abs=2e-4)
    assert rec12["share_at_lambda"] == pytest.approx(0.02, abs=1e-12)


def test_REFUSALS(rig):
    d = rig["dir"]
    bad = dict(rig["docobj"], profile="refcv9-full-fl1")
    (d / "bad1.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="not an FL2 argv doc"):
        P.provide(d / "bad1.json", rig["src"], work_dir=d / "r1", expect_step=STEP)
    no = dict(rig["docobj"], argv=[t for t in rig["docobj"]["argv"] if t != P.FLAG_REF])
    (d / "bad2.json").write_text(json.dumps(no), encoding="utf-8")
    with pytest.raises(SystemExit, match="not an FL2 branch argv"):
        P.provide(d / "bad2.json", rig["src"], work_dir=d / "r2", expect_step=STEP)
    with pytest.raises(SystemExit, match="is at step %d" % STEP):
        P.provide(rig["doc"], rig["src"], work_dir=d / "r3", expect_step=STEP + 1)
    (d / "ns").mkdir()
    torch.save({"model": rig["src_state"]["model"]}, d / "ns" / "nostep.pt")
    (d / "ns" / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="stores no 'step'"):
        P.provide(rig["doc"], d / "ns" / "nostep.pt", work_dir=d / "r4", expect_step=STEP)
    (d / "nc").mkdir()
    torch.save({"model": rig["src_state"]["model"], "step": STEP}, d / "nc" / "ckpt.pt")
    with pytest.raises(SystemExit, match="no config.json beside it"):
        P.provide(rig["doc"], d / "nc" / "ckpt.pt", work_dir=d / "r4b", expect_step=STEP)
    with pytest.raises(SystemExit, match="sha256"):
        P.provide(rig["doc"], rig["src"], work_dir=d / "r5", expect_step=STEP, ckpt_sha256="0" * 64)
    with pytest.raises(SystemExit, match="only 0 is supported"):
        P.provide(rig["doc"], rig["src"], work_dir=d / "r6", expect_step=STEP, batch_index=1)
    with pytest.raises(SystemExit, match="CPU only"):
        P.provide(rig["doc"], rig["src"], work_dir=d / "r7", expect_step=STEP, device="cuda")
    with pytest.raises(SystemExit, match="is at step 20"):                                          # the default expected step is the argv's branch source step (60,500)
        P.provide(rig["doc"], rig["src"], work_dir=d / "r8")


def test_REFUSAL_a_built_encoder_set_that_differs_from_fam1_trainable_encoder_params(rig):
    keep = F.trainable_encoder_params

    def short(model):
        r = keep(model)
        r.pop(sorted(r)[0])
        return r
    F.trainable_encoder_params = short
    try:
        with pytest.raises(SystemExit, match="gradient names differ"):
            _provide(rig, "w_set", _mutation_keep_anchor=False, _mutation_drop_branch=False)
    finally:
        F.trainable_encoder_params = keep


def test_REFUSAL_an_attached_anchor_is_refused_by_the_absence_check(rig):
    doc, _sha = P.load_fl2_doc(rig["doc"])
    argv, _dep = P.trainer_argv(doc["argv"], out_dir=str(rig["dir"] / "w_att" / "o"), model_ckpt=str(rig["src"]), keep_anchor=True)
    with pytest.raises(SystemExit, match="NOT absent|L2-SP contribution"):
        P.capture_first_step(T, argv, rig["src"], expect_step=STEP, enforce_anchor_absent=True)


def test_MUTATION_an_anchor_left_attached_makes_the_equality_test_red(rig):
    cap = _provide(rig, "w_mut", _mutation_keep_anchor=True, _mutation_drop_branch=False)
    assert cap["sidecar"]["anchor_absent"] is False
    _losses, want = _direct(cap)
    worst = max(float((cap["grads"][n] - want[n]).abs().max()) for n in want)
    assert worst > 1e-3, "the mutated provider still equals the direct gradients: the equality test cannot see an attached anchor"
    lam = float(P.DUMMY_LAMBDA)
    for n, p in F.trainable_encoder_params(cap["model"]).items():                                  # the gap IS 2 lambda (theta - theta_0), on every tensor
        assert torch.allclose(cap["grads"][n] - want[n], 2.0 * lam * (rig["src_state"]["model"][n].to(p.dtype) - rig["ref"][n].to(p.dtype)), atol=1e-5, rtol=1e-4), n
