"""BUILD_SPEC B4 + T9: the launch-gate profile `refcv9-full-pr` (refcv9 lever PR, PR-S form: the scalar-only progress head trained INSIDE the main run).

PI go 2026-12-06 ("PR-S scalar-only V2", PREREG_R9_PROGRESS_RESIDUAL s7 Q5). The profile is the FAM-1 rig (D1's argv, branched from E3's step-60,500 checkpoint, decay 12,780, 73,280 steps) plus the
PR-S delta ONLY. THE CLASS THIS FILE EXISTS FOR ("built, tested, unreachable from its caller"): each rule below has a RED arm that must fail, and the G-LIVE arm runs the trainer's OWN loss
path (`compute_losses_v3` -> `backward()`) with the B2b hop deleted. Run the WHOLE file (the real-trainer arms share module state with test_r9_progress_residual), never `-k`.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
for _p in (str(ROOT), str(ROOT / "scripts"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import test_r9_progress_residual as PRT  # noqa: E402  (the real-trainer helpers: `_real`, `_mutant_trainer`, the PR-S argv)
import _refcv8_rig as R  # noqa: E402

RUNS = ROOT / "ops" / "runs.d"
PR = "refcv9-full-pr"
SRC = "/home/nvidia/r8ns/r9e3/fl_src/e3_s60500"
PR_FLAGS = ("--r9-progress-head", "--r9-prog-joint", "--r9-prog-scalar-only", "--r9-prog-ztac-grad", "--r9-decision", "--w-r9-prog", "--r9-hidden", "--r9-seed")


def _doc():
    return json.loads((RUNS / "r9e3_K2DC02_pr.argv.json").read_text(encoding="utf-8"))


def _pmap(tmp_path):
    """A stand-in for the capture dir (fl_src/e3_s60500): ckpt.pt, E3's config.json and the SHA256 file the capture writes only on success."""
    src = tmp_path / "flsrc"
    src.mkdir(exist_ok=True)
    (src / "ckpt.pt").write_bytes(b"captured-step-60500")
    e3 = json.loads((RUNS / "r9e3_K2DC02.argv.json").read_text(encoding="utf-8"))
    (src / "config.json").write_text(json.dumps({"argv_effective": e3["argv"]}), encoding="utf-8")
    (src / "SHA256").write_text(f"{hashlib.sha256(b'captured-step-60500').hexdigest()}  ckpt.pt\n{hashlib.sha256((src / 'config.json').read_bytes()).hexdigest()}  config.json\n", encoding="utf-8")
    return [(SRC, str(src))]


def _set(argv, flag, *vals):
    a = list(argv)
    i = a.index(flag)
    j = i + 1
    while j < len(a) and not a[j].startswith("--"):
        j += 1
    return a[:i + 1] + list(vals) + a[j:]


def _drop(argv, flag):
    a = list(argv)
    i = a.index(flag)
    j = i + 1
    while j < len(a) and not a[j].startswith("--"):
        j += 1
    return a[:i] + a[j:]


def _rules(argv, tmp_path, prof=PR, new_only=True):
    """The profile's static refusals on `argv`, minus the host-bound ones D1's own doc reads (`_ctl`): what THIS argv adds."""
    got = LG.profile_argv_rules(LG.PROFILES[prof], argv, pmap=_pmap(tmp_path))[0]
    return [r for r in got if r not in _ctl(tmp_path)] if new_only else got


# =========================================================================== #
# the arm doc and the static rules                                            #
# =========================================================================== #
def test_ARM_doc_is_a_draft_on_the_PR_profile_and_names_every_default_disabling_flag():
    d = _doc()
    assert d["profile"] == PR and d["status"] == "DRAFT" and d["placeholders"] == [] and d["steps"] == 73280
    a = d["argv"]
    for f in ("--r9-progress-head", "--r9-prog-joint", "--r9-prog-scalar-only"):
        assert f in a
    assert a[a.index("--r9-decision") + 1] == "none" and a[a.index("--w-r9-prog") + 1] == "1.0" and a[a.index("--r9-hidden") + 1] == "128"
    assert a[a.index("--r9-prog-ztac-grad") + 1] == "0.0" and a[a.index("--opt") + 1] == "dd" and a[a.index("--residual-prior") + 1] == "ha0_ext_pose"
    assert a[a.index("--wsd-branch-from") + 1] == LG._FAM1_SRC_CKPT and a[a.index("--wsd-branch-decay") + 1] == "12780" and a[a.index("--steps") + 1] == "73280"
    d1 = json.loads((RUNS / "r9e3_K2DC02_d1.argv.json").read_text(encoding="utf-8"))
    assert d["base_sha256"] == hashlib.sha256((RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes()).hexdigest()
    pd, pp = dict(LG.flag_pairs(d1["argv"])), dict(LG.flag_pairs(a))
    diff = sorted(f for f in set(pd) | set(pp) if pd.get(f) != pp.get(f))
    assert diff == sorted(["--out", "--wsd-branch-from", "--wsd-branch-decay", "--steps", *[f for f in PR_FLAGS if f != "--r9-seed"]])      # the rig + the PR-S delta, nothing else


def _ctl(tmp_path):
    """The D1 profile's refusals on D1's own doc on this host (the environment-bound ones: the nav tau record, the init checkpoint's content): what a conformant arm of the family reads here."""
    d1src = tmp_path / "d1src"
    d1src.mkdir(exist_ok=True)
    (d1src / "ckpt_full_30000.pt").write_bytes(b"x")
    e3 = json.loads((RUNS / "r9e3_K2DC02.argv.json").read_text(encoding="utf-8"))
    (d1src / "config.json").write_text(json.dumps({"argv_effective": e3["argv"]}), encoding="utf-8")
    d1 = json.loads((RUNS / "r9e3_K2DC02_d1.argv.json").read_text(encoding="utf-8"))
    return LG.profile_argv_rules(LG.PROFILES["refcv9-full-d1"], d1["argv"], pmap=[("/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02", str(d1src))])[0]


def test_PR_profile_the_arm_adds_no_static_refusal_beyond_D1s(tmp_path):
    ctl, got = _ctl(tmp_path), _rules(_doc()["argv"], tmp_path)
    assert [r for r in got if r not in ctl] == [], [r for r in got if r not in ctl]


def test_PR_profile_open_items_classify_the_PR_flags_here_only():
    a = _doc()["argv"]
    hit = lambda prof: [r for r in LG.open_item_reasons(LG.PROFILES[prof], a) if any(f in r for f in PR_FLAGS)]      # noqa: E731
    assert not hit(PR), hit(PR)
    for other in ("refcv9-full-d1", "refcv9-full-fl1", "refcv9-full-fl2", "refcv9-full", "refcv9-e2"):
        assert hit(other), other                                                                                   # fail closed everywhere else (R9F-UNCLASSIFIED-LEVER)
    ctl = set(LG.open_item_reasons(LG.PROFILES["refcv9-full-d1"], json.loads((RUNS / "r9e3_K2DC02_d1.argv.json").read_text(encoding="utf-8"))["argv"]))
    assert set(LG.open_item_reasons(LG.PROFILES[PR], a)) <= ctl


def test_PR_profile_refuses_any_non_PR_delta(tmp_path):
    a = _doc()["argv"]
    for flag, val in (("--lr", "2e-4"), ("--w-map-hires", "3.0"), ("--ema-decay", "0.999")):
        if flag in a:
            assert any("D1-BRANCH" in r and flag in r for r in _rules(_set(a, flag, val), tmp_path)), flag
    # a FL lever flag is not an admitted delta of this profile
    assert any("D1-BRANCH" in r and "--r9-map-hires-detach-trunk" in r for r in _rules(a + ["--r9-map-hires-detach-trunk"], tmp_path))
    assert any("D1-BRANCH" in r and "--w-trunk-l2sp" in r for r in _rules(a + ["--w-trunk-l2sp", "0.2"], tmp_path))


def test_PR_profile_refuses_the_calibration_stage_and_the_regime_head(tmp_path):
    a = _doc()["argv"]
    for extra in (["--r9-calib-stage"], ["--w-r9-regime", "1.0"], ["--r9-decel-tau", "0.5"]):
        got = _rules(a + extra, tmp_path)
        assert any(extra[0] in r and "must be OFF" in r for r in got), (extra, got)


def test_every_other_profile_still_refuses_the_progress_head_flags():
    a = _doc()["argv"]
    for name, prof in LG.PROFILES.items():
        if name == PR or not name.startswith("refcv9"):
            continue
        reasons, _ = LG.forbidden_lever_reasons(prof, a)
        if name in ("refcv9-e1rig",):
            continue                                                  # the perception-only rig has its own absence rules (it also forbids the full model's flags); not part of the full family
        assert any("--r9-progress-head" in r or "--r9-calib-stage" in r or "--w-r9-prog" in r for r in reasons) or name in ("refcv9-warm",) and reasons, (name, reasons)
    for name in ("refcv9-e2", "refcv9-full", "refcv9-full-d1", "refcv9-full-fl1", "refcv9-full-fl2", "refcv9-warm"):
        reasons, _ = LG.forbidden_lever_reasons(LG.PROFILES[name], a)
        assert any("--r9-progress-head" in r for r in reasons), (name, reasons)


def test_PR_profile_required_values_are_enforced_each_with_a_RED_arm(tmp_path):
    a = _doc()["argv"]
    assert _rules(a, tmp_path) == []                                    # the control: GREEN
    arms = {"--r9-decision": ("regime",), "--w-r9-prog": ("0.5",), "--r9-hidden": ("64",), "--r9-prog-ztac-grad": ("1.0",),
            "--steps": ("36000",), "--wsd-branch-decay": ("6000",)}
    for flag, val in arms.items():
        got = _rules(_set(a, flag, *val), tmp_path)
        assert any(flag in r for r in got), (flag, got)
    for flag in ("--r9-progress-head", "--r9-prog-joint", "--r9-prog-scalar-only"):                 # a required switch dropped
        got = _rules(_drop(a, flag), tmp_path)
        assert any(flag in r and "requires" in r for r in got), (flag, got)
    for flag in ("--r9-decision", "--w-r9-prog", "--r9-hidden", "--r9-prog-ztac-grad"):             # a required value dropped (default is NOT enough: the argv must name it)
        got = _rules(_drop(a, flag), tmp_path)
        assert any(flag in r and "REQUIRED" in r for r in got), (flag, got)


# =========================================================================== #
# reachability: the attach needle and G-LIVE                                  #
# =========================================================================== #
def test_PR_lever_attach_needle_is_in_the_trainer_and_the_deletion_goes_red():
    src = (ROOT / "scripts" / "refc_v3_train.py").read_bytes().decode("utf-8")
    prof, a = LG.PROFILES[PR], _doc()["argv"]
    assert LG.lever_attach_reasons(prof, a, src)[0] == []
    mut = src.replace("\r\n", "\n").replace(PRT._HOP, "")
    assert mut != src.replace("\r\n", "\n")
    assert LG.lever_attach_reasons(prof, a, mut)[0]                     # the hop's `elif cfg.refcv9.joint:` line is gone: DECLARED and never BUILT
    assert LG.lever_attach_reasons(LG.PROFILES["refcv9-full-d1"], a, mut)[0] == []      # the needle is this profile's own


def test_G_LIVE_weight_rule_is_live_for_the_joint_head_and_not_without_it():
    pred, keys = LG.LIVE_WEIGHT_RULES["w_r9_prog"][0], LG.LIVE_WEIGHT_RULES["w_r9_prog"][1]
    ns = lambda **k: SimpleNamespace(**{"r9_progress_head": True, "r9_calib_stage": False, "r9_prog_joint": False, "w_r9_prog": 1.0, **k})      # noqa: E731
    assert keys == ("r9_l_prog",)
    assert pred(ns(r9_prog_joint=True)) and pred(ns(r9_calib_stage=True))        # joint (new) and calibration (as before)
    assert not pred(ns()) and not pred(ns(r9_prog_joint=True, w_r9_prog=0.0)) and not pred(ns(r9_prog_joint=True, r9_progress_head=False))


def _live(steps_vals, groups, steps=2):
    """judge_live on a hand-built record: `groups` = {group: nz_params}; `steps_vals` = the r9_l_prog value per step (None = key absent). Returns the reasons that concern the PR head."""
    recs = {}
    for g, nz in groups.items():
        recs[g + ".weight"] = {"numel": 8, "steps": steps, "nz_steps": nz, "nonfinite": False, "requires_grad": True}
    st = [{"keys": ["loss", "traj", "cls"] + ([] if v is None else ["r9_l_prog"]), "nonfinite": ([] if (v is None or math.isfinite(v)) else ["r9_l_prog"]),
           "vals": {"loss": 1.0 + i}} for i, v in enumerate(steps_vals)]
    terms = [{"id": "w_r9_prog", "keys": ["r9_l_prog"], "min_frac": 1.0, "why": "refcv9 R9-PF progress L1"}]
    reasons, _ = LG.judge_live(terms, [], st, expect_steps=steps, summary=None, train_rows=[], grads=LG.grad_table(recs, {}), prior=None, exit_msg=None,
                               required_group_tokens=LG.PROFILES[PR]["live_required_group_tokens"])
    return [r for r in reasons if "r9_prog" in r or "r9_l_prog" in r]


def test_G_LIVE_judge_pins_the_PR_head_loss_finite_and_its_group_gradient_nonzero():
    live = {"r9_prog.profile": 1, "r9_prog.body.0": 1, "core.decoder.head": 1}
    assert _live([0.4, 0.3], live) == []                                                                   # control: GREEN
    assert any("ABSENT" in r for r in _live([None, None], live))                                         # the term never computed
    assert any("non-finite" in r for r in _live([0.4, float("nan")], live))                                # a non-finite loss
    dead = dict(live, **{"r9_prog.profile": 0})
    assert any("ZERO gradient" in r and "r9_prog.profile" in r for r in _live([0.4, 0.3], dead))           # the loss logged but dropped: the head's group reads zero
    assert any("never built into the optimiser" in r for r in _live([0.4, 0.3], {"core.decoder.head": 1}))   # the head absent from the optimiser
    # inert on a profile without the key: the same dead record raises no PR-token reason of its own
    r0, _ = LG.judge_live([], [], [], expect_steps=0, summary=None, train_rows=[], grads=LG.grad_table({"core.decoder.head.weight": {"numel": 1, "steps": 1, "nz_steps": 1, "nonfinite": False, "requires_grad": True}}, {}),
                          prior=None, exit_msg=None)
    assert not any("never built into the optimiser" in r for r in r0)


@pytest.fixture(scope="module")
def T():
    return R.trainer()


def _grads_from_trainer(Tm, argv):
    """The trainer's OWN path: build -> compute_losses_v3 -> backward of its total; one record per trainable parameter (nz_steps = 1 iff its gradient is non-zero)."""
    args, cfg, m, batch = PRT._real(Tm, argv)
    losses = Tm.compute_losses_v3(m, batch, "cpu", mode="diffusion")
    assert "r9_l_prog" in losses and math.isfinite(float(losses["r9_l_prog"]))                              # the term is computed either way (the hop only decides whether it reaches backward)
    losses["loss"].backward()
    recs = {}
    for n, p in m.named_parameters():
        if p.requires_grad:
            recs[n] = {"numel": p.numel(), "steps": 1, "nz_steps": int(p.grad is not None and float(p.grad.abs().sum()) > 0.0), "nonfinite": False, "requires_grad": True}
    return LG.grad_table(recs, {})


def test_G_LIVE_REGRESSION_ARM_the_B2b_hop_deleted_FAILS_the_gate_and_the_real_trainer_PASSES(T):
    toks = LG.PROFILES[PR]["live_required_group_tokens"]

    def verdict(Tm):
        gt = _grads_from_trainer(Tm, PRT.PRS)
        reasons, det = LG.judge_live([], [], [], expect_steps=0, summary=None, train_rows=[], grads=gt, prior=None, exit_msg=None, required_group_tokens=toks)
        return [r for r in reasons if "r9_prog" in r], det
    green, det = verdict(T)
    assert green == [] and det["required_group_tokens"]["r9_prog"]["n_groups"] >= 1 and det["required_group_tokens"]["r9_prog"]["dead"] == [], (green, det)      # control: the real trainer reads GREEN
    red, det2 = verdict(PRT._mutant_trainer())
    assert red and det2["required_group_tokens"]["r9_prog"]["dead"], red                                     # the hop deleted: every r9_prog group reads ZERO -> the gate FAILS
    assert any("ZERO gradient" in r for r in red)
