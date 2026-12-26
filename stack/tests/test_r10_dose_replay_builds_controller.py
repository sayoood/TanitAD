"""R10 dose (``--r10-dose-terms``): the EVAL LOADER's replay builds the controller the argv declares, as train() does.

WHY (MEASURED on Thor 2026-12-10, R10-WPS launch gate at 7f637476, ``nt/gate_7f637476e557_nt-r10wps-s0/evidence/G-EVAL.json``): G-EVAL refused with

    [refcv7_loader] G-DVB: the REPLAYED build is not what argv declares (1 mismatch(es)):
      - --r10-dose-terms: declared ('r10_wps',) but BUILT None (read from model._r10_dose_ctl) -- the controller declared in argv was never built (the 11,286-parameter defect class)

``train()`` builds it with ``_r10d.controller_for(args, TRAJ_WEIGHT)`` (``refc_v3_train.py``) and attaches it as ``model._r10_dose_ctl``; the loader replayed the K2DC
and R10-BEV controllers but not this one. This file mirrors the eval-loader half of ``test_k2dc_replay_builds_controller.py``:

* ON: the loader build is G-DVB clean, ``rec["r10_dose_ctl"]["built"]`` is True, its terms equal the argv's, the controller equals ``controller_for`` field for field;
* OFF: nothing attached, no record key;
* RED (mutation): a COPY of the loader without the new block refuses the ON argv with exactly one G-DVB line naming ``--r10-dose-terms`` (OFF is the control).

RIG: the term pair ``agent,box3d`` -- both are already built by the loader rig's argv (``--w-agent 1.0``, ``--w-box3d 1.0``), so the controller needs no label store
(``r10_wps`` would need ``--r10-wps`` and its labels; the replay path under test, ``controller_for`` -> ``MODEL_ATTR``, is term-independent).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
REPO = STACK.parent
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG                                           # noqa: E402
import test_refcv7_eval_loader as EL                               # noqa: E402  (its rig BUILDERS only -- not its fixtures)

TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"
DOSE_FLAGS = ["--r10-dose-terms", "agent,box3d", "--r10-dose-every", "10", "--log-every", "5"]
LDR_LINES = ("    _rdose = tr._r10d.controller_for(args, tr.TRAJ_WEIGHT)\n"
             "    if _rdose is not None:\n"
             "        setattr(model, tr._r10d.MODEL_ATTR, _rdose)\n"
             "        rec[\"r10_dose_ctl\"] = {\"built\": True, \"terms\": list(_rdose.specs), "
             "\"ckpt_carries_state\": tr._r10d.STATE_KEY in rec[\"state_dict\"][\"ckpt_keys\"]}\n")


def _copy_without(src_path: Path, lines: str, tmp_path: Path, name: str):
    raw = src_path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert raw.count(lines) == 1, f"{src_path.name}: the fix's lines x{raw.count(lines)}"
    p = tmp_path / f"{name}.py"
    p.write_text(raw.replace(lines, ""), encoding="utf-8", newline="\n")
    return p



@pytest.fixture(scope="module")
def T_ref():
    return EL._load_module("refc_v3_train_r10dose_loader_ref", TRAINER_PATH)


def _loader_arm(T, d: Path, extra: list[str], with_state: bool):
    EL._synth_inputs(d)
    argv = EL._argv(d) + list(extra)
    cap = LG.run_trainer_until(T, LG.set_flag(argv, "--trunk-compile", None), "model")
    mt, at = cap["model"], cap["args"]
    ck = d / "ckpt.pt"
    state = {"model": mt.state_dict(), "step": 0}
    ctl = T._r10d.controller_for(at, T.TRAJ_WEIGHT)
    if with_state and ctl is not None:
        state.update(T._r10d.ckpt_extra(types.SimpleNamespace(**{T._r10d.MODEL_ATTR: ctl})))   # what train()'s checkpoint writers add
    torch.save(state, ck)
    from test_refcv7_loader_aux_stamp import trainer_map_stamp, trainer_perception_stamp
    cfg = EL._record(T, argv, refcv6_perception=trainer_perception_stamp(T, mt, at), map_hires=trainer_map_stamp(mt, at))
    return types.SimpleNamespace(ck=ck, config=cfg, argv=argv, args=at)


@pytest.fixture(scope="module")
def loader_arms(T_ref, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        for k in ("REFCV7_REPO", "REFCV7_KIT", "REFCV7_REMAP_OVERRIDES", "REFCV6_REMAP_OVERRIDES"):
            mp.delenv(k, raising=False)
        mp.setenv("REFCV6_REPO", str(REPO))
        yield {"c0": _loader_arm(T_ref, tmp_path_factory.mktemp("r10d_ldr_c0"), [], False),
               "r10d": _loader_arm(T_ref, tmp_path_factory.mktemp("r10d_ldr_on"), DOSE_FLAGS, True)}


def _build(L, arm):
    return L.build_model(arm.config, str(arm.ck), device="cpu", strict=True, remap={})


def test_the_loader_builds_the_R10_dose_controller_the_argv_declares(loader_arms, T_ref, monkeypatch):
    monkeypatch.setenv("REFCV6_REPO", str(REPO))
    L = EL._load_module("refcv7_loader_r10dose_under_test", EL.LOADER_PATH)
    arm = loader_arms["r10d"]
    want = T_ref._r10d.controller_for(arm.args, T_ref.TRAJ_WEIGHT)
    assert want is not None and tuple(want.specs) == ("agent", "box3d")
    m, _c, _a, rec = _build(L, arm)
    assert rec["declared_vs_built"]["mismatches"] == []                                 # G-DVB clean
    assert rec["r10_dose_ctl"]["built"] is True
    assert rec["r10_dose_ctl"]["terms"] == list(want.specs) == ["agent", "box3d"]
    assert rec["r10_dose_ctl"]["ckpt_carries_state"] is True
    got = getattr(m, T_ref._r10d.MODEL_ATTR)
    assert tuple(got.specs) == tuple(want.specs) and got.every == want.every == 10
    assert got.damping == want.damping and dict(got.weights) == dict(want.weights)
    for t in want.specs:
        assert got.specs[t] == want.specs[t], t                                         # the TermSpec dataclass: every field


def test_OFF_the_loader_attaches_and_records_nothing(loader_arms, T_ref, monkeypatch):
    monkeypatch.setenv("REFCV6_REPO", str(REPO))
    L = EL._load_module("refcv7_loader_r10dose_off_under_test", EL.LOADER_PATH)
    m, _c, _a, rec = _build(L, loader_arms["c0"])
    assert rec["declared_vs_built"]["mismatches"] == []
    assert "r10_dose_ctl" not in rec and not hasattr(m, T_ref._r10d.MODEL_ATTR) and not hasattr(m, "_r10_dose_ctl")


def test_RED_without_the_new_block_the_loader_refuses_the_R10_dose_argv_naming_the_flag(loader_arms, tmp_path, monkeypatch):
    monkeypatch.setenv("REFCV6_REPO", str(REPO))
    L0 = EL._load_module("refcv7_loader_r10dose_red", _copy_without(EL.LOADER_PATH, LDR_LINES, tmp_path, "refcv7_loader_r10dose_red"))
    with pytest.raises(SystemExit) as e:
        _build(L0, loader_arms["r10d"])
    lines = str(e.value).splitlines()
    assert "G-DVB: the REPLAYED build is not what argv declares (1 mismatch(es))" in lines[0]
    assert len(lines) == 2 and lines[1].startswith("  - --r10-dose-terms: declared ('agent', 'box3d') but BUILT None (read from model._r10_dose_ctl)")
    m, _c, _a, rec = _build(L0, loader_arms["c0"])                                       # control: OFF is unaffected by the missing lines
    assert rec["declared_vs_built"]["mismatches"] == []
