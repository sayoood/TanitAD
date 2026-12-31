"""code/r10_reach_attr.py: the new check `eval_rank_blended` (refusal ZZREFUSE_eval_rank_not_blended on the pod). The scorer module is the PATCHED stack of the export; the model is a stand-in
whose module carries the real `e9_rank` and `_r10s` (the way RefCV3Model's module does). Every sub-check has a RED arm; with the env UNSET the check must refuse (deliberate regression)."""
import json
import os
import re
import sys
import types

import pytest

import r10_reach_attr as RA
from conftest import EXP

torch = pytest.importorskip("torch")
needs_stack = pytest.mark.skipif(not (EXP and os.path.isfile(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_scorer.py"))), reason="export stack not found (R10_EXPORT)")
ENV = "TANITAD_R10_EVAL_RANK"


def _stack():
    p = os.path.join(EXP, "stack")
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _mods():
    _stack()
    from tanitad.refs import refc_v3
    from tanitad.refs import refcv10_scorer
    return refc_v3, refcv10_scorer


class _FakeModel(torch.nn.Module):
    pass


def _model(refc_v3, training=False):
    _FakeModel.__module__ = refc_v3.__name__                 # the model class "lives in" the module that owns `_r10s` and `e9_rank`
    m = _FakeModel()
    m.train(training)
    return m


def _by(cs):
    return {c["name"]: c["ok"] for c in cs}


@needs_stack
def test_GREEN_blended_env_the_attr_tree_and_eval_mode_pass_every_check(monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "blended")
    cs = RA.check_eval_rank_blended(_model(RV3), EXP, loader_stamp={"eval_rank": "blended"})
    assert all(_by(cs).values()) and set(_by(cs)) == {"env_is_blended", "model_eval", "scorer_is_attr_tree", "stamp_says_blended", "ranks_by_blended"}, cs
    assert RA._verdict(cs) == "PASS"


@needs_stack
def test_RED_env_unset_the_check_REFUSES(monkeypatch):
    """The deliberate regression of the brief: with TANITAD_R10_EVAL_RANK unset the default (heads) ranks, and the check must FAIL on the env AND on the functional rank."""
    RV3, SC = _mods()
    cs = RA.check_eval_rank_blended(_model(RV3), EXP)
    b = _by(cs)
    assert RA._verdict(cs) == "FAIL" and not b["env_is_blended"] and not b["ranks_by_blended"], cs


@needs_stack
@pytest.mark.parametrize("val", ["heads", "Blended", ""])
def test_RED_any_other_env_value_refuses(monkeypatch, val):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, val)
    cs = RA.check_eval_rank_blended(_model(RV3), EXP)
    assert RA._verdict(cs) == "FAIL" and not _by(cs)["env_is_blended"], cs


@needs_stack
def test_RED_each_mutation_turns_its_check_red(monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "blended")
    assert not _by(RA.check_eval_rank_blended(_model(RV3, training=True), EXP))["model_eval"]
    assert not _by(RA.check_eval_rank_blended(_model(RV3), "C:/some/other/tree"))["scorer_is_attr_tree"]
    assert not _by(RA.check_eval_rank_blended(_model(RV3), EXP, loader_stamp={"eval_rank": "heads"}))["stamp_says_blended"]
    assert not _by(RA.check_eval_rank_blended(_model(RV3), EXP, loader_stamp=None))["stamp_says_blended"]

    class HeadsOnly:                                          # a selector with the `blended` branch deleted (the ARM tree's scorer, not the patched one)
        __file__ = os.path.join(EXP, "stack", "tanitad", "refs", "x.py")
        EVAL_RANK_ENV = ENV
        selection_score = staticmethod(SC.selection_score)
        eval_rank_mode = staticmethod(lambda: "blended")

        @staticmethod
        def selection_override(out, blended, training):
            sc = SC.selection_score(out["r10_term_logits"])
            out["r10_sel_score"] = sc
            return sc

    cs = RA.check_eval_rank_blended(_model(RV3), EXP, scorer=HeadsOnly, model_mod=RV3)
    assert not _by(cs)["ranks_by_blended"], cs

    class Unpatched:                                          # the ARM tree's own scorer: no switch at all
        __file__ = os.path.join(EXP, "stack", "tanitad", "refs", "x.py")
        selection_score = staticmethod(SC.selection_score)

        @staticmethod
        def selection_override(out, blended, training):
            return SC.selection_score(out["r10_term_logits"])
    cs = RA.check_eval_rank_blended(_model(RV3), EXP, scorer=Unpatched, model_mod=RV3)
    b = _by(cs)
    assert not b["env_is_blended"] and not b["scorer_is_attr_tree"] and not b["ranks_by_blended"], cs


@needs_stack
def test_the_functional_batch_has_disagreeing_keys_or_the_check_refuses(monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "blended")
    c = RA._functional(SC, RV3, n_cand=52)
    assert c["ok"] and "rows where the heads' argmax differs=" in c["detail"] and not c["detail"].endswith("differs=0")

    assert not RA._functional(SC, RV3, n_cand=52, max_seeds=0)["ok"]            # no batch on which the keys disagree can be found -> the check cannot pass vacuously


@needs_stack
def test_cli_writes_two_verdict_files_and_the_arm_checks_run_with_the_env_removed(tmp_path, monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "blended")
    seen = {}

    def fake_eval(arm, model, cfg_json, tree, **kw):
        seen["env_during_arm_checks"] = os.environ.get(ENV)
        return [RA.chk("stub_arm_check", True, "stub")]
    monkeypatch.setattr(RA.RR, "evaluate", fake_eval)
    m = _model(RV3)
    fake = types.SimpleNamespace(load_refcv8=lambda ck, cfg, dev, prec: (m, None, None, {"r10_scorer": {"eval_rank": SC.eval_rank_mode()}}, None))
    monkeypatch.setitem(sys.modules, "refcv8_bridge", fake)
    cfgp = tmp_path / "config.json"
    cfgp.write_text("{}", encoding="utf-8")
    out, outa = tmp_path / "r10_reach.json", tmp_path / "r10_reach_attr.json"
    rc = RA.main(["--pkg-code", str(tmp_path), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", EXP, "--out", str(out), "--out-attr", str(outa)])
    a, b = json.loads(out.read_text()), json.loads(outa.read_text())
    assert rc == 0 and a["verdict"] == "PASS" and b["verdict"] == "PASS" and seen["env_during_arm_checks"] is None
    assert os.environ[ENV] == "blended"                                                    # restored
    assert re.search(r'"verdict": "PASS"', outa.read_text())                              # the pod greps exactly this
    # RED: the driver forgot the env -> the attr file is a FAIL, the arm-read checks are untouched
    monkeypatch.delenv(ENV)
    rc = RA.main(["--pkg-code", str(tmp_path), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", EXP, "--out", str(out), "--out-attr", str(outa)])
    a, b = json.loads(out.read_text()), json.loads(outa.read_text())
    assert rc == 3 and a["verdict"] == "PASS" and b["verdict"] == "FAIL" and not _by(b["checks"])["env_is_blended"]
    assert not re.search(r'"verdict": *"PASS"', outa.read_text())


def test_a_build_that_raises_fails_both_files(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise SystemExit("Unexpected key(s) in state_dict: core.decoder.r10_scr.mlp.0.weight")
    monkeypatch.setitem(sys.modules, "refcv8_bridge", types.SimpleNamespace(load_refcv8=boom))
    cfgp = tmp_path / "config.json"
    cfgp.write_text("{}", encoding="utf-8")
    rc = RA.main(["--pkg-code", str(tmp_path), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", "T", "--out", str(tmp_path / "a.json"), "--out-attr", str(tmp_path / "b.json")])
    assert rc == 3 and json.loads((tmp_path / "a.json").read_text())["verdict"] == "FAIL" and json.loads((tmp_path / "b.json").read_text())["verdict"] == "FAIL"
