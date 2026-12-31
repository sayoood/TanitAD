"""code/r10_reach_selfix.py: the per-mode checks (refusal ZZREFUSE_eval_rank_not_<mode> on the pod) and code/diag_progress_selfix.py (the post-roll control `switch_reached_the_roll`).
The scorer module is the PATCHED stack of the export; the model is a stand-in whose module carries the real `e9_rank` and `_r10s` (the way RefCV3Model's module does). Every sub-check has a RED arm;
with the env UNSET (or the OTHER mode) the check must refuse (deliberate regression); a scorer with the veto line / the EP replacement deleted must fail its functional check."""
import json
import os
import re
import sys
import types

import numpy as np
import pytest

import diag_progress_selfix as D
import r10_reach_selfix as RS
import r10_selfix_read as SX
from conftest import EXP

torch = pytest.importorskip("torch")
needs_stack = pytest.mark.skipif(not (EXP and os.path.isfile(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_scorer.py"))), reason="export stack not found (R10_EXPORT)")
ENV = "TANITAD_R10_EVAL_RANK"
MODES = ("veto", "ep_geom")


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
@pytest.mark.parametrize("mode", MODES)
def test_GREEN_the_mode_env_the_selfix_tree_and_eval_mode_pass_every_check(monkeypatch, mode):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, mode)
    quote = {"value_m": SC.EP_GEOM_FLOOR_M, "where": "navsim/pdm_scorer.py:33"}
    cs = RS.check_eval_rank(mode, _model(RV3), EXP, loader_stamp={"eval_rank": mode}, quote=quote)
    assert all(_by(cs).values()), cs
    want = {f"env_is_{mode}", "model_eval", "scorer_is_selfix_tree", f"stamp_says_{mode}", f"ranks_by_{mode}"} | ({"floor_matches_quote"} if mode == "ep_geom" else set())
    assert set(_by(cs)) == want and RS._verdict(cs) == "PASS"


@needs_stack
@pytest.mark.parametrize("mode", MODES)
def test_RED_env_unset_or_the_other_mode_or_blended_the_check_REFUSES(monkeypatch, mode):
    RV3, SC = _mods()
    cs = RS.check_eval_rank(mode, _model(RV3), EXP)                         # env unset -> the default (heads) ranks
    b = _by(cs)
    assert RS._verdict(cs) == "FAIL" and not b[f"env_is_{mode}"] and not b[f"ranks_by_{mode}"], cs
    for val in ("heads", "blended", "Veto", "", ("ep_geom" if mode == "veto" else "veto")):
        monkeypatch.setenv(ENV, val)
        cs = RS.check_eval_rank(mode, _model(RV3), EXP)
        assert RS._verdict(cs) == "FAIL" and not _by(cs)[f"env_is_{mode}"], (val, cs)


@needs_stack
@pytest.mark.parametrize("mode", MODES)
def test_RED_each_mutation_turns_its_check_red(monkeypatch, mode):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, mode)
    assert not _by(RS.check_eval_rank(mode, _model(RV3, training=True), EXP))["model_eval"]
    assert not _by(RS.check_eval_rank(mode, _model(RV3), "C:/some/other/tree"))["scorer_is_selfix_tree"]
    assert not _by(RS.check_eval_rank(mode, _model(RV3), EXP, loader_stamp={"eval_rank": "heads"}))[f"stamp_says_{mode}"]
    assert not _by(RS.check_eval_rank(mode, _model(RV3), EXP, loader_stamp=None))[f"stamp_says_{mode}"]


@needs_stack
@pytest.mark.parametrize("mode,deleted", [("veto", "the veto line"), ("ep_geom", "the EP replacement")])
def test_RED_a_scorer_with_the_lever_line_deleted_fails_the_functional_check(monkeypatch, mode, deleted):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, mode)

    class Broken:                                             # the scorer with ONE line deleted: its `veto` returns blended unvetoed / its `ep_geom` keeps the EP HEAD's sigmoid
        __file__ = os.path.join(EXP, "stack", "tanitad", "refs", "x.py")
        EVAL_RANK_ENV = ENV
        EVAL_RANKS = SC.EVAL_RANKS
        VETO_P = 0.5
        EP_GEOM_FLOOR_M = SC.EP_GEOM_FLOOR_M
        selection_score = staticmethod(SC.selection_score)
        eval_rank_mode = staticmethod(lambda: mode)

        @staticmethod
        def selection_override(out, blended, training):
            sc = SC.selection_score(out["r10_term_logits"])
            out["r10_sel_score"] = sc
            return blended if mode == "veto" else sc            # veto: the veto is never applied; ep_geom: EP stays the head's sigmoid (that is `heads`)

    cs = RS.check_eval_rank(mode, _model(RV3), EXP, scorer=Broken, model_mod=RV3)
    assert not _by(cs)[f"ranks_by_{mode}"], (deleted, cs)


@needs_stack
@pytest.mark.parametrize("mode", MODES)
def test_RED_an_unpatched_arm_tree_scorer_has_no_modes_at_all(monkeypatch, mode):
    RV3, SC = _mods()

    class Unpatched:                                          # the ARM tree's own scorer: no switch
        __file__ = os.path.join(EXP, "stack", "tanitad", "refs", "x.py")
        selection_score = staticmethod(SC.selection_score)

        @staticmethod
        def selection_override(out, blended, training):
            return SC.selection_score(out["r10_term_logits"])
    monkeypatch.setenv(ENV, mode)
    b = _by(RS.check_eval_rank(mode, _model(RV3), EXP, scorer=Unpatched, model_mod=RV3))
    assert not b[f"env_is_{mode}"] and not b["scorer_is_selfix_tree"] and not b[f"ranks_by_{mode}"]


@needs_stack
def test_RED_a_scorer_without_the_attr_only_modes_does_not_pass_as_selfix(monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "veto")

    class AttrOnly:                                           # the ATTRIBUTION tree's scorer: EVAL_RANKS = (heads, blended)
        __file__ = os.path.join(EXP, "stack", "tanitad", "refs", "x.py")
        EVAL_RANK_ENV = ENV
        EVAL_RANKS = ("heads", "blended")
        selection_score = staticmethod(SC.selection_score)
        eval_rank_mode = staticmethod(lambda: "blended")
        selection_override = staticmethod(SC.selection_override)
    b = _by(RS.check_eval_rank("veto", _model(RV3), EXP, scorer=AttrOnly, model_mod=RV3))
    assert not b["scorer_is_selfix_tree"] and not b["env_is_veto"]


@needs_stack
def test_P_floor_must_match_the_pod_quote(monkeypatch):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, "ep_geom")
    assert _by(RS.check_eval_rank("ep_geom", _model(RV3), EXP, quote={"value_m": SC.EP_GEOM_FLOOR_M}))["floor_matches_quote"]
    assert not _by(RS.check_eval_rank("ep_geom", _model(RV3), EXP, quote={"value_m": SC.EP_GEOM_FLOOR_M + 1.0}))["floor_matches_quote"]
    assert not _by(RS.check_eval_rank("ep_geom", _model(RV3), EXP, quote={}))["floor_matches_quote"]
    assert "floor_matches_quote" not in _by(RS.check_eval_rank("ep_geom", _model(RV3), EXP))          # no quote file passed: the check is absent here, the pod refuses on the quote itself


@needs_stack
@pytest.mark.parametrize("mode", MODES)
def test_the_functional_batch_has_disagreeing_picks_or_the_check_refuses(monkeypatch, mode):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, mode)
    c = RS._functional(mode, SC, RV3, n_cand=52)
    assert c["ok"] and "rows where the choice differs from blended's=" in c["detail"] and not c["detail"].endswith("blended's=0")
    assert not RS._functional(mode, SC, RV3, n_cand=52, max_seeds=0)["ok"]       # no batch on which the picks disagree can be found -> the check cannot pass vacuously


@needs_stack
@pytest.mark.parametrize("mode", MODES)
def test_cli_writes_two_verdict_files_and_the_arm_checks_run_with_the_env_removed(tmp_path, monkeypatch, mode):
    RV3, SC = _mods()
    monkeypatch.setenv(ENV, mode)
    seen = {}

    def fake_eval(arm, model, cfg_json, tree, **kw):
        seen["env_during_arm_checks"] = os.environ.get(ENV)
        return [RS.chk("stub_arm_check", True, "stub")]
    monkeypatch.setattr(RS.RR, "evaluate", fake_eval)
    m = _model(RV3)
    fake = types.SimpleNamespace(load_refcv8=lambda ck, cfg, dev, prec: (m, None, None, {"r10_scorer": {"eval_rank": SC.eval_rank_mode()}}, None))
    monkeypatch.setitem(sys.modules, "refcv8_bridge", fake)
    cfgp = tmp_path / "config.json"
    cfgp.write_text("{}", encoding="utf-8")
    q = tmp_path / "pt.json"
    q.write_text(json.dumps({"value_m": SC.EP_GEOM_FLOOR_M, "where": "x:1", "match": True}), encoding="utf-8")
    out, outs = tmp_path / "r10_reach.json", tmp_path / "r10_reach_selfix.json"
    args = ["--mode", mode, "--pkg-code", str(tmp_path), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", EXP, "--out", str(out), "--out-selfix", str(outs), "--navsim-threshold-json", str(q)]
    rc = RS.main(args)
    a, b = json.loads(out.read_text()), json.loads(outs.read_text())
    assert rc == 0 and a["verdict"] == "PASS" and b["verdict"] == "PASS" and b["mode"] == mode and seen["env_during_arm_checks"] is None
    assert os.environ[ENV] == mode                                                           # restored
    assert re.search(r'"verdict": "PASS"', outs.read_text())                                # the pod greps exactly this
    # RED: the driver forgot the env -> the selfix file is a FAIL, the arm-read checks are untouched
    monkeypatch.delenv(ENV)
    rc = RS.main(args)
    a, b = json.loads(out.read_text()), json.loads(outs.read_text())
    assert rc == 3 and a["verdict"] == "PASS" and b["verdict"] == "FAIL" and not _by(b["checks"])[f"env_is_{mode}"]
    assert not re.search(r'"verdict": *"PASS"', outs.read_text())


def test_a_build_that_raises_fails_both_files(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise SystemExit("Unexpected key(s) in state_dict: core.decoder.r10_scr.mlp.0.weight")
    monkeypatch.setitem(sys.modules, "refcv8_bridge", types.SimpleNamespace(load_refcv8=boom))
    cfgp = tmp_path / "config.json"
    cfgp.write_text("{}", encoding="utf-8")
    rc = RS.main(["--mode", "veto", "--pkg-code", str(tmp_path), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", "T", "--out", str(tmp_path / "a.json"), "--out-selfix", str(tmp_path / "b.json")])
    assert rc == 3 and json.loads((tmp_path / "a.json").read_text())["verdict"] == "FAIL" and json.loads((tmp_path / "b.json").read_text())["verdict"] == "FAIL"


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# switch_reached_the_roll (card sec. 4 (2)): the arm's seam differs from the attr seam on >= 1 token at each seed
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _seam(poses):
    return {"token": np.array([f"t{i:04d}" for i in range(len(poses))]), "poses": poses.astype(np.float32)}


def _poses(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.uniform(0.0, 3.0, size=(n, 8, 3)), axis=1)


def test_identical_seams_read_zero_and_the_control_fails():
    p = _poses()
    d = D.summarise(_seam(p), _seam(p.copy()), _seam(p * 1.1))
    assert d["reach_roll"]["n_tokens_x_ne_attr_gt_1e-3"] == 0 and SX.control_roll(d, d)["pass"] is False


def test_one_changed_token_is_enough_at_each_seed_and_a_missing_seed_fails():
    p = _poses()
    q = p.copy()
    q[:1] += 0.5                                    # ONE token moves
    d = D.summarise(_seam(q), _seam(p), _seam(p))
    assert d["reach_roll"]["n_tokens_x_ne_attr_gt_1e-3"] == 1 and SX.control_roll(d, d)["pass"] is True
    assert SX.control_roll(d, None)["pass"] is False and SX.control_roll(None, d)["pass"] is False
    z = D.summarise(_seam(p), _seam(p), _seam(p))
    assert SX.control_roll(d, z)["pass"] is False                                # the roll reached at s0 but not at s1: refused


def test_sub_threshold_differences_do_not_count():
    p = _poses()
    q = p.copy()
    q[:50] += 5e-4                                  # under the 1e-3 m line
    d = D.summarise(_seam(q), _seam(p), _seam(p))
    assert d["reach_roll"]["n_tokens_x_ne_attr_gt_1e-3"] == 0


def test_the_plan_length_summary_is_the_attr_measure():
    p = _poses()
    long_ = p.copy()
    long_[:, :, 0] *= 1.2
    d = D.summarise(_seam(long_), _seam(p), _seam(p))
    assert d["paired"]["x_minus_attr"]["path_len_delta_mean_m"] > 0 and d["x"]["path_len_mean_m"] > d["attr"]["path_len_mean_m"]
