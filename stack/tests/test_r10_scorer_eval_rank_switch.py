"""R10-SCR attribution read: the EVAL-ONLY rank-key switch `TANITAD_R10_EVAL_RANK` (heads | blended) -- reachability and controls.

The switch exists to read the SAME R10-SCR checkpoint with A1X-C's rank key (`blended`) at eval, so a selector effect can be told
from a decoder effect. Every claim carries its control: the default must change NOTHING, the two keys must DISAGREE on the batch
used (else the test proves nothing), the training forward must be bit-identical in every env state, a bad value must raise, and a
copy of the module with the `blended` branch deleted must FAIL the `blended` check (the deleted-line mutation).
"""
from __future__ import annotations

import copy
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
_HERE = Path(__file__).resolve().parent
STACK = _HERE.parent
for _p in (str(_HERE), str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _refcv8_rig as R  # noqa: E402
from tanitad.refs import refc_v3 as RV3  # noqa: E402
from tanitad.refs import refcv10_labeller as LAB  # noqa: E402
from tanitad.refs import refcv10_scorer as S  # noqa: E402

A2 = dict(n_alloc=32, alloc_top_k=4, alloc_min_each=2, alloc_emit=True, emit_start=1000, lat_prior_dropout=0.3,
          cond_dropout=0.15, w_cons=0.05, w_sat=0.1, w_alloc_l1=1.0, w_listwise=0.0, w_subscore=0.5,
          speed_input="label", v9_cons=True, w_v9_cons=0.05)
ARGS_ON = dict(online_pdm_scorer=True, w_r10_scorer=1.0, r10_scorer_hidden=32, r10_label_backend="synthetic", seed=0, refcv8=True)
ENV = S.EVAL_RANK_ENV
B = 5


def _model(attach: bool, seed: int = 0):
    T = R.trainer()
    cfg, m = R.build(T, True, seed=seed, vmax=True, **A2)
    m.core.decoder.r8_emit_live = True
    if attach:
        S.attach(m, Namespace(**ARGS_ON))
    return cfg, m


def _fwd(cfg, m, train: bool, seed: int = 7):
    bt = R.batch(cfg, b=B)
    return R.forward(cfg, m, bt, seed=seed, train=train, v_max_ms=torch.full((B,), 27.8), v_max_valid=torch.ones(B))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(LAB.MUTATE_ENV, raising=False)


@pytest.fixture()
def rig():                       # FRESH models per test: a training forward moves BatchNorm running stats (eval would drift)
    return _model(True), _model(False)


def _eval(cfg, m, monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, mode)
    return _fwd(cfg, m, False)


# =========================================================================== #
# (a) the default is today's behaviour                                          #
# =========================================================================== #
def test_default_env_unset_is_heads_and_bit_identical_to_the_explicit_heads_mode(rig, monkeypatch):
    (cfg, m), _ = rig
    assert S.eval_rank_mode() == "heads"
    d = _eval(cfg, m, monkeypatch, None)
    h = _eval(cfg, m, monkeypatch, "heads")
    # the rank key IS the heads' aggregate in eval (the pre-switch behaviour, pinned by test_r10_scorer.py::test_EVAL_pick_...)
    assert torch.equal(d["sel_score_v3"], d["r10_sel_score"].to(d["sel_score_v3"].dtype))
    for k in ("sel_score_v3", "sel_idx", "traj", "r10_sel_score", "r10_term_logits"):
        assert torch.equal(d[k], h[k]), k
    assert int(d["r10_eval_rank"]) == 0 and int(h["r10_eval_rank"]) == 0


def test_unit_default_returns_the_heads_score_and_blended_returns_the_same_object(monkeypatch):
    lg = torch.randn(4, 9, 5)
    blended = torch.randn(4, 9)
    out = {"r10_term_logits": lg}
    monkeypatch.delenv(ENV, raising=False)
    r = S.selection_override(out, blended, False)
    assert torch.equal(r, S.selection_score(lg).to(blended.dtype)) and r is not blended
    out = {"r10_term_logits": lg}
    monkeypatch.setenv(ENV, "blended")
    r = S.selection_override(out, blended, False)
    assert r is blended                                                              # the SAME object, unchanged
    assert torch.equal(out["r10_sel_score"], S.selection_score(lg)) and int(out["r10_eval_rank"]) == 1   # still exported


# =========================================================================== #
# (b) blended reproduces A1X-C's pick, on a batch where the two keys DISAGREE   #
# =========================================================================== #
def _check_blended(cfg, m_on, m_off, monkeypatch):
    """The `blended` check, factored out so the MUTATION test can run it against a broken module."""
    heads = _eval(cfg, m_on, monkeypatch, "heads")
    blend = _eval(cfg, m_on, monkeypatch, "blended")
    ref = _fwd(cfg, m_off, False)                                                    # A1X-C: same weights, no heads
    dis = (heads["sel_idx"] != ref["sel_idx"])
    assert bool(dis.any()), "the two rank keys do not disagree on this batch: the test would prove nothing"
    assert torch.equal(blend["sel_idx"], ref["sel_idx"]), "blended mode did not reproduce A1X-C's argmax"
    assert torch.equal(blend["sel_score_v3"], ref["sel_score_v3"]), "blended mode did not return A1X-C's `blended` values"
    assert torch.equal(blend["traj"], ref["traj"])
    assert "r10_sel_score" in blend and torch.equal(blend["r10_sel_score"], heads["r10_sel_score"])   # exported in both modes
    assert int(blend["r10_eval_rank"]) == 1
    return int(dis.sum())


def test_blended_in_eval_equals_A1XC_pick_where_the_keys_disagree(rig, monkeypatch):
    (cfg, m_on), (_c, m_off) = rig
    n = _check_blended(cfg, m_on, m_off, monkeypatch)
    assert n >= 1


# =========================================================================== #
# (c) training is untouched in all three env states                             #
# =========================================================================== #
def test_training_forward_bit_identical_in_every_env_state(rig, monkeypatch):
    (cfg, m_on), (_c, m_off) = rig
    outs = {}
    for mode in (None, "heads", "blended"):
        if mode is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, mode)
        outs[mode] = _fwd(cfg, copy.deepcopy(m_on), True)             # a fresh copy per state: a training forward mutates buffers
    base = outs[None]
    for mode in ("heads", "blended"):
        assert set(outs[mode]) == set(base), mode
        for k, v in base.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, outs[mode][k]), (mode, k)
    assert "r10_eval_rank" not in base                                               # the stamp is eval-only
    monkeypatch.delenv(ENV, raising=False)
    ref = _fwd(cfg, copy.deepcopy(m_off), True)
    for k in ("sel_score_v3", "anchor_traj", "traj", "sel_idx"):
        assert torch.equal(ref[k], base[k]), k                                       # and equal to A1X-C's training forward


# =========================================================================== #
# (d) a bad value raises                                                        #
# =========================================================================== #
@pytest.mark.parametrize("bad", ["Heads", "BLENDED", "", "a1xc", "heads ", "0"])
def test_a_bad_value_raises_everywhere(bad, monkeypatch):
    monkeypatch.setenv(ENV, bad)
    with pytest.raises(ValueError, match="no silent fallback"):
        S.eval_rank_mode()
    out = {"r10_term_logits": torch.randn(2, 3, 5)}
    for training in (False, True):
        with pytest.raises(ValueError, match="no silent fallback"):
            S.selection_override(out, torch.randn(2, 3), training)
    with pytest.raises(ValueError, match="no silent fallback"):                    # even with no heads built (A1X-C)
        S.selection_override({}, torch.randn(2, 3), False)


def test_the_stamp_carries_the_mode(rig, monkeypatch):
    (cfg, m_on), _ = rig
    a = Namespace(**ARGS_ON)
    assert S.declared_stamp(m_on, a)["eval_rank"] == "heads"
    monkeypatch.setenv(ENV, "blended")
    st = S.declared_stamp(m_on, a)
    assert st["eval_rank"] == "blended" and st["eval_rank_env"] == ENV


def test_no_heads_A1XC_is_the_identity_in_every_mode(monkeypatch):
    blended = torch.randn(2, 5)
    for mode in (None, "heads", "blended"):
        if mode is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, mode)
        out = {}
        assert S.selection_override(out, blended, False) is blended and not out


# =========================================================================== #
# (e) MUTATION: the module with the `blended` branch deleted must FAIL (b)      #
# =========================================================================== #
def _mutated_module() -> types.ModuleType:
    src = Path(S.__file__).read_text(encoding="utf-8")
    needle = '    if mode == "blended":\n        return blended\n'
    src_n = src.replace("\r\n", "\n")
    assert src_n.count(needle) == 1, "the `blended` branch is not where the mutation expects it"
    src_n = src_n.replace(needle, "").replace("\n_register_dvb()\n", "\n")          # no second G-DVB registration
    mod = types.ModuleType("refcv10_scorer_mutant")
    mod.__file__ = "<mutant>"
    sys.modules[mod.__name__] = mod                                                # @dataclass resolves annotations via sys.modules
    exec(compile(src_n, "<refcv10_scorer_mutant>", "exec"), mod.__dict__)
    return mod


def test_MUTATION_deleting_the_blended_branch_fails_the_blended_check(rig, monkeypatch):
    (cfg, m_on), (_c, m_off) = rig
    mut = _mutated_module()
    assert mut.EVAL_RANKS == S.EVAL_RANKS                                          # a faithful copy but for the deleted branch
    monkeypatch.setattr(RV3._r10s, "selection_override", mut.selection_override)
    with pytest.raises(AssertionError, match="did not reproduce A1X-C"):
        _check_blended(cfg, m_on, m_off, monkeypatch)
    monkeypatch.undo()
    sys.modules.pop(mut.__name__, None)
    monkeypatch.delenv(ENV, raising=False)
    _check_blended(cfg, m_on, m_off, monkeypatch)                                  # and the real module passes the same check


def test_SOURCE_PIN_the_override_is_still_called_from_the_model_forward():
    txt = (STACK / "tanitad/refs/refc_v3.py").read_text(encoding="utf-8")
    assert "_r10s.selection_override(out, blended, self.training)" in txt
