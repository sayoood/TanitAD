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
    for mode in (None, "heads", "blended", "veto", "ep_geom"):
        if mode is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, mode)
        outs[mode] = _fwd(cfg, copy.deepcopy(m_on), True)             # a fresh copy per state: a training forward mutates buffers
    base = outs[None]
    for mode in ("heads", "blended", "veto", "ep_geom"):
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
    for mode in (None, "heads", "blended", "veto", "ep_geom"):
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


# =========================================================================== #
# (f) SELFIX: the two new eval rank keys `veto` (G) and `ep_geom` (P)           #
#     PREREG_R10SCR_SELFIX sec. 2 + 4. Reach on the BUILT model, the G fallback, #
#     the P floor and hand-computed EP_geom, each with its deliberate-regression #
#     (RED) arm: a copy of the module with the one line deleted must FAIL.       #
# =========================================================================== #
import math  # noqa: E402

SELFIX_MODES = ("veto", "ep_geom")


def _np_path_len(fan):
    """independent path length (no torch, no r8c): sum of segment lengths from the origin over the poses. fan [N, S, 2] -> [N]."""
    out = []
    for cand in fan.tolist():
        prev, tot = (0.0, 0.0), 0.0
        for x, y in cand:
            tot += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
        out.append(tot)
    return out


def _expected_ep_geom_key(out):
    """the P key recomputed from `out` with NO call into the module under test: path length / fan max, the heads' aggregate with EP replaced."""
    fan, lg = out["anchor_traj"], out["r10_term_logits"]
    keys = []
    for b in range(fan.shape[0]):
        L = _np_path_len(fan[b])
        mx = max(L)
        ep = [1.0] * len(L) if mx < S.EP_GEOM_FLOOR_M else [x / mx for x in L]
        p = torch.sigmoid(lg[b].to(torch.float32))
        row = []
        for n in range(p.shape[0]):
            nc, dac, ttc, c = (float(p[n, i]) for i in (0, 1, 2, 3))
            agg = nc * dac * (5.0 * ttc + 5.0 * ep[n] + 2.0 * c) / 12.0
            row.append(math.log(agg + S.LOG_EPS))
        keys.append(row)
    return torch.tensor(keys, dtype=torch.float32)


def _survivors(out, key):
    """e9_rank's survivor set for a key (the real function the forward calls)."""
    rank, _ = RV3.e9_rank(key, out)
    return torch.isfinite(rank)


def _check_veto(cfg, m_on, monkeypatch):
    """The `veto` reach check on the BUILT model (factored out so the MUTATION tests can run it against a broken module)."""
    blend = _eval(cfg, m_on, monkeypatch, "blended")
    veto = _eval(cfg, m_on, monkeypatch, "veto")
    assert int(veto["r10_eval_rank"]) == EVAL_IDX["veto"]
    bl, lg = blend["sel_score_v3"], veto["r10_term_logits"]
    ok = torch.sigmoid(lg.to(torch.float32))[..., :2].ge(0.5).all(-1)
    surv = _survivors(veto, bl)
    keep = surv & ok
    row_ok = keep.any(1)
    exp = torch.where(row_ok, bl.masked_fill(~keep, float("-inf")).argmax(1), bl.masked_fill(~surv, float("-inf")).argmax(1))
    dis = (veto["sel_idx"] != blend["sel_idx"])
    assert bool(dis.any()), "veto and blended pick the same candidate on every row of this batch: the test would prove nothing"
    assert bool((~ok).any()), "no candidate was vetoed on this batch: the test would prove nothing"
    assert torch.equal(veto["sel_idx"], exp), "veto mode did not choose argmax of `blended` over survivors & veto-pass"
    chosen_ok = ok.gather(1, veto["sel_idx"][:, None])[:, 0]
    assert bool((chosen_ok | ~row_ok).all()), "veto mode chose a vetoed candidate on a row that had a survivor"
    assert torch.equal(veto["r10_sel_score"], blend["r10_sel_score"])             # still exported
    return int(dis.sum())


def _check_ep_geom(cfg, m_on, monkeypatch):
    blend = _eval(cfg, m_on, monkeypatch, "blended")
    pm = _eval(cfg, m_on, monkeypatch, "ep_geom")
    assert int(pm["r10_eval_rank"]) == EVAL_IDX["ep_geom"]
    key = _expected_ep_geom_key(pm)
    surv = _survivors(pm, key)
    exp = key.masked_fill(~surv, float("-inf")).argmax(1)
    dis = (pm["sel_idx"] != blend["sel_idx"])
    assert bool(dis.any()), "ep_geom and blended pick the same candidate on every row of this batch: the test would prove nothing"
    assert torch.equal(pm["sel_idx"], exp), "ep_geom mode did not choose argmax of the hand-recomputed EP_geom key"
    assert torch.allclose(pm["sel_score_v3"], key.to(pm["sel_score_v3"].dtype), atol=1e-5), "ep_geom rank key != the recomputed key"
    assert torch.equal(pm["r10_sel_score"], blend["r10_sel_score"])
    return int(dis.sum())


EVAL_IDX = {m: i for i, m in enumerate(S.EVAL_RANKS)}


def test_the_mode_table_and_the_default():
    assert S.EVAL_RANKS == ("heads", "blended", "veto", "ep_geom")
    assert S.VETO_P == 0.5


def test_veto_in_eval_chooses_the_argmax_of_blended_over_survivors_where_the_keys_disagree(rig, monkeypatch):
    (cfg, m_on), _ = rig
    assert _check_veto(cfg, m_on, monkeypatch) >= 1


def test_ep_geom_in_eval_chooses_the_argmax_of_the_handcomputed_key_where_the_keys_disagree(rig, monkeypatch):
    (cfg, m_on), _ = rig
    assert _check_ep_geom(cfg, m_on, monkeypatch) >= 1


def test_the_new_modes_leave_heads_and_blended_untouched_and_default_is_heads(rig, monkeypatch):
    (cfg, m_on), _ = rig
    d = _eval(cfg, m_on, monkeypatch, None)
    h = _eval(cfg, m_on, monkeypatch, "heads")
    assert int(d["r10_eval_rank"]) == 0 and torch.equal(d["sel_idx"], h["sel_idx"])
    for mode in SELFIX_MODES:
        o = _eval(cfg, m_on, monkeypatch, mode)
        assert "r10_sel_score" in o and torch.equal(o["r10_sel_score"], h["r10_sel_score"])


# ---- G: the fallback (constructed all-vetoed row) --------------------------------------------------------------- #
def _g_fixture():
    """B=3, N=4. row 0: every candidate vetoed (NC logit < 0) -> FALLBACK; row 1: some vetoed, survivors exist; row 2: survivors exist but `reach_keep`
    leaves ONLY vetoed candidates alive -> FALLBACK (the veto and e9_rank's own mask together leave nothing)."""
    lg = torch.zeros(3, 4, 5)
    lg[..., 1:] = 3.0                                          # DAC, TTC, C, EP all pass
    lg[0, :, 0] = -2.0                                         # row 0: NC fails everywhere
    lg[1, :, 0] = torch.tensor([3.0, -1.0, 3.0, -1.0])        # row 1: candidates 1, 3 vetoed
    lg[2, :, 0] = torch.tensor([-1.0, -1.0, 3.0, 3.0])        # row 2: candidates 0, 1 vetoed ...
    blended = torch.tensor([[0.1, 0.9, 0.2, 0.3], [0.1, 0.9, 0.2, 0.3], [0.9, 0.8, 0.2, 0.1]])
    reach = torch.tensor([[True] * 4, [True] * 4, [True, True, False, False]])   # ... and reach_keep leaves only 0, 1 alive in row 2
    return lg, blended, reach


def _g_run(sel_override, monkeypatch):
    lg, blended, reach = _g_fixture()
    monkeypatch.setenv(ENV, "veto")
    out = {"r10_term_logits": lg, "reach_keep": reach}
    key = sel_override(out, blended, False)
    rank, _ = RV3.e9_rank(key, out)
    return rank.argmax(1), blended, reach


def _check_g_fallback(sel_override, monkeypatch):
    idx, blended, reach = _g_run(sel_override, monkeypatch)
    ref, _ = RV3.e9_rank(blended, {"reach_keep": reach})
    assert int(idx[0]) == int(ref.argmax(1)[0]) == 1, "the all-vetoed row did not fall back to blended's argmax"
    assert int(idx[2]) == int(ref.argmax(1)[2]) == 0, "the row whose only reach-survivors are vetoed did not fall back to blended's argmax"
    assert int(idx[1]) == 2, "a row with survivors must pick the best SURVIVOR of the veto (candidate 2), not blended's argmax (1)"
    return True


def test_G_fallback_fires_on_an_allvetoed_row_and_equals_blended(monkeypatch):
    assert _check_g_fallback(S.selection_override, monkeypatch)
    out = {}
    lg, blended, reach = _g_fixture()
    out = {"r10_term_logits": lg, "reach_keep": reach}
    monkeypatch.setenv(ENV, "veto")
    key = S.selection_override(out, blended, False)
    assert bool(torch.isfinite(key).any(1).all()), "an all -inf row reached the rank key"
    assert out["r10_veto_fallback"].tolist() == [True, False, True]
    assert torch.equal(key[0], blended[0]) and torch.equal(key[2], blended[2])      # the fallback rows are `blended` itself, unvetoed


def test_G_threshold_is_the_decision_boundary_not_tuned(monkeypatch):
    lg = torch.zeros(1, 3, 5)
    lg[0, :, 2:] = 5.0
    lg[0, 0, 0] = -1e-3                                        # sigmoid just under 0.5 -> vetoed
    lg[0, 1, 0] = 0.0                                          # sigmoid EXACTLY 0.5 -> passes (>=)
    lg[0, 2, 1] = -1e-3                                        # DAC just under -> vetoed
    assert S.veto_pass(lg).tolist() == [[False, True, False]]


# ---- P: hand-computed EP_geom and the floor ---------------------------------------------------------------------- #
def _line_fan(steps_m, S_=8):
    """candidates driving straight along +x at `steps_m[i]` metres per pose: path length = S_ * step (8 poses)."""
    fan = torch.zeros(1, len(steps_m), S_, 2)
    for i, d in enumerate(steps_m):
        fan[0, i, :, 0] = d * torch.arange(1, S_ + 1, dtype=torch.float32)
    return fan


def _check_p_values():
    fan = _line_fan([1.0, 2.0, 0.5])                           # L = 8, 16, 4 ; max 16 >= the floor
    ep, floor = S.ep_geom(fan)
    assert [round(float(x), 6) for x in ep[0]] == [0.5, 1.0, 0.25], ep
    assert not bool(floor[0])
    kinked = torch.zeros(1, 2, 2, 2)                           # cand 0: (3,4),(3,4): origin->(3,4) = 5, then 0 -> L = 5 ; cand 1: (3,4),(6,8): 5 + 5 = 10
    kinked[0, 0] = torch.tensor([[3.0, 4.0], [3.0, 4.0]])
    kinked[0, 1] = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    ep2, _ = S.ep_geom(kinked)
    assert [round(float(x), 6) for x in ep2[0]] == [0.5, 1.0], ep2
    return True


def _check_p_floor():
    tiny = _line_fan([0.1, 0.2, 0.05])                          # max L = 1.6 m < the floor
    ep, floor = S.ep_geom(tiny)
    assert bool(floor[0]) and [float(x) for x in ep[0]] == [1.0, 1.0, 1.0], (ep, floor)
    assert S.EP_GEOM_FLOOR_M > 1.6
    just_above = _line_fan([S.EP_GEOM_FLOOR_M / 8.0 * 1.01, S.EP_GEOM_FLOOR_M / 8.0 * 0.5])
    ep3, floor3 = S.ep_geom(just_above)
    assert not bool(floor3[0]) and abs(float(ep3[0, 1]) - 0.5 / 1.01) < 1e-5
    return True


def test_P_ep_geom_equals_pathlength_over_fan_max_on_a_handcomputed_fan():
    assert _check_p_values()


def test_P_floor_returns_one_for_the_whole_row_below_the_threshold():
    assert _check_p_floor()


def test_P_key_replaces_the_ep_head_not_the_other_terms(monkeypatch):
    """the key's EP term is EP_geom, and NC/DAC/TTC/C are the heads' sigmoids: two fans with the same logits and different lengths differ only through EP."""
    fan = _line_fan([1.0, 2.0])
    lg = torch.zeros(1, 2, 5)
    lg[0, :, 4] = torch.tensor([6.0, -6.0])                     # the EP HEAD would prefer candidate 0 (sigmoid 1.0 vs 0.0)
    monkeypatch.setenv(ENV, "ep_geom")
    out = {"r10_term_logits": lg, "anchor_traj": fan}
    key = S.selection_override(out, torch.zeros(1, 2), False)
    assert int(key.argmax(1)) == 1, "EP_geom prefers the longer path (candidate 1); the EP head's own sigmoid must not leak in"
    monkeypatch.setenv(ENV, "heads")
    assert int(S.selection_override({"r10_term_logits": lg}, torch.zeros(1, 2), False).argmax(1)) == 0
    monkeypatch.setenv(ENV, "ep_geom")
    with pytest.raises(ValueError, match="anchor_traj"):
        S.selection_override({"r10_term_logits": lg}, torch.zeros(1, 2), False)


# ---- training untouched; no heads is the identity; stamp ------------------------------------------------------------ #
def test_training_forward_bit_identical_in_the_two_new_modes(rig, monkeypatch):
    (cfg, m_on), _ = rig
    monkeypatch.delenv(ENV, raising=False)
    base = _fwd(cfg, copy.deepcopy(m_on), True)
    for mode in SELFIX_MODES:
        monkeypatch.setenv(ENV, mode)
        o = _fwd(cfg, copy.deepcopy(m_on), True)
        assert set(o) == set(base), mode
        for k, v in base.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, o[k]), (mode, k)
        assert "r10_eval_rank" not in o and "r10_veto_n" not in o and "r10_ep_geom" not in o


def test_no_heads_A1XC_is_the_identity_in_the_two_new_modes(monkeypatch):
    blended = torch.randn(2, 5)
    for mode in SELFIX_MODES:
        monkeypatch.setenv(ENV, mode)
        out = {}
        assert S.selection_override(out, blended, False) is blended and not out
        assert S.selection_override({}, blended, True) is blended


def test_the_stamp_carries_the_new_modes(rig, monkeypatch):
    (cfg, m_on), _ = rig
    for mode in SELFIX_MODES:
        monkeypatch.setenv(ENV, mode)
        assert S.declared_stamp(m_on, Namespace(**ARGS_ON))["eval_rank"] == mode


def test_the_stats_file_is_written_at_exit_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv(S.SELFIX_STATS_ENV, str(tmp_path / "st.json"))
    monkeypatch.setenv(ENV, "veto")
    lg, blended, reach = _g_fixture()
    before = dict(S._STATS)
    S.selection_override({"r10_term_logits": lg, "reach_keep": reach}, blended, False)
    try:
        S._dump_stats()
        import json
        j = json.loads((tmp_path / "st.json").read_text(encoding="utf-8"))
        assert j["env_rank"] == "veto" and j["fallback_rows"] - before["fallback_rows"] == 2 and j["rows"] - before["rows"] == 3
    finally:
        S._STATS.update(before)


# =========================================================================== #
# (g) MUTATIONS (deliberate-regression arms): each one-line deletion must turn  #
#     its reach / fallback / floor check RED, while the real module stays GREEN #
# =========================================================================== #
def _mutant(old, new, name):
    src = Path(S.__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert src.count(old) == 1, f"the line `{old.strip()[:60]}` is not where the mutation expects it"
    src = src.replace(old, new).replace("\n_register_dvb()\n", "\n")
    mod = types.ModuleType(name)
    mod.__file__ = "<mutant>"
    sys.modules[name] = mod
    exec(compile(src, f"<{name}>", "exec"), mod.__dict__)
    return mod


VETO_LINE = '    key = torch.where(row_ok[:, None], blended.masked_fill(~keep, float("-inf")), blended)\n'
FALLBACK_LINE = VETO_LINE
EPHEAD_LINE = '    p[..., TERMS.index("ep")] = ep.to(p.dtype).to(p.device)\n'
FLOOR_LINE = '    floor = (mx < fl)[:, 0]\n'


def _red(mod, monkeypatch, fn, args, match):
    monkeypatch.setattr(RV3._r10s, "selection_override", mod.selection_override)
    try:
        with pytest.raises(AssertionError, match=match):
            fn(*args)
    finally:
        monkeypatch.undo()
        sys.modules.pop(mod.__name__, None)
        monkeypatch.delenv(ENV, raising=False)


def test_MUTATION_deleting_the_veto_line_turns_the_veto_reach_red(rig, monkeypatch):
    (cfg, m_on), _ = rig
    mut = _mutant(VETO_LINE, '    key = blended\n', "r10_scorer_mut_veto")        # the veto mask is never applied
    _red(mut, monkeypatch, _check_veto, (cfg, m_on, monkeypatch), "did not choose argmax|chose a vetoed|no candidate was vetoed|would prove nothing")
    _check_veto(cfg, m_on, monkeypatch)                                              # and the real module passes the same check


def test_MUTATION_restoring_the_EP_head_in_ep_geom_turns_the_P_reach_red(rig, monkeypatch):
    (cfg, m_on), _ = rig
    mut = _mutant(EPHEAD_LINE, "", "r10_scorer_mut_ep")                               # EP stays the head's sigmoid: that is `heads`
    _red(mut, monkeypatch, _check_ep_geom, (cfg, m_on, monkeypatch), "did not choose argmax|rank key != the recomputed|would prove nothing")
    _check_ep_geom(cfg, m_on, monkeypatch)


def test_MUTATION_without_the_fallback_the_G_fallback_check_is_red(monkeypatch):
    mut = _mutant(FALLBACK_LINE, '    key = blended.masked_fill(~keep, float("-inf"))' + chr(10), "r10_scorer_mut_fb")   # an all -inf row is allowed
    try:
        with pytest.raises(AssertionError, match="fall back to blended"):
            _check_g_fallback(mut.selection_override, monkeypatch)
    finally:
        sys.modules.pop(mut.__name__, None)
    assert _check_g_fallback(S.selection_override, monkeypatch)


def test_MUTATION_without_the_floor_the_P_floor_check_is_red():
    mut = _mutant(FLOOR_LINE, '    floor = (mx < -1.0)[:, 0]\n', "r10_scorer_mut_floor")
    try:
        with pytest.raises(AssertionError):
            fl_fan = _line_fan([0.1, 0.2, 0.05])
            ep, floor = mut.ep_geom(fl_fan)
            assert bool(floor[0]) and [float(x) for x in ep[0]] == [1.0, 1.0, 1.0]
    finally:
        sys.modules.pop(mut.__name__, None)
    assert _check_p_floor()


def test_MUTATION_wrong_normaliser_turns_the_handcomputed_EP_geom_red():
    mut = _mutant("    ep = torch.where(floor[:, None], torch.ones_like(L), L / mx.clamp_min(1e-9))\n",
                  "    ep = torch.where(floor[:, None], torch.ones_like(L), L / L.sum(1, keepdim=True))\n", "r10_scorer_mut_norm")
    try:
        ep, _ = mut.ep_geom(_line_fan([1.0, 2.0, 0.5]))
        assert [round(float(x), 6) for x in ep[0]] != [0.5, 1.0, 0.25]
    finally:
        sys.modules.pop(mut.__name__, None)
