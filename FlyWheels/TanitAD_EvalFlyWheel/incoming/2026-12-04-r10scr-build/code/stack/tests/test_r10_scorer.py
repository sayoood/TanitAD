"""refcv10 R10-SCR (L2b): the joint online per-term PDM scorer -- reachability, controls, deliberate regressions.

Built on the refcv8 CPU rig (`_refcv8_rig`): a real RefCV3Model with the extended 52-candidate fan (20 anchors + 32 allocated).
Every claim carries its control: a zero control that must read EXACTLY 0.0, a mutation that must go RED, and the default
that must change NOTHING (A1X-C's build is bit-identical with the lever off).

REACHABILITY HOP TABLE (argparse -> model attribute -> forward -> loss -> backward), pinned below by text AND by running it:
  1 argparse          scripts/refc_v3_train.py        `--online-pdm-scorer` / `--w-r10-scorer` (default off / 0.0)
  2 pin               scripts/refc_v3_train.py        `_pin_r10` (both directions) -> `_r10s.attach(model, args)` before `build_optimizer`
  3 model attribute   tanitad/refs/refcv10_scorer.py  `attach` -> `decoder.r10_scr` (+ `decoder.r10_cfg`)
  4 forward           tanitad/refs/refc.py            `_r10_scr(self._r8_last_q, _r8x['phi'], x)` -> `out['r10_term_logits']`; the CORE copies
                      decoder keys by prefix (`r8_` or `r10_`, refc.py:5378) -- without that line the logits are silently dropped (found by this test)
  5 loss              scripts/refc_v3_train.py        `_r10s.scorer_loss(...)` -> `loss = loss + w * _l10`
  6 backward          `loss.backward()` -> every `r10_scr` tensor AND the decoder's own tensors (q is NOT detached)
  7 selection         tanitad/refs/refc_v3.py         `_r10s.selection_override(out, blended, self.training)` before `e9_rank`
"""
from __future__ import annotations

import copy
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
_HERE = Path(__file__).resolve().parent
STACK = _HERE.parent
for _p in (str(_HERE), str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _refcv8_rig as R  # noqa: E402
from tanitad.refs import refcv10_labeller as LAB  # noqa: E402
from tanitad.refs import refcv10_resume as RES  # noqa: E402
from tanitad.refs import refcv10_scorer as S  # noqa: E402

A2 = dict(n_alloc=32, alloc_top_k=4, alloc_min_each=2, alloc_emit=True, emit_start=1000, lat_prior_dropout=0.3,
          cond_dropout=0.15, w_cons=0.05, w_sat=0.1, w_alloc_l1=1.0, w_listwise=0.0, w_subscore=0.5,
          speed_input="label", v9_cons=True, w_v9_cons=0.05)
ARGS_ON = dict(online_pdm_scorer=True, w_r10_scorer=1.0, r10_scorer_hidden=32, r10_label_backend="synthetic", seed=0, refcv8=True)


def _args(**kw):
    return Namespace(**{**ARGS_ON, **kw})


def _model(attach: bool, seed: int = 0):
    T = R.trainer()
    cfg, m = R.build(T, True, seed=seed, vmax=True, **A2)
    m.core.decoder.r8_emit_live = True
    if attach:
        S.attach(m, _args())
    return T, cfg, m


def _fwd(cfg, m, train: bool, seed: int = 7):
    bt = R.batch(cfg, b=3)
    out = R.forward(cfg, m, bt, seed=seed, train=train, v_max_ms=torch.tensor([13.9, 27.8, 33.3]), v_max_valid=torch.ones(3))
    return bt, out


class _Resolver:
    def __call__(self, sid):
        return {"log_name": f"log{sid}", "token": f"tok{sid}", "path": None}


def _batch_ids():
    return {"episode_id": torch.tensor([11, 12, 13])}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(LAB.MUTATE_ENV, raising=False)


# =========================================================================== #
# the pure pieces                                                              #
# =========================================================================== #
def test_aggregate_is_the_navsim_v1_formula_on_known_values():
    p = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0],            # nc dac ttc c ep: a perfect candidate = 1.0
                      [0.0, 1.0, 1.0, 1.0, 1.0],            # a collision zeroes it (multiplicative)
                      [1.0, 0.0, 1.0, 1.0, 1.0],            # off the drivable area zeroes it
                      [1.0, 1.0, 0.0, 0.0, 0.0],            # nothing earned in the weighted part
                      [1.0, 1.0, 1.0, 0.0, 0.0]])           # TTC only: 5/12
    got = S.aggregate(p)
    assert torch.allclose(got, torch.tensor([1.0, 0.0, 0.0, 0.0, 5.0 / 12.0]), atol=1e-7)


def test_aggregate_weights_ttc_ep_c_as_5_5_2():
    base = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
    for i, w in ((2, 5.0), (4, 5.0), (3, 2.0)):
        p = base.clone()
        p[i] = 1.0
        assert float(S.aggregate(p)) == pytest.approx(w / 12.0)


def test_RED_swapped_terms_change_the_pick():
    """Deliberate regression: TTC and C swapped in the aggregator must give a different argmax on a crafted row."""
    p = torch.tensor([[[1, 1, 1.0, 0.0, 0.0], [1, 1, 0.0, 1.0, 0.0]]]).float()      # A: TTC only (5/12), B: C only (2/12)
    assert int(S.aggregate(p).argmax()) == 0
    sw = p[..., [0, 1, 3, 2, 4]]
    assert int(S.aggregate(sw).argmax()) == 1                                         # the mutation moves the pick


def test_bce_zero_labelled_rows_is_exactly_zero_and_still_attached():
    lg = torch.randn(3, 6, 5, requires_grad=True)
    loss, tele = S.scorer_bce(lg, torch.rand(3, 6, 5), torch.zeros(3))
    assert float(loss) == 0.0 and loss.requires_grad
    loss.backward()
    assert float(lg.grad.abs().sum()) == 0.0                                          # the labeller-OFF control: gradient EXACTLY 0.0


def test_bce_is_the_per_term_mean_over_labelled_rows():
    lg = torch.zeros(2, 4, 5, requires_grad=True)
    lab = torch.ones(2, 4, 5)
    loss, tele = S.scorer_bce(lg, lab, torch.tensor([1.0, 0.0]))
    assert float(loss) == pytest.approx(5 * np.log(2.0), rel=1e-6)                    # 5 terms x ln 2 at logit 0 / label 1
    assert float(tele["r10_bce_nc"]) == pytest.approx(np.log(2.0), rel=1e-6)


# =========================================================================== #
# the labeller: identity, failure guard, controls                              #
# =========================================================================== #
def _fan(b=3, n=7, seed=0):
    g = np.random.default_rng(seed)
    return np.cumsum(g.normal(0.5, 0.2, (b, n, 8, 2)), axis=2)


def test_labeller_labels_every_row_and_pins_n_cand_from_the_first_fan():
    L = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0)
    lab, mask, info = L.label([{}] * 3, _fan())
    assert lab.shape == (3, 7, 5) and mask.tolist() == [1.0, 1.0, 1.0] and L.n_cand == 7
    with pytest.raises(ValueError):
        L.label([{}] * 3, _fan(n=8))                                                  # a different fan size is refused
    L.close()


def test_RED_stale_label_is_refused_by_the_identity_check(monkeypatch):
    L = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0)
    L.label([{}] * 3, _fan(seed=0))
    monkeypatch.setenv(LAB.MUTATE_ENV, "stale")
    L.mutate = "stale"
    with pytest.raises(RuntimeError, match="IDENTITY VIOLATED"):
        L.label([{}] * 3, _fan(seed=1))
    L.close()


def test_labeller_off_control_every_sample_unlabelled(monkeypatch):
    monkeypatch.setenv(LAB.MUTATE_ENV, "no_labels")
    L = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0, min_sets_for_fail_check=10 ** 9)
    lab, mask, info = L.label([{}] * 3, _fan())
    assert mask.sum() == 0.0 and float(np.abs(lab).sum()) == 0.0
    L.close()


def test_failure_fraction_guard_raises():
    L = LAB.OnlineLabeller(backend="pdm", workers=1, n_cand=0, min_sets_for_fail_check=2, max_fail_frac=0.02)
    # the pdm backend with NO NAVSIM stack and no path: every sample is a counted no_parts (not an exception) -> masked, not raised
    # a worker EXCEPTION is what the guard counts: force it through a thread pool whose job raises
    import concurrent.futures as cf
    L._ex = cf.ThreadPoolExecutor(1)
    L.backend = "synthetic"

    def boom(*a, **k):
        raise ValueError("worker died")
    L._ex.submit = lambda fn, *a: (lambda f: (f.set_exception(ValueError("worker died")), f)[1])(cf.Future())
    with pytest.raises(RuntimeError, match="failed on"):
        L.label([{}] * 3, _fan())


def test_pdm_backend_without_a_parts_file_masks_the_sample_and_counts_it():
    L = LAB.OnlineLabeller(backend="pdm", workers=1, n_cand=0, min_sets_for_fail_check=10 ** 9)
    # in-process job, no NAVSIM needed: a meta with no path is the documented no_parts branch
    r = LAB._job("pdm", {"path": None}, _fan(b=1)[0])
    assert r["labels"] is None and r["reason"] == "no_parts"
    L.close()


# =========================================================================== #
# reachability from the real model                                             #
# =========================================================================== #
def test_default_off_builds_nothing_and_changes_nothing():
    _T, cfg, m0 = _model(False)
    keys0 = set(m0.state_dict())
    assert getattr(m0.core.decoder, "r10_scr", None) is None
    _T, cfg, m1 = _model(False)
    S.attach(m1, _args(online_pdm_scorer=False, w_r10_scorer=0.0))
    assert set(m1.state_dict()) == keys0 and getattr(m1.core.decoder, "r10_scr", None) is None
    _, o0 = _fwd(cfg, m0, False)
    _, o1 = _fwd(cfg, m1, False)
    assert "r10_term_logits" not in o1 and torch.equal(o0["sel_score_v3"], o1["sel_score_v3"]) and torch.equal(o0["traj"], o1["traj"])


def test_lever_on_leaves_the_TRAINING_forward_of_A1XC_bit_identical():
    """The heads are built under a dedicated init stream and add nothing to the training rank score: every pre-existing output of
    the training forward is bit-identical with the lever on (the lever is a NEW loss term + an EVAL-only pick, nothing else)."""
    _T, cfg, m_off = _model(False)
    _T, cfg, m_on = _model(True)
    _, a = _fwd(cfg, m_off, True)
    _, b = _fwd(cfg, m_on, True)
    assert "r10_term_logits" in b and "r10_term_logits" not in a
    for k in ("sel_score_v3", "anchor_traj", "traj", "sel_idx", "sel_score", "r8_sub_logits"):
        assert torch.equal(a[k], b[k]), k


def test_hops_logits_shape_and_scorer_input_is_the_emitting_query():
    _T, cfg, m = _model(True)
    _, out = _fwd(cfg, m, True)
    lg, fan = out["r10_term_logits"], out["anchor_traj"]
    assert lg.shape == fan.shape[:2] + (5,) and lg.shape[1] == 52 and fan.shape[-1] == 2
    assert lg.requires_grad


def test_BACKWARD_every_head_tensor_AND_the_decoder_get_gradient():
    """The reachability proof: scorer_loss -> backward reaches (a) every r10 tensor, (b) decoder tensors that are NOT the heads
    (q is not detached), and the zero control below reads EXACTLY 0.0 on the same tensors."""
    _T, cfg, m = _model(True)
    _, out = _fwd(cfg, m, True)
    L = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0)
    loss, tele = S.scorer_loss(m, out, _batch_ids(), L, _Resolver())
    assert torch.isfinite(loss) and float(loss) > 0.0
    for k in ("r10_scorer", "r10_bce_nc", "r10_bce_dac", "r10_bce_ttc", "r10_bce_c", "r10_bce_ep", "r10_n_labelled"):
        assert k in tele and np.isfinite(float(tele[k])), k
    assert float(tele["r10_n_labelled"]) == 3.0
    m.zero_grad(set_to_none=True)
    loss.backward()
    heads = {n: p for n, p in m.named_parameters() if n.startswith(RES.NEW_PREFIX)}
    assert len(heads) == 6                                                              # 3 Linear x (weight, bias)
    for n, p in heads.items():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"dead head tensor {n}"
    dec_other = [(n, p) for n, p in m.named_parameters() if n.startswith("core.decoder.") and not n.startswith(RES.NEW_PREFIX)
                 and "r8_sub" not in n]
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for n, p in dec_other), \
        "the PDM loss never reached the decoder: q is detached"
    L.close()


def test_ZERO_CONTROL_labeller_off_gives_exactly_zero_gradient_everywhere(monkeypatch):
    monkeypatch.setenv(LAB.MUTATE_ENV, "no_labels")
    _T, cfg, m = _model(True)
    _, out = _fwd(cfg, m, True)
    L = LAB.OnlineLabeller(backend="synthetic", workers=2, n_cand=0, min_sets_for_fail_check=10 ** 9)
    loss, tele = S.scorer_loss(m, out, _batch_ids(), L, _Resolver())
    assert float(loss) == 0.0 and float(tele["r10_n_labelled"]) == 0.0
    m.zero_grad(set_to_none=True)
    loss.backward()
    for n, p in m.named_parameters():
        if n.startswith(RES.NEW_PREFIX) or n.startswith("core.decoder."):
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, n
    L.close()


def test_MUTATION_deleting_the_logits_emission_line_turns_the_loss_RED():
    """The deleted-line mutation: the single `out['r10_term_logits'] = ...` line removed -> the loss refuses by name (never a silent 0)."""
    _T, cfg, m = _model(True)
    _, out = _fwd(cfg, m, True)
    out = dict(out)
    out.pop("r10_term_logits")
    L = LAB.OnlineLabeller(backend="synthetic", workers=1, n_cand=0)
    with pytest.raises(SystemExit, match="no `r10_term_logits`"):
        S.scorer_loss(m, out, _batch_ids(), L, _Resolver())
    L.close()


def test_SOURCE_PINS_each_hop_exists_in_the_file_that_owns_it():
    """grep-with-control: every hop's needle is found in its OWN file (not only in this test)."""
    hops = {"tanitad/refs/refc.py": ["out['r10_term_logits'] = _r10_logits", "_r10_scr(self._r8_last_q, _r8x['phi'], x)",
                                     '_k.startswith("r10_")'],
            "tanitad/refs/refc_v3.py": ["_r10s.selection_override(out, blended, self.training)"],
            "scripts/refc_v3_train.py": ["_r10s.attach(model, args)", "_r10s.scorer_loss(model, out, batch, model._r10_labeller",
                                         "loss = loss + float(model._w_r10) * _l10", '"--online-pdm-scorer"', '"--w-r10-scorer"',
                                         "_pin_r10(args)", "_r10res.warm_resume(model, opt, state)"],
            "tanitad/eval/refcv7_loader.py": ["_r10s.attach(model, args)"]}
    for rel, needles in hops.items():
        txt = (STACK / rel).read_text(encoding="utf-8")
        for nd in needles:
            assert nd in txt, f"{rel}: hop missing: {nd}"


def test_EVAL_pick_is_the_argmax_of_the_aggregate_over_the_survivors():
    _T, cfg, m = _model(True)
    _, out = _fwd(cfg, m, False)
    sc = out["r10_sel_score"]
    assert torch.equal(out["sel_score_v3"], sc.to(out["sel_score_v3"].dtype))           # the rank key IS the heads' aggregate in eval
    prob = torch.sigmoid(out["r10_term_logits"])
    ref = torch.log(S.aggregate(prob) + S.LOG_EPS)
    assert torch.allclose(sc, ref, atol=1e-6)
    rank, _ = __import__("tanitad.refs.refc_v3", fromlist=["e9_rank"]).e9_rank(out["sel_score_v3"], out)
    assert torch.equal(out["sel_idx"], rank.argmax(1))
    # and the TRAINING-mode rank key of the same model is the base `blended`, not the heads' score (the override is eval-only)
    _, tr = _fwd(cfg, m, True)
    assert not torch.equal(tr["sel_score_v3"], tr["r10_sel_score"].to(tr["sel_score_v3"].dtype))


def test_attach_refuses_without_refcv8():
    T = R.trainer()
    cfg, m = R.build(T, False, seed=0)
    with pytest.raises(SystemExit, match="needs --refcv8"):
        S.attach(m, _args())


# =========================================================================== #
# the trainer's own pins (both directions)                                     #
# =========================================================================== #
def _T():
    return R.trainer()


def _ns(**kw):
    base = dict(online_pdm_scorer=False, w_r10_scorer=0.0, refcv8=True, v2_cache="x", nt_token_table="t", r10_label_backend="synthetic",
                r10_metric_cache=None)
    base.update(kw)
    return Namespace(**base)


def test_pin_switch_without_weight_refused():
    with pytest.raises(SystemExit, match="never trained"):
        _T()._pin_r10(_ns(online_pdm_scorer=True, w_r10_scorer=0.0))


def test_pin_weight_without_switch_refused():
    with pytest.raises(SystemExit, match="reaches nothing"):
        _T()._pin_r10(_ns(online_pdm_scorer=False, w_r10_scorer=1.0))


def test_pin_needs_refcv8_token_table_and_the_cache():
    with pytest.raises(SystemExit, match="needs --refcv8"):
        _T()._pin_r10(_ns(online_pdm_scorer=True, w_r10_scorer=1.0, refcv8=False))
    with pytest.raises(SystemExit, match="nt-token-table"):
        _T()._pin_r10(_ns(online_pdm_scorer=True, w_r10_scorer=1.0, nt_token_table=None))
    with pytest.raises(SystemExit, match="metric-cache"):
        _T()._pin_r10(_ns(online_pdm_scorer=True, w_r10_scorer=1.0, r10_label_backend="pdm"))
    _T()._pin_r10(_ns(online_pdm_scorer=True, w_r10_scorer=1.0))                       # the synthetic control is accepted by the PIN (the PROFILE forbids it)
    _T()._pin_r10(_ns())                                                               # off: silent


def test_the_weight_registry_row_exists_and_default_is_zero():
    T = _T()
    assert "w_r10_scorer" in T.REFC_WEIGHT_GATES
    a = T.build_parser().parse_args(["--arm", "hier", "--out", "x"])
    assert a.w_r10_scorer == 0.0 and a.online_pdm_scorer is False


# =========================================================================== #
# the warm restart                                                             #
# =========================================================================== #
def _opt(m):
    enc = [p for n, p in m.named_parameters() if n.startswith("core.encoder")]
    rest = [p for n, p in m.named_parameters() if not n.startswith("core.encoder")]
    return torch.optim.AdamW([{"params": enc, "lr": 5e-5}, {"params": rest, "lr": 1e-4}], lr=1e-4, weight_decay=1e-4)


def _train_one_step(m, opt, cfg):
    _, out = _fwd(cfg, m, True)
    loss = out["sel_score_v3"].float().pow(2).mean() + out["anchor_traj"].float().pow(2).mean() * 1e-3
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def test_warm_restart_admits_exactly_the_new_heads_and_nothing_else():
    _T, cfg, mA = _model(False)
    optA = _opt(mA)
    _train_one_step(mA, optA, cfg)
    state = {"model": copy.deepcopy(mA.state_dict()), "opt": copy.deepcopy(optA.state_dict())}
    assert not RES.state_has_new_keys(state)
    _T, cfg, mB = _model(True)
    optB = _opt(mB)
    rec = RES.warm_resume(mB, optB, state)
    assert rec["n_new_keys"] == 6
    # every OLD parameter equals the checkpoint's, every OLD Adam moment equals the checkpoint's, the new ones have none
    sdA = mA.state_dict()
    for k, v in mB.state_dict().items():
        if not k.startswith(RES.NEW_PREFIX):
            assert torch.equal(v, sdA[k]), k
    stB = optB.state
    named = dict(mB.named_parameters())
    n_with = sum(1 for n, p in named.items() if p in stB and "exp_avg" in stB[p])
    n_old = sum(1 for n in named if not n.startswith(RES.NEW_PREFIX))
    assert n_with == sum(1 for p in optA.state if "exp_avg" in optA.state[p]) and n_with <= n_old
    assert all(named[n] not in stB or "exp_avg" not in stB[named[n]] for n in named if n.startswith(RES.NEW_PREFIX))
    assert [g["lr"] for g in optB.param_groups] == [5e-5, 1e-4]
    # a moment really moved over: pick one old tensor with state
    for n, p in named.items():
        if n.startswith(RES.NEW_PREFIX):
            continue
        pa = dict(mA.named_parameters())[n]
        if pa in optA.state and "exp_avg" in optA.state[pa]:
            assert torch.equal(stB[p]["exp_avg"], optA.state[pa]["exp_avg"]), n
            break
    _train_one_step(mB, optB, cfg)                                                       # and the restarted optimiser steps
    # R10's OWN later resume is STRICT again: the saved checkpoint carries the keys
    state2 = {"model": copy.deepcopy(mB.state_dict()), "opt": copy.deepcopy(optB.state_dict())}
    assert RES.state_has_new_keys(state2)
    _T, cfg, mC = _model(True)
    optC = _opt(mC)
    mC.load_state_dict(state2["model"])
    optC.load_state_dict(state2["opt"])


def test_RED_warm_restart_refuses_any_other_missing_or_unexpected_key():
    _T, cfg, mA = _model(False)
    sd = copy.deepcopy(mA.state_dict())
    k = next(k for k in sd if k.startswith("core.decoder.") and sd[k].dtype.is_floating_point)
    sd.pop(k)
    _T, cfg, mB = _model(True)
    with pytest.raises(SystemExit, match="REFUSED"):
        RES.load_model(mB, sd)
    sd2 = copy.deepcopy(mA.state_dict())
    sd2["core.decoder.bogus"] = torch.zeros(1)
    with pytest.raises(SystemExit, match="REFUSED"):
        RES.load_model(mB, sd2)


def test_RED_optimizer_group_length_mismatch_is_refused():
    _T, cfg, mA = _model(False)
    optA = _opt(mA)
    _train_one_step(mA, optA, cfg)
    saved = copy.deepcopy(optA.state_dict())
    saved["param_groups"][1]["params"] = saved["param_groups"][1]["params"][:-1]
    _T, cfg, mB = _model(True)
    optB = _opt(mB)
    with pytest.raises(SystemExit, match="refusing to re-key"):
        RES.remap_optimizer_state(optB, saved, mB)


def test_ema_shadow_gains_exactly_the_new_tensors():
    from tanitad.train import weight_ema as W
    _T, cfg, mA = _model(False)
    emaA = W.WeightEMA(mA, 0.9998)
    _T, cfg, mB = _model(True)
    emaB = W.WeightEMA(mB, 0.9998)
    sd = emaA.state_dict()
    ext = RES.extend_ema_state(sd, emaB, mB)
    emaB.load_state_dict(ext, mB)
    assert len(ext["r10_added"]) == 6 and set(ext["shadow"]) == set(emaB.shadow)


# =========================================================================== #
# G-DVB rows                                                                   #
# =========================================================================== #
def test_dvb_rows_read_the_built_module():
    from tanitad.train import declared_vs_built as dvb
    _T, cfg, m = _model(True)
    m._r10_labeller = LAB.OnlineLabeller(backend="synthetic", workers=8, n_cand=0)
    m._w_r10 = 1.0
    a = _args(r10_label_workers=8)
    for d in ("online_pdm_scorer", "r10_scorer_hidden", "w_r10_scorer", "r10_label_backend", "r10_label_workers"):
        assert dvb.REGISTRY[d].check(m, a) == [], d
    # DELIBERATE REGRESSIONS: declared != built, one per lever
    assert dvb.REGISTRY["r10_scorer_hidden"].check(m, _args(r10_scorer_hidden=64))
    assert dvb.REGISTRY["w_r10_scorer"].check(m, _args(w_r10_scorer=0.5))
    assert dvb.REGISTRY["r10_label_backend"].check(m, _args(r10_label_backend="pdm"))
    _T, cfg, m_off = _model(False)
    assert dvb.REGISTRY["online_pdm_scorer"].check(m_off, a)                              # declared on, nothing built -> RED
    L = m._r10_labeller
    L.close()
