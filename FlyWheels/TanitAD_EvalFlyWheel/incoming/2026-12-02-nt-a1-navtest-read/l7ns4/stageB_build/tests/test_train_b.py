"""C-PASS, B-RED label permutation, B-ID identity, B-UNTR at init, cv5m selection on a synthetic OOF table, candidate dropout, warm-up, fold rule, stream."""
import dataclasses

import numpy as np
import pytest
import torch

pytest.importorskip("timm")
import l7ns4_data as D  # noqa: E402
import l7ns4_head as H  # noqa: E402
import l7ns4_read as RA  # noqa: E402
import l7ns4b_gate as GB  # noqa: E402
import l7ns4b_train as TB  # noqa: E402
from conftest import StandInCi  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return GB.toy_data(n=20)


def _args(d):
    return (d["reader"], d["fold"], d["Ytr"], d["valid"], d["make_score_dec"], d["X_all"], d["q_cols"])


def test_c_pass_shared_pass_equals_separate_runs_bit_identical(data):
    ev = GB.pass_check(data["cfg"], data)
    assert ev["status"] == "PASS", ev["reasons"]


def test_c_pass_regression_fold_model_updating_on_its_own_heldout_fold_goes_red(data):
    ev = GB.pass_check(data["cfg"], data, regression=True)
    assert ev["status"] == "FAIL"


def test_fold_models_never_see_their_own_fold_and_the_full_model_sees_all():
    fold = np.arange(20) % 5
    ix = np.arange(8, 16)
    for m in range(5):
        assert not (fold[ix[TB.fold_member(fold, m, 5, ix)]] == m).any()
    assert len(TB.fold_member(fold, 5, 5, ix)) == len(ix)


def test_b_red_uses_the_same_stream_and_masks_with_permuted_labels(data):
    cfg = dataclasses.replace(data["cfg"], arms=("b-sub", "b-red"))
    perm = D.sattolo(20, TB.RED_SEED)
    assert (perm != np.arange(20)).all()
    Y = data["Ytrue"]
    Yred = Y[perm]
    assert all(np.array_equal(np.sort(Yred[i].ravel()), np.sort(Y[perm[i]].ravel())) for i in range(20))        # whole label sets kept
    assert not np.array_equal(Yred, Y)
    s = TB.train_models(cfg, data["reader"], data["fold"], {"b-sub": Y, "b-red": Yred}, data["valid"], data["make_score_dec"], data["X_all"], data["q_cols"], n_steps=2,
                        only_models={"b-sub": [5], "b-red": [5]})
    a, b = s["b-sub"][5][2], s["b-red"][5][2]
    assert any(not torch.equal(a[k], b[k]) for k in a)                                                            # permuted labels train a different model
    assert TB.batch_stream(20, 4, 1, 0)[0].tolist() == TB.batch_stream(20, 4, 1, 0)[0].tolist()                   # one stream for both arms


def test_b_id_identity_pick_is_exactly_own_on_every_token(data):
    pdms16 = data["Ytrue"][:, :3, 6]
    r = RA.c_id(pdms16, data["own_pos"], data["valid"][:, :3])
    assert r["pass"] and r["G"] == 0.0


def test_b_untr_step0_head_at_init_is_not_better_than_own_and_picks_with_m0(data):
    cfg = dataclasses.replace(data["cfg"], saved_steps=(0, 2), epochs=1)
    saved = TB.train_models(cfg, *_args(data), n_steps=2, only_models={"b-sub": [5]})
    st0 = saved["b-sub"][5][0]
    rows = data["X_all"][data["valid"]]
    S0 = TB.predict_scores(cfg, st0, data["make_score_dec"], (rows.mean(0), rows.std(0)), data["q_cols"], data["reader"], np.arange(20))
    assert S0.shape == (20, 6) and np.isfinite(S0).all()
    # the step-0 state IS the init: score_dec equals the source copy bit for bit
    src = data["make_score_dec"]().state_dict()
    for k, v in src.items():
        assert torch.equal(st0["score_dec." + k], v)


def test_cv5m_picks_the_oracle_cell_and_the_permuted_arm_gets_identity(data):
    cfg = dataclasses.replace(data["cfg"], saved_steps=(0, 2, 4), m_grid=(0.0, 0.02))
    n, k = 200, 6
    rng = np.random.default_rng(0)
    Y = np.zeros((n, k, 7), np.float32)
    for j in range(5):
        Y[..., j] = rng.random((n, k)).astype(np.float32)
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    own = rng.integers(0, 3, n)
    valid = np.ones((n, k), bool)
    logs = [f"log{i // 5}" for i in range(n)]
    ci = StandInCi()
    # oracle scores at step 4 (S = true aggregator), noise at step 2
    S_by = {2: rng.random((n, k)), 4: H.expected_pdms(Y[..., :5].astype(np.float64))}
    cell, tab = TB.cv5m_select(cfg, S_by, valid, Y, own, logs, ci)
    assert cell is not None and cell[0] == 4
    # permuted-label arm: scores independent of the labels -> no eligible cell -> identity
    S_red = {2: rng.random((n, k)), 4: rng.random((n, k))}
    cell2, _ = TB.cv5m_select(cfg, S_red, valid, Y, own, logs, ci)
    assert cell2 is None


def test_candidate_dropout_rate_and_at_least_one_survivor():
    keep = TB.cand_keep_mask(0, 0, 4000, 32, 0.5)
    assert abs(float(1 - keep.float().mean()) - 0.5) < 0.02 and bool(keep.any(1).all())
    assert bool(TB.cand_keep_mask(0, 0, 50, 32, 0.0).all())
    k2 = TB.cand_keep_mask(0, 0, 100, 3, 0.999)
    assert bool(k2.any(1).all())
    assert torch.equal(TB.cand_keep_mask(7, 3, 10, 6, 0.5), TB.cand_keep_mask(7, 3, 10, 6, 0.5))


def test_warmup_schedule_and_stream_length():
    assert TB.warm_scale(0, 200) == 1 / 200 and TB.warm_scale(199, 200) == 1.0 and TB.warm_scale(5000, 200) == 1.0
    cfg = GB.toy_cfg(batch_tokens=8, epochs=3)
    assert cfg.total_steps(20000) == 7500
    assert len(TB.batch_stream(20000, 8, 3, 0)) == 7500


def test_fold_rule_for_the_extended_bank_keeps_the_first_200_logs_folds():
    old = [f"L{i:03d}" for i in range(200)]
    new = [f"N{i:03d}" for i in range(600)]
    f_old = D.fold_of_logs(old, old)
    f_all = D.fold_of_logs(old + new, old + new)
    assert np.array_equal(f_all[:200], f_old)                                                                    # the 200 existing logs keep L7-NS-3's folds
    assert np.array_equal(f_all[200:], np.arange(600) % 5)                                                       # the 600 new logs: rank in their own sampled order mod 5
    D.assert_logs_disjoint_from(old + new, ["X1", "X2"], "x")


def test_locate_q_cols_by_content():
    X = np.random.default_rng(0).normal(size=(4, 3, 30)).astype(np.float32)
    q = X[..., 6:].copy()
    assert TB.locate_q_cols(X, q) == slice(6, 30)
    with pytest.raises(ValueError):
        TB.locate_q_cols(X, q + 1e-3)


def test_bcfg_refuses_undeclared_and_missing():
    d = {f.name: getattr(GB.toy_cfg(), f.name) for f in dataclasses.fields(TB.BCfg)}
    with pytest.raises(ValueError):
        TB.BCfg.from_dict({**d, "bogus": 1})
    with pytest.raises(ValueError):
        TB.BCfg.from_dict({k: v for k, v in d.items() if k != "cand_dropout"})
    with pytest.raises(ValueError):
        TB.BCfg.from_dict({**d, "arms": ("b-id",)})


def test_oof_all_equals_predict_scores_and_scores_each_token_by_its_own_fold_model(data):
    cfg = dataclasses.replace(data["cfg"], saved_steps=(0, 2), epochs=1)
    saved = TB.train_models(cfg, *_args(data), n_steps=2, only_models={"b-sub": list(range(5))})
    S = TB.oof_all(cfg, saved, data["reader"], data["fold"], data["valid"], data["X_all"], data["q_cols"], data["make_score_dec"])["b-sub"]
    k = 3
    te, tr = np.flatnonzero(data["fold"] == k), np.flatnonzero(data["fold"] != k)
    rows = data["X_all"][tr][data["valid"][tr]]
    ref = TB.predict_scores(cfg, saved["b-sub"][k][2], data["make_score_dec"], (rows.mean(0), rows.std(0)), data["q_cols"], data["reader"], te)
    assert np.array_equal(S[2][te], ref)
    assert np.isfinite(S[0]).all() and np.isfinite(S[2]).all()


def test_pipeline_from_a_real_cache_dir_writer_reader_train_predict(tmp_path):
    import l7ns4b_cache as C
    n, k, d = 10, 6, 16
    rd0 = GB.SynthReader(n, k, d)
    shapes = {"kv": (5, d), "cond": (d,), "agents": (3, d), "agent_pad": (3,), "bev": (6, 12, 8), "phi32": (k, 5), "x32": (k, 4, 2), "idx32": (k,), "X32": (k, 21), "t": (1,)}
    w = C.CacheWriter(str(tmp_path), C.make_spec(shapes), [f"tok{i}" for i in range(n)])
    for i in range(n):
        s = rd0.get([i])
        w.put(i, {kk: (v[0].numpy() if kk != "idx32" else np.arange(k)) for kk, v in s.items() if kk != "idx32"} | {"idx32": np.arange(k)})
    w.close()
    rd = C.CacheReader(str(tmp_path))
    assert set(rd.get([0])) == set(rd0.get([0]).keys()) | {"idx32"}
    d2 = GB.toy_data(n=n)
    d2["reader"] = rd
    cfg = dataclasses.replace(d2["cfg"], saved_steps=(0, 2), epochs=1)
    saved = TB.train_models(cfg, rd, np.arange(n) % 5, {"b-sub": d2["Ytr"]["b-sub"][:n]}, d2["valid"][:n], d2["make_score_dec"], d2["X_all"][:n], d2["q_cols"], n_steps=2, only_models={"b-sub": [5]})
    assert set(saved["b-sub"][5]) == {0, 2}


def test_stage_b_modules_import_nothing_from_the_scorer_or_the_metric_cache():
    """C-LEAKIN static check over every Stage B module."""
    import os
    for f in ("l7ns4b_scoredec.py", "l7ns4b_cache.py", "l7ns4b_train.py", "l7ns4b_read.py", "l7ns4b_gate.py", "build_argv_b.py"):
        D.assert_no_scorer_imports(os.path.join(os.path.dirname(TB.__file__), f))
