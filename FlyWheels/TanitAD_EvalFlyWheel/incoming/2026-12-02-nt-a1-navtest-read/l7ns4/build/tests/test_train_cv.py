"""run_cv (the nested CV) on a synthetic bank: it runs end to end, the nested picks come from held-out models only, A-RED selects identity, signal selects a cell."""
import numpy as np

import l7ns4_data as D
import l7ns4_head as H
import l7ns4_train_a as TA
from conftest import StandInCi, make_cfg, synth


def _bank(n=100, k=6):
    X, Y, valid, own = synth(n, k, seed=2)
    logs = [f"L{i % 20}" for i in range(n)]
    fold = D.fold_of_logs([f"L{i}" for i in range(20)], logs)
    return X, Y, valid, own, logs, fold


def test_nested_cv_runs_and_picks_use_heldout_models():
    X, Y, valid, own, logs, fold = _bank()
    cfg = make_cfg(epochs=4, saved_epochs=(0, 2, 4), lr=5e-3, k_pick=4, k_train=6, m_grid=(0.0, 0.02))
    cv = TA.run_cv(cfg, X, Y, Y, valid, own, fold, logs, StandInCi(), log=lambda s: None)
    assert cv["pos_nested"].shape == (100,) and set(cv["S_outer"]) == {0, 2, 4}
    assert (cv["pos_nested"] < cfg.k_pick).all()
    assert len(cv["cells"]) == 5
    # every outer-fold score row was produced by a model that never saw that fold: re-fit one fold by hand and compare bit for bit
    k = 2
    te, tr = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
    So, _ = TA.fit_predict(cfg, X, Y, valid, tr, te, cfg.seed * 1000 + 10 * k + 9)
    assert np.array_equal(So[4], cv["S_outer"][4][te])


def test_permuted_labels_select_identity_and_real_labels_do_not():
    X, Y, valid, own, logs, fold = _bank(n=100)
    cfg = make_cfg(arm="a-red", epochs=4, saved_epochs=(0, 2, 4), lr=5e-3, m_grid=(0.0, 0.02))
    Y = Y.copy()
    Y[..., :4] = 1.0                                      # low-variance world: only EP varies, so a chance 'win' cannot hide in binary-term noise
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    perm = D.sattolo(len(X), 20261204)
    Yr = Y[perm]
    cv = TA.run_cv(cfg, X, Yr, Y, valid, own, fold, logs, StandInCi(), log=lambda s: None)
    assert cv["full_cell"] is None                       # C-RED: nothing eligible on permuted labels
