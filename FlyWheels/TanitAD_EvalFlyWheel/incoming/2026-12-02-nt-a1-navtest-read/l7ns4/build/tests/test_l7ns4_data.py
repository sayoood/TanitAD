import ast
import os
import tempfile

import numpy as np
import pytest

import l7ns4_data as D
import l7ns4_head as H
from fan_dump_mask import e9_rank_np

REFC_V3 = "C:/Users/Admin/l7ns2_work/gpu/lgs_tree/stack/tanitad/refs/refc_v3.py"
CODE = os.path.dirname(D.__file__)


def _torch_e9():
    import torch
    tree = ast.parse(open(REFC_V3, encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "e9_rank")
    ns = {"torch": torch, "Tensor": torch.Tensor}
    exec(compile(ast.Module([fn], []), "e9_rank", "exec"), ns)
    return ns["e9_rank"], torch


@pytest.mark.skipif(not os.path.exists(REFC_V3), reason="refc_v3.py snapshot not present")
def test_e9_numpy_mirror_equals_the_models_own_function_including_dead_row_fallbacks():
    e9, torch = _torch_e9()
    rng = np.random.default_rng(0)
    for trial in range(300):
        b = rng.normal(size=149).astype(np.float32)
        p = [0.9, 0.5, 0.05, 0.0][trial % 4]
        reach, ceil, emit = (rng.random(149) < p for _ in range(3))
        out = {"reach_keep": torch.as_tensor(reach)[None], "ceil_keep": torch.as_tensor(ceil)[None], "r8_emit_keep": torch.as_tensor(emit)[None]}
        want, _ = e9(torch.as_tensor(b)[None], out)
        got = e9_rank_np(b, reach, ceil, emit)
        assert np.array_equal(want[0].numpy(), got), trial


def test_topk_order_ties_and_padding():
    s = np.array([[3., 3., 1., 5.], [1., 2., 3., 4.]])
    keep = np.array([[True, True, True, True], [True, False, False, False]])
    idx, valid = D.topk_indices(s, keep, 3)
    assert idx[0].tolist() == [3, 0, 1]                       # tie 3.0 / 3.0 -> lower index first
    assert valid[1].tolist() == [True, False, False] and idx[1].tolist() == [0, 0, 0]


def test_gather_and_labels_order():
    a = np.arange(2 * 5 * 3).reshape(2, 5, 3)
    g = D.gather(a, np.array([[4, 0], [1, 1]]))
    assert g[0, 0].tolist() == a[0, 4].tolist() and g.shape == (2, 2, 3)
    sub = {k: np.full((2, 5), i, np.float32) for i, k in enumerate(D.LABEL_ORDER)}
    L = D.labels_array(sub)
    assert L.shape == (2, 5, 7) and L[0, 0].tolist() == list(range(7))


def test_sattolo_is_a_single_cycle_derangement():
    for n, seed in ((2, 0), (7, 1), (5000, 20261204)):
        p = D.sattolo(n, seed)
        assert (p != np.arange(n)).all() and sorted(p.tolist()) == list(range(n))
        seen, i, c = set(), 0, 0
        while i not in seen:
            seen.add(i)
            i = int(p[i])
            c += 1
        assert c == n                                         # ONE cycle


def test_folds_are_log_disjoint_and_inner_folds_too():
    logs = [f"L{i % 10}" for i in range(100)]
    fold = D.fold_of_logs([f"L{i}" for i in range(10)], logs)
    D.assert_fold_disjoint(fold, logs)
    with pytest.raises(AssertionError):
        D.assert_fold_disjoint(np.array([0, 1]), ["a", "a"])
    inner = D.inner_folds(logs, 4)
    D.assert_fold_disjoint(inner, logs)
    assert set(inner) == {0, 1, 2, 3}
    D.assert_logs_disjoint_from(["a", "b"], ["c"], "x")
    with pytest.raises(AssertionError):
        D.assert_logs_disjoint_from(["a", "b"], ["b"], "the selection sample")


def test_leakin_static_check_and_its_mutation():
    for f in ("l7ns4_data.py", "l7ns4_head.py", "l7ns4_stats.py", "l7ns4_train_a.py"):
        D.assert_no_scorer_imports(os.path.join(CODE, f))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.py")
        open(p, "w").write("import numpy\nfrom navsim.common import metric_cache\n")
        with pytest.raises(AssertionError):
            D.assert_no_scorer_imports(p)


def test_survivors_refuse_the_old_dump():
    fan = {"sel_idx": np.zeros(2, np.int64), "sel_score": np.zeros((2, 149)), "reach_keep": np.ones((2, 149), bool)}
    with pytest.raises(ValueError, match="OLD dump"):
        D.e9_survivors(fan)


def test_oracle_terms_selection_reaches_the_ceiling_on_a_synthetic_bank():
    rng = np.random.default_rng(1)
    T, K = 50, 16
    Y = rng.random((T, K, 7)).astype(np.float32)
    Y[..., :4] = (Y[..., :4] > 0.2)
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    S = H.expected_pdms(Y[..., :5].astype(np.float64))
    pos = H.pick_positions(S, np.ones((T, K), bool), 0.0, np.zeros(T, np.int64))
    assert (Y[np.arange(T), pos, 6] == Y[..., 6].max(1)).all()


def test_build_features_topk_runs_on_a_real_shaped_fan():
    """Reachability (MM 2026-12-04): the first real mint died inside build_features_topk on KeyError 'token' -- no test called it.
    A fan with exactly the re-dump's keys and shapes must build [T, k, N_FEATURES] finite features; dropping 'token' must fail."""
    R2, _ = D.kit()
    rng = np.random.default_rng(0)
    T, k = 3, 32
    fan = {"token": np.asarray([f"t{i:015d}" for i in range(T)]), "anchor_traj": rng.normal(size=(T, 149, 8, 2)).astype(np.float32) * 5,
           "sel_score": rng.normal(size=(T, 149)).astype(np.float32), "refined_logits": rng.normal(size=(T, 149)).astype(np.float32),
           "reach_keep": np.ones((T, 149), bool), "sel_idx": rng.integers(0, 149, size=T).astype(np.int64)}
    q = rng.normal(size=(T, 149, 384)).astype(np.float32)
    idx = np.argsort(-fan["sel_score"], axis=1)[:, :k]
    X = D.build_features_topk(fan, q, idx)
    assert X.shape == (T, k, R2.N_FEATURES) and np.isfinite(X).all()
    with pytest.raises(KeyError):
        D.build_features_topk({kk: v for kk, v in fan.items() if kk != "token"}, q, idx)
