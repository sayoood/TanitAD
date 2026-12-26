"""Level 2 trainer + controls: tiny synthetic REFe, CPU, < 30 MB.  Every control has its deliberate-regression arm and it must turn RED."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch

import l2_common as C
import l2_controls as K
import l2_train as T
import tiny


@pytest.fixture(scope="module")
def model():
    return tiny.tiny_model()


def test_sattolo_is_a_single_cycle_without_fixed_points():
    for n in (2, 3, 7, 50, 1000):
        for seed in (0, 1, C.RED_SEED):
            p = C.sattolo(n, seed)
            assert sorted(p.tolist()) == list(range(n))
            assert (p == np.arange(n)).sum() == 0
            seen, i = 0, 0
            while True:                                        # one cycle of length n
                i = int(p[i])
                seen += 1
                if i == 0:
                    break
            assert seen == n
    with pytest.raises(ValueError):
        C.sattolo(1, 0)


def test_ctrl_red_and_its_regression():
    assert K.ctrl_red(200)["pass"]
    r = K.ctrl_red(200, regress="l2_red_identity")
    assert not r["pass"] and r["n_fixed_points"] == 200


def test_lr_schedule_and_plan():
    assert T.lr_at(0, 5e-5, 50) == pytest.approx(5e-5 / 50) and T.lr_at(49, 5e-5, 50) == pytest.approx(5e-5) and T.lr_at(1999, 5e-5, 50) == pytest.approx(5e-5)
    p0, p0b, p1 = T.batch_plan(40, 8, 12, 0), T.batch_plan(40, 8, 12, 0), T.batch_plan(40, 8, 12, 1)
    assert all(np.array_equal(a, b) for a, b in zip(p0, p0b)) and not all(np.array_equal(a, b) for a, b in zip(p0, p1))
    assert sorted(np.concatenate(p0[:5]).tolist()) == list(range(40))          # first epoch: every token once


def test_qfocal_matches_manual():
    z = torch.tensor([[[0.3, -1.0, 2.0, 0.0, 1.0, -0.5]]], dtype=torch.float32).repeat(2, 3, 1)
    y = torch.tensor([[[1.0, 0.0, 0.7, 1.0, 0.5, 0.0]]], dtype=torch.float32).repeat(2, 3, 1)
    got = T.qfocal_terms(z, y, 2.0)
    p = torch.sigmoid(z)
    man = ((y - p).abs() ** 2 * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean((0, 1))
    assert torch.allclose(got, man) and got.shape == (6,)


def test_ctrl_step0(model):
    r = K.ctrl_step0(model)
    assert r["pass"] and r["n_models"] == 18, r


def test_ctrl_pass_and_regression(model):
    ok = K.ctrl_pass(model)
    assert ok["pass"] and ok["n_models"] == 12 and ok["n_bit_identical"] == 12, ok            # 2 arms x (5 folds + full)
    bad = K.ctrl_pass(model, regress="l2_fold_leak")
    assert not bad["pass"] and any("/f" in k for k in bad["mismatched_models"]), bad          # a fold model that trains on its held-out fold turns RED
    assert not any(k.endswith("/full") for k in bad["mismatched_models"])                      # the full model is unaffected by that regression


def test_ctrl_pass_regression_lr_drift_and_warmup(model):
    assert not K.ctrl_pass(model, regress="l2_lr_drift")["pass"]
    assert not K.ctrl_pass(model, regress="l2_warmup_off")["pass"]
    assert K.ctrl_pass(model, lr=0.05, warmup=1, wd=0.5)["pass"] and not K.ctrl_pass(model, regress="l2_wd_off", lr=0.05, warmup=1, wd=0.5)["pass"]
    assert not K.ctrl_pass(model, regress="l2_gamma_off")["pass"]
    assert not K.ctrl_pass(model, regress="l2_ep_hard")["pass"]


def test_ctrl_pass_at_gamma_zero_and_the_gamma_on_mirror_arm(model):
    """REFe-BCE (PREREG_REFE_BCE section 3): at gamma 0.0 the shared pass still equals the independent single runs (plain BCE); l2_gamma_off is a no-op there (it builds the registered 0); its mirror l2_gamma_on builds 2.0
    under gamma 0.0 and turns CTRL-PASS RED; at gamma 2.0 l2_gamma_on builds what was asked and stays green."""
    assert K.ctrl_pass(model, gamma=0.0)["pass"]
    assert K.ctrl_pass(model, regress="l2_gamma_off", gamma=0.0)["pass"]
    bad = K.ctrl_pass(model, regress="l2_gamma_on", gamma=0.0)
    assert not bad["pass"] and bad["n_bit_identical"] == 0, bad
    assert K.ctrl_pass(model, regress="l2_gamma_on", gamma=2.0)["pass"]
    assert "l2_gamma_on" in T.REGRESSION_ARMS and "l2_gamma_off" in T.REGRESSION_ARMS


def test_held_out_fold_never_updates_its_model(model):
    """Perturb the labels of fold-2 tokens only: the fold-2 model must be bit-identical, every other model must move."""
    fx = K.make_fixture(model)
    img, props, Y, fold = fx
    Y2 = Y.copy()
    Y2[fold == 2] = 1.0 - Y2[fold == 2]
    a, _, _ = K.run_shared(model, fx, arms=("s0",), steps=2)
    b, _, _ = K.run_shared(model, (img, props, Y2, fold), arms=("s0",), steps=2)
    for k in a.keys:
        same = all(torch.equal(a.scorers[k].state_dict()[n], b.scorers[k].state_dict()[n]) for n in a.scorers[k].state_dict())
        assert same == (k == "s0/f2"), (k, same)


def test_ctrl_frozen_and_regressions(model):
    ok = K.ctrl_frozen(model)
    assert ok["pass"] and ok["trunk_grad_abs"] == 0.0 and ok["trunk_params_in_optimizers"] == 0 and ok["zg_all_nonzero"], ok
    leak = K.ctrl_frozen(tiny.tiny_model(), regress="l2_trunk_leak")
    assert not leak["pass"] and leak["trunk_grad_abs"] > 0.0, leak                             # the trunk got a gradient: RED
    dropped = K.ctrl_frozen(tiny.tiny_model(), regress="l2_row_dropped")
    assert not dropped["pass"] and not dropped["zg_all_nonzero"] and any("score_head" in x for x in dropped["zg_bad"]), dropped   # a trainable param outside the optimiser: ZG RED


def test_ctrl_zero_control_reads_exactly_zero(model):
    """The zero control that proves the probe works: a model whose mask is empty has no update and no state (ZG would flag it) while the trunk reads exactly 0.0."""
    tr = T.L2Trainer(model, ("s0",), lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0)
    assert tr.zero_gradient_probe()["all_nonzero"] is False and tr.zero_gradient_probe()["n_bad"] > 0     # before any step: no exp_avg anywhere
    assert T.trunk_grad_abs(model) == 0.0


def test_scorer_copy_holds_only_scorer_modules(model):
    sc = C.ScorerCopy(model)
    assert {n.split(".")[0] for n, _ in sc.named_parameters()} == set(C.SCORER_MODULES)
    trunk = {id(p) for p in model.parameters()}
    assert not any(id(p) in trunk for p in sc.parameters())                                    # deep copies, not aliases: training one cannot touch C1
    before = C.state_sha256(model)
    K.run_shared(model, K.make_fixture(model), arms=("s0",), steps=1)
    assert C.state_sha256(model) == before


def test_state_sha_changes_on_one_bit(model):
    m2 = tiny.tiny_model()
    a = C.state_sha256(m2)
    with torch.no_grad():
        next(m2.parameters()).view(-1)[0] += 1e-6
    assert C.state_sha256(m2) != a


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l2_train.py --fast`, l2_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL2TRAIN_PASS")
    sys.exit(int(_rc))
