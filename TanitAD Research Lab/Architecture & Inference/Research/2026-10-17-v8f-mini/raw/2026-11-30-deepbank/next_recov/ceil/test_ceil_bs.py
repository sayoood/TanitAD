import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import ceil_bs as C  # noqa: E402


def synth(n=50, beta=1.0, icpt=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dv = rng.normal(0, 1.5, n)
    t = (np.arange(30) + 1) * 0.2
    a = beta * dv[:, None] * t[None] + icpt            # plan along error follows the own-vs-logged speed gap (a positive dv: plan overshoots)
    return a, dv


def test_g0_identity():
    a, dv = synth(icpt=-2.0)
    assert np.array_equal(C.oracle_ra(a, dv, 0.0), np.abs(a[:, 10:30]).mean(1))


def test_perfect_head_removes_gap_exactly():
    a, dv = synth(beta=1.0, icpt=0.0)
    assert np.abs(C.oracle_ra(a, dv, 1.0)).max() < 1e-12


def test_partial_g_is_partial():
    a, dv = synth(beta=1.0)
    r0, rh, r1 = (C.oracle_ra(a, dv, g).mean() for g in (0.0, 0.5, 1.0))
    assert r0 > rh > r1
    assert abs(rh - 0.5 * r0) < 1e-9          # linear cone: half the gap leaves half the |a|


def test_sign_flip_raises():
    a, dv = synth(beta=0.9, icpt=-2.0)
    assert C.oracle_ra(a, dv, -1.0).mean() > C.oracle_ra(a, dv, 0.0).mean()


def test_intercept_is_left_over():
    a, dv = synth(beta=1.0, icpt=-2.0)
    assert abs(C.oracle_ra(a, dv, 1.0).mean() - 2.0) < 1e-9


def test_drop_tk_mutant_changes_result():
    a, dv = synth(beta=1.0, icpt=-2.0)
    assert abs(C.oracle_ra(a, dv, 1.0).mean() - C.oracle_ra(a, dv, 1.0, drop_t=True).mean()) > 0.05


def test_shifted_sig_matches_oracle():
    a, dv = synth(beta=0.8, icpt=-1.0)
    s = C.shifted_sig(a, dv, 0.7)
    assert np.allclose(np.abs(s[:, 10:30]).mean(1), C.oracle_ra(a, dv, 0.7))


def test_edited_block_fresh_side_untouched():
    a, dv = synth(n=6)
    b = {"dv": dv, "fa": np.arange(6, dtype=float), "ex_a": np.zeros(6), "ra": np.zeros(6), "valid": np.ones(6, bool)}
    e = C.edited(b, a, dv, 1.0)
    assert np.array_equal(e["fa"], b["fa"]) and np.allclose(e["ex_a"], e["ra"] - b["fa"])
