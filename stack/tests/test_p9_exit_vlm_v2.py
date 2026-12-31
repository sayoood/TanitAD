"""Tests for the P9 L-VLM v2 debias (CPU, synthetic): 4 cyclic shifts, contextual calibration, shift-average, argmax. Mutants must go RED."""
import os, sys
import numpy as np
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
# MM 2026-12-06: the package IN THIS TREE only (the old fallback to a local scratch copy, C:/Users/Admin/p9vlm_work/repo, could test a
# different tree than the one under test); a stack-only tree (the G-SUITE Thor / dev-box exports) cannot hold it: skip ONLY then
PKG = os.path.join(HERE, "..", "..", "TanitAD Research Lab", "Architecture & Inference", "Research", "2026-12-04-refcv10-plan", "p9_exit")
_HAVE = os.path.exists(os.path.join(PKG, "p9vlm_lib.py"))
pytestmark = pytest.mark.skipif(not _HAVE, reason="P9 L-VLM: research package outside stack/ is not in this tree: G-SUITE ships stack + taniteval only; the package's own tests run in a full checkout")
L = None
if _HAVE:
    sys.path.insert(0, PKG)
    import p9vlm_lib as L  # noqa: E402


def test_shifts_are_a_latin_square_and_shift0_is_canonical():
    P = np.array(L.PERMS_V2)
    assert (P[0] == np.arange(4)).all()
    for k in range(4):
        assert sorted(P[:, k]) == [0, 1, 2, 3] and sorted(P[k]) == [0, 1, 2, 3]       # each option at each letter position exactly once


def test_v1_unchanged_by_design_flag():
    assert L.PERMS == ((0, 1, 2, 3), (3, 2, 1, 0))
    assert L.build_prompt(0) == L.build_prompt(0, design="v1") and L.build_prompt(1) == L.build_prompt(1, design="v1")
    assert np.allclose(L.probs_to_canonical([.1, .2, .3, .4], 1), L.probs_to_canonical([.1, .2, .3, .4], 1, "v1"))


def test_v2_unmapping_and_prompt_follow_the_shift():
    # shift 1: letter A shows canonical option 1 (EXIT_R)
    assert np.argmax(L.probs_to_canonical([1, 0, 0, 0], 1, "v2")) == 1
    assert np.argmax(L.probs_to_canonical([0, 0, 0, 1], 1, "v2")) == 0
    assert L.build_prompt(1, design="v2") != L.build_prompt(0, design="v2") and "RIGHT" in L.build_prompt(1, design="v2").split("\nA. ")[1].split("\n")[0]


def test_pure_letter_bias_cancels_in_shift_average_even_uncalibrated():
    biased = [L.probs_to_canonical([1, 0, 0, 0], s, "v2") for s in range(4)]          # always answers 'A'
    m = np.mean(biased, axis=0); assert np.allclose(m, .25)
    one_shift_mutant = biased[0]; assert np.argmax(one_shift_mutant) == 0              # a single order reads a sure EXIT_L


def test_calibration_restores_argmax_flipped_by_option_bias():
    # content-free prior: the model loves NONE (0.7) regardless of content, in every shift.  The event has a real but modest exit signal.
    cf = [np.array([.1, .1, .7, .1])] * 4
    ev = [np.array([.30, .05, .55, .10])] * 4                                          # raw argmax = NONE (no exit call)
    assert L.event_call_v2(ev, cf, calibrated=False)[0] == 0                           # biased: misses the exit
    c, side, pe, m = L.event_call_v2(ev, cf, calibrated=True)
    assert (c, side) == (1, 1) and pe > 0.5                                            # calibrated: 0.30/.1 vs .55/.7  -> EXIT_L
    # mutant: no division (identity prior) must NOT restore it
    flat = [np.full(4, .25)] * 4
    assert L.event_call_v2(ev, flat, calibrated=True)[0] == 0


def test_calibration_uses_the_same_shift_prior_and_floor():
    cf = [np.array([1e-9, .3, .3, .4 - 1e-9])] * 4
    q = L.calibrate(np.array([.25, .25, .25, .25]), cf[0])
    assert q[0] < 0.995 and abs(q.sum() - 1) < 1e-12                                     # the floor bounds the boost at 1000x (unfloored: q0 > 1-1e-8)
    # per-shift pairing: a prior that differs per shift must be applied to its own shift (swap -> different answer)
    pri = [np.array([.7, .1, .1, .1]), np.array([.1, .7, .1, .1]), np.array([.1, .1, .7, .1]), np.array([.1, .1, .1, .7])]
    ev = [p.copy() for p in pri]                                                       # the event distribution equals the prior in each shift -> calibrated = uniform
    m = L.event_call_v2(ev, pri)[3]; assert np.allclose(m, .25)
    assert not np.allclose(L.calibrate(ev[0], pri[1]), L.calibrate(ev[0], pri[0]))        # the wrong shift's prior gives a different answer


def test_cf_vectors_from_records_roundtrip():
    recs = []
    for kind in range(3):
        for s in range(4):
            lp = np.log(np.array([.1, .2, .3, .4]))
            recs.append({"ev": kind, "perm": s, "letter_logp": lp.tolist()})
    v = L.cf_vectors_from_records(recs)
    assert len(v) == 4 and all(abs(sum(x) - 1) < 1e-9 for x in v)
    assert np.allclose(v[0], [.1, .2, .3, .4]) and np.allclose(v[1], L.probs_to_canonical([.1, .2, .3, .4], 1, "v2"))
