"""Tests for the P9 L-VLM arm (CPU, synthetic).  Mutation arms must each go RED (the check they target must FAIL on the mutant)."""
import os, sys, hashlib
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


def test_perm_unmapping_known_values():
    # letter A under the reversed assignment is the canonical option 3 (UNSURE); under the canonical assignment A is EXIT_L
    assert np.argmax(L.probs_to_canonical([1, 0, 0, 0], 0)) == 0
    assert np.argmax(L.probs_to_canonical([1, 0, 0, 0], 1)) == 3
    assert np.argmax(L.probs_to_canonical([0, 0, 1, 0], 1)) == 1


def test_perm_mutation_identity_unmapping_is_wrong():
    mut = lambda p, k: np.asarray(p, float) / np.sum(p)           # mutant: ignores the permutation
    assert np.argmax(mut([1, 0, 0, 0], 1)) != np.argmax(L.probs_to_canonical([1, 0, 0, 0], 1))


def test_event_call_and_side():
    left = L.probs_to_canonical([.9, .05, .03, .02], 0), L.probs_to_canonical([.02, .03, .05, .9], 1)    # both say EXIT_L
    c, s, pe = L.event_call(left); assert (c, s) == (1, 1) and pe > 0.9
    none = [L.probs_to_canonical([.1, .1, .7, .1], 0), L.probs_to_canonical([.1, .7, .1, .1], 1)]
    assert L.event_call(none)[0] == 0


def test_letter_bias_cancels_across_perms():
    # a pure position bias (always answers 'A') must not become an exit call: A is EXIT_L under perm 0 and UNSURE under perm 1
    biased = [L.probs_to_canonical([1, 0, 0, 0], 0), L.probs_to_canonical([1, 0, 0, 0], 1)]
    m = np.mean(biased, axis=0); assert m[0] == .5 and m[3] == .5
    one_perm_mutant = L.probs_to_canonical([1, 0, 0, 0], 0)       # mutant: single permutation reads this as a sure exit
    assert np.argmax(one_perm_mutant) == 0


def test_prompt_has_question_and_noq_arm_differs():
    q, nq = L.build_prompt(0), L.build_prompt(0, with_question=False)
    assert "LEFT" in q and "RIGHT" in q and "LEFT" not in nq
    assert L.build_prompt(0) != L.build_prompt(1)


def test_shuffle_arm_includes_all_pos_and_is_derangement():
    ref = np.array([1] * 45 + [0] * 1727 + [-1] * 45 + [-2] * 295)
    ids = L.shuffle_arm_ids(ref); assert len(ids) == 300 and all(i in ids for i in range(45))
    part = L.shuffle_partner(ids); assert all(k != v for k, v in part.items()) and sorted(part.values()) == ids
    assert L.shuffle_arm_ids(ref) == ids                                       # deterministic


def test_shuffle_mutant_identity_partner_is_not_a_derangement():
    ids = list(range(10)); ident = {i: i for i in ids}
    assert any(k == v for k, v in ident.items()) and not any(k == v for k, v in L.shuffle_partner(ids).items())


def test_control_ids_deterministic_disjoint_and_rule_not_result():
    calls = np.array([1, 0] * 100)
    a, b = L.control_ids(calls); assert len(a) == len(b) == 20 and not set(a) & set(b)
    assert all(calls[i] == 1 for i in a) and all(calls[i] == 0 for i in b) and (a, b) == L.control_ids(calls)


def test_bootstrap_constant_and_known():
    r, (lo, hi) = L.cluster_bootstrap_rate(np.ones(20), np.arange(20)); assert r == 1 and lo == hi == 1
    r, (lo, hi) = L.cluster_bootstrap_rate(np.r_[np.ones(50), np.zeros(50)], np.arange(100)); assert 0.35 < lo < 0.5 < hi < 0.65


def test_seal_roundtrip_and_tamper(tmp_path):
    p = tmp_path / "P.md"; body = "text\nmore\n"; dg = hashlib.sha256(body.encode()).hexdigest()
    p.write_bytes((body + "sha256: " + dg + "\n").encode()); (tmp_path / "P.sha256").write_bytes((dg + "  P.md\n").encode())
    assert L.verify_seal(str(p)) == dg
    p.write_bytes((body.replace("more", "MORE") + "sha256: " + dg + "\n").encode())
    with pytest.raises(RuntimeError):
        L.verify_seal(str(p))



